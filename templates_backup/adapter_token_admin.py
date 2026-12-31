from __future__ import annotations

from pathlib import Path
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import getpass
import json
import os
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse


LOCAL_ADMIN_HOST = "127.0.0.1"
DEFAULT_LOCAL_ADMIN_PORT = 5003


def _protect_secret_file(path: Path) -> None:
    """Best-effort restrict secret file to current OS user."""
    try:
        if os.name != "nt":
            os.chmod(path, 0o600)
            return
        user = os.environ.get("USERNAME") or getpass.getuser()
        subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:(R,W)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        pass


def _write_secret_once(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(value, encoding="utf-8")
    os.replace(tmp, path)
    _protect_secret_file(path)


def configure_security_first_run(base: Path) -> dict:
    """Configure bootstrap identity once without hard-coding a password.

    - Bootstrap user defaults to ``admin`` to match the current IPC setup.
    - Existing env/password-file wins.
    - On first interactive run, prompt password without echo, then persist it in
      a protected local file.
    - Create a separate localhost management key for app_run <-> token bridge.
    """
    base = Path(base).resolve()
    secret_dir = base / ".adapter_secrets"
    bootstrap_file = secret_dir / "bootstrap_password.txt"
    local_key_file = secret_dir / "local_admin.key"

    os.environ.setdefault("AI_ADAPTER_AI_USERNAME", "admin")
    os.environ.setdefault("AI_ADAPTER_BOOTSTRAP_USER", "admin")
    os.environ.setdefault("AI_ADAPTER_TOKEN_SYNC_DAYS", "7")
    os.environ.setdefault("AI_ADAPTER_TRANSPORT_MODE", "private")

    if not os.environ.get("AI_ADAPTER_BOOTSTRAP_PASSWORD_FILE") and bootstrap_file.is_file():
        os.environ["AI_ADAPTER_BOOTSTRAP_PASSWORD_FILE"] = str(bootstrap_file)

    has_pw = bool(
        os.environ.get("AI_ADAPTER_BOOTSTRAP_PASSWORD")
        or os.environ.get("AI_ADAPTER_BOOTSTRAP_PASSWORD_FILE")
    )
    if not has_pw and sys.stdin and sys.stdin.isatty():
        print("=" * 72)
        print(" KSNK ADAPTER - THIET LAP BAO MAT LAN DAU")
        print(" Bootstrap user :", os.environ.get("AI_ADAPTER_BOOTSTRAP_USER", "admin"))
        print(" Mat khau chi hoi 1 lan, khong hien va khong ghi ra console.")
        print(" Nhap cung mat khau ma IPC se dung khi RUN_BOOTSTRAP.bat.")
        print("=" * 72)
        pw = getpass.getpass("Bootstrap password (de trong = chua cap client moi): ").strip()
        if pw:
            _write_secret_once(bootstrap_file, pw)
            os.environ["AI_ADAPTER_BOOTSTRAP_PASSWORD_FILE"] = str(bootstrap_file)
            print("[SECURITY] Da luu bootstrap password vao protected secret file.")
        else:
            print("[SECURITY] Chua cau hinh bootstrap password; client da dang ky van co the chay.")

    if not local_key_file.is_file():
        _write_secret_once(local_key_file, secrets.token_hex(32))

    port = int(os.environ.get("KSNK_ADAPTER_LOCAL_ADMIN_PORT", str(DEFAULT_LOCAL_ADMIN_PORT)) or DEFAULT_LOCAL_ADMIN_PORT)
    os.environ["KSNK_ADAPTER_LOCAL_ADMIN_KEY_FILE"] = str(local_key_file)
    os.environ["KSNK_ADAPTER_LOCAL_ADMIN_URL"] = f"http://{LOCAL_ADMIN_HOST}:{port}"

    return {
        "bootstrap_user": os.environ.get("AI_ADAPTER_BOOTSTRAP_USER", "admin"),
        "bootstrap_configured": bool(
            os.environ.get("AI_ADAPTER_BOOTSTRAP_PASSWORD")
            or os.environ.get("AI_ADAPTER_BOOTSTRAP_PASSWORD_FILE")
        ),
        "bootstrap_password_file": str(bootstrap_file),
        "local_admin_key_file": str(local_key_file),
        "local_admin_port": port,
    }


class AdapterClientRegistryManager:
    """Conservative Adapter client/token registry manager.

    Because integration_adapter_auto.py is not embedded here, this class only
    mutates storage it can positively identify as client/token state. Every
    destructive operation creates a timestamped backup first. Secret values are
    never returned to UI.
    """

    SENSITIVE = ("token", "password", "secret", "credential", "hash", "bearer", "key")
    FILE_WORDS = ("adapter", "client", "token", "security", "registry", "state")
    TABLE_WORDS = ("client", "token", "security", "identity", "auth")

    def __init__(self, adapter_module, base: Path):
        self.a = adapter_module
        self.core = getattr(adapter_module, "core", None)
        self.base = Path(base).resolve()
        self._clients_cache_lock = threading.Lock()
        self._clients_cache_at = 0.0
        self._clients_cache = None
        self._clients_cache_ttl = 3.0

    def _configured_paths(self):
        out = []
        cfg = getattr(self.core, "CFG", {}) if self.core is not None else {}
        if isinstance(cfg, dict):
            for k, v in cfg.items():
                kl = str(k).lower()
                if not any(w in kl for w in ("db", "sqlite", "state", "client", "token", "security", "registry")):
                    continue
                if isinstance(v, (str, os.PathLike)) and str(v).strip():
                    p = Path(str(v))
                    if not p.is_absolute():
                        p = self.base / p
                    out.append(p)
        for obj in (self.a, self.core):
            if obj is None:
                continue
            for name in dir(obj):
                nl = name.lower()
                if name.startswith("_") or not any(w in nl for w in ("db", "sqlite", "state", "client", "token", "security", "registry")):
                    continue
                try:
                    v = getattr(obj, name)
                except Exception:
                    continue
                if isinstance(v, (str, os.PathLike)) and str(v).strip():
                    p = Path(str(v))
                    if not p.is_absolute():
                        p = self.base / p
                    out.append(p)
        return out

    def _candidate_files(self):
        seen = set()
        result = []

        def add(p):
            try:
                p = Path(p).resolve()
            except Exception:
                return
            if p in seen or not p.is_file():
                return
            low = p.name.lower()
            if ".bak." in low or low.endswith(".bak"):
                return
            if p.suffix.lower() not in (".db", ".sqlite", ".sqlite3", ".json"):
                return
            seen.add(p)
            result.append(p)

        for p in self._configured_paths():
            add(p)

        # Fast path for the production layout: registry DB/JSON files live beside
        # START_ADAPTER.py.  Avoid walking D:\website on every UI refresh; that
        # scan could exceed app_run's local-bridge timeout and make the caller
        # disconnect while /clients was still being serialized.
        try:
            for p in self.base.iterdir():
                if not p.is_file():
                    continue
                low = p.name.lower()
                if any(w in low for w in self.FILE_WORDS):
                    add(p)
        except Exception:
            pass

        if result:
            return result

        prune = {
            "hourly", "session", "sessions", "event", "events", "clean", "raw",
            "uploads", "upload", "video", "videos", "retrain_dataset_archive",
            "__pycache__", ".git", "node_modules",
        }
        base_depth = len(self.base.parts)
        for root, dirs, files in os.walk(self.base):
            rp = Path(root)
            depth = len(rp.parts) - base_depth
            dirs[:] = [d for d in dirs if d.lower() not in prune and depth < 3]
            if depth > 3:
                continue
            for fn in files:
                low = fn.lower()
                if not any(w in low for w in self.FILE_WORDS):
                    continue
                add(rp / fn)
        return result

    @staticmethod
    def _sqlite_tables(conn):
        return [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]

    @staticmethod
    def _table_columns(conn, table):
        q = '"' + table.replace('"', '""') + '"'
        return [r[1] for r in conn.execute(f"PRAGMA table_info({q})").fetchall()]

    def _relevant_table(self, table, cols):
        # Current integration_auto_security.db intentionally stores only hashes
        # (computer_hash / username_hash), not plaintext computer/service names.
        # A clients table with client_id + token/status fields is therefore a valid
        # registry even when plaintext identity columns are absent.
        tl = table.lower()
        cl = {c.lower() for c in cols}
        plaintext_identity = bool(cl.intersection({"computer_name", "os_username", "service_user", "client_name"}))
        hashed_identity = bool(cl.intersection({"computer_hash", "username_hash"}))
        token_state = bool(cl.intersection({"current_token_hash", "pending_token_hash", "token_issued_at", "status"}))
        return bool(
            ("client_id" in cl and (plaintext_identity or hashed_identity or token_state))
            or ("client" in tl and "client_id" in cl)
        )

    def _mask_row(self, row):
        out = {}
        for k, v in row.items():
            kl = str(k).lower()
            if any(w in kl for w in self.SENSITIVE):
                continue
            if isinstance(v, (bytes, bytearray)):
                continue
            out[k] = v
        return out

    def _list_sqlite(self, path):
        items = []
        try:
            conn = sqlite3.connect(str(path), timeout=2)
            conn.row_factory = sqlite3.Row

            # Recover display-only computer names from security_audit. The actual
            # client registry keeps computer/user hashes by design.
            audit_computer = {}
            try:
                tables0 = set(self._sqlite_tables(conn))
                if "security_audit" in tables0:
                    rows0 = conn.execute(
                        "SELECT client_id, detail_json FROM security_audit "
                        "WHERE client_id IS NOT NULL ORDER BY id ASC"
                    ).fetchall()
                    for ar in rows0:
                        cid = str(ar["client_id"] or "")
                        if not cid:
                            continue
                        try:
                            d0 = json.loads(ar["detail_json"] or "{}") or {}
                        except Exception:
                            d0 = {}
                        comp = str(d0.get("computer") or d0.get("computer_name") or "").strip()
                        if comp:
                            audit_computer[cid] = comp
            except Exception:
                audit_computer = {}

            for table in self._sqlite_tables(conn):
                cols = self._table_columns(conn, table)
                if not self._relevant_table(table, cols):
                    continue
                q = '"' + table.replace('"', '""') + '"'
                try:
                    rows = conn.execute(f"SELECT * FROM {q} LIMIT 500").fetchall()
                except Exception:
                    continue
                for r in rows:
                    raw = dict(r)
                    # Keep non-secret operational fields. Never return token hashes.
                    d = self._mask_row(raw)
                    cid = raw.get("client_id")
                    if cid is None and "client" in table.lower():
                        cid = raw.get("id")
                    if cid is None:
                        continue
                    cid = str(cid)
                    d["client_id"] = cid
                    if not d.get("computer_name") and audit_computer.get(cid):
                        d["computer_name"] = audit_computer[cid]
                    # Recognize current IPC service identity without exposing hash.
                    uh = str(raw.get("username_hash") or "")
                    if uh == "9c6877c2c9ec1e83c7dbe0dc29ae7b9ceae4eec7beb551f20e9bdd2597439356":
                        d["service_user"] = "ipc-vstnk-service"
                    elif uh:
                        d["service_user"] = "(hashed identity)"
                    d["status"] = str(raw.get("status") or d.get("status") or "")
                    d["_source"] = str(path)
                    d["_table"] = table
                    items.append(d)
            conn.close()
        except Exception:
            return []
        return items

    @staticmethod
    def _json_client_container(data):
        if isinstance(data, dict) and isinstance(data.get("clients"), (dict, list)):
            return ("clients", data.get("clients"))
        if isinstance(data, list):
            return ("root", data)
        if isinstance(data, dict):
            vals = list(data.values())
            if vals and all(isinstance(v, dict) for v in vals):
                if any(("computer_name" in v or "os_username" in v or "client_id" in v) for v in vals):
                    return ("root_map", data)
        return (None, None)

    def _list_json(self, path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
        kind, container = self._json_client_container(data)
        if not kind:
            return []
        rows = []
        iterable = enumerate(container) if isinstance(container, list) else container.items()
        for key, value in iterable:
            if not isinstance(value, dict):
                continue
            d = self._mask_row(dict(value))
            cid = d.get("client_id") or (key if not isinstance(key, int) else d.get("id"))
            if cid is None:
                continue
            if not any(k in d for k in ("computer_name", "os_username", "service_user", "client_name")):
                continue
            d["client_id"] = str(cid)
            d["_source"] = str(path)
            d["_table"] = "json:" + kind
            rows.append(d)
        return rows

    def list_clients(self):
        now = time.monotonic()
        with self._clients_cache_lock:
            if self._clients_cache is not None and (now - self._clients_cache_at) < self._clients_cache_ttl:
                return dict(self._clients_cache)

        merged = {}
        sources = []
        for p in self._candidate_files():
            rows = self._list_sqlite(p) if p.suffix.lower() in (".db", ".sqlite", ".sqlite3") else self._list_json(p)
            if rows:
                sources.append(str(p))
            for d in rows:
                cid = str(d.get("client_id") or "")
                if not cid:
                    continue
                ident = (
                    cid,
                    str(d.get("computer_name") or ""),
                    str(d.get("os_username") or d.get("service_user") or ""),
                )
                if ident not in merged:
                    merged[ident] = d
                else:
                    for k, v in d.items():
                        if k not in merged[ident] or merged[ident].get(k) in (None, ""):
                            merged[ident][k] = v
        items = list(merged.values())
        items.sort(key=lambda x: (
            str(x.get("computer_name") or ""),
            str(x.get("os_username") or x.get("service_user") or ""),
            str(x.get("client_id") or ""),
        ))
        out = {
            "ok": True,
            "items": items,
            "total": len(items),
            "sources": sorted(set(sources)),
            "adapter_build_id": str(getattr(self.core, "ADAPTER_BUILD_ID", "")),
            "service_version": str(getattr(self.core, "VERSION", "")),
        }
        with self._clients_cache_lock:
            self._clients_cache = dict(out)
            self._clients_cache_at = time.monotonic()
        return out

    @staticmethod
    def _backup(path):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = Path(str(path) + f".bak.{stamp}")
        shutil.copy2(path, backup)
        return backup

    @staticmethod
    def _match_where(cols, client_id, computer_name, os_username):
        cl = {c.lower(): c for c in cols}
        clauses = []
        values = []
        if client_id:
            if "client_id" in cl:
                clauses.append(f'"{cl["client_id"]}"=?')
                values.append(client_id)
            elif "id" in cl:
                clauses.append(f'"{cl["id"]}"=?')
                values.append(client_id)
        if computer_name and "computer_name" in cl:
            clauses.append(f'"{cl["computer_name"]}"=?')
            values.append(computer_name)
        user_col = cl.get("os_username") or cl.get("service_user")
        if os_username and user_col:
            clauses.append(f'"{user_col}"=?')
            values.append(os_username)
        return clauses, values

    def _delete_sqlite(self, path, client_id="", computer_name="", os_username="", token_only=False):
        conn = sqlite3.connect(str(path), timeout=5)
        conn.row_factory = sqlite3.Row
        changed = []
        try:
            tables = set(self._sqlite_tables(conn))
            if "clients" not in tables:
                return []
            cols = self._table_columns(conn, "clients")
            cl = {c.lower(): c for c in cols}
            if "client_id" not in cl:
                return []

            # Current security DB is keyed by client_id. Plain computer/service names
            # are not stored in clients, so UI destructive actions always carry client_id.
            if not client_id:
                return []

            conn.execute("BEGIN IMMEDIATE")
            if token_only:
                # Match the Adapter's existing reset behavior: revoke client token state
                # without deleting the client registration. Hashes remain for audit/state.
                if "status" not in cl:
                    conn.rollback(); return []
                cur = conn.execute('UPDATE "clients" SET status=? WHERE client_id=?', ("revoked", client_id))
                if cur.rowcount and cur.rowcount > 0:
                    changed.append({"table":"clients", "rows":int(cur.rowcount), "action":"revoke"})
            else:
                # Delete only registration row. Keep security_audit as immutable history.
                cur = conn.execute('DELETE FROM "clients" WHERE client_id=?', (client_id,))
                if cur.rowcount and cur.rowcount > 0:
                    changed.append({"table":"clients", "rows":int(cur.rowcount), "action":"delete"})
            if changed: conn.commit()
            else: conn.rollback()
        except Exception:
            conn.rollback(); raise
        finally:
            conn.close()
        return changed

    def _delete_json(self, path, client_id="", computer_name="", os_username="", token_only=False):
        if token_only:
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        kind, container = self._json_client_container(data)
        if not kind:
            return []

        def matches(key, v):
            if not isinstance(v, dict):
                return False
            cid = str(v.get("client_id") or (key if not isinstance(key, int) else v.get("id") or ""))
            if client_id and cid != str(client_id):
                return False
            if computer_name and str(v.get("computer_name") or "") != str(computer_name):
                return False
            u = str(v.get("os_username") or v.get("service_user") or "")
            if os_username and u != str(os_username):
                return False
            return bool(client_id or computer_name or os_username)

        removed = 0
        if isinstance(container, list):
            new_list = []
            for i, v in enumerate(container):
                if matches(i, v):
                    removed += 1
                else:
                    new_list.append(v)
            if kind == "clients":
                data["clients"] = new_list
            else:
                data = new_list
        elif isinstance(container, dict):
            for k in list(container.keys()):
                if matches(k, container[k]):
                    del container[k]
                    removed += 1
            if kind == "clients":
                data["clients"] = container
            else:
                data = container
        if removed:
            tmp = Path(str(path) + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        return [{"table": "json:" + kind, "rows": removed}] if removed else []

    def mutate(self, client_id="", computer_name="", os_username="", token_only=False, delete_all=False):
        with self._clients_cache_lock:
            self._clients_cache = None
            self._clients_cache_at = 0.0
        if not delete_all and not (client_id or (computer_name and os_username)):
            return {"ok": False, "message": "Thieu client_id hoac identity day du."}

        changed = []
        backups = []
        errors = []
        for p in self._candidate_files():
            existing = self._list_sqlite(p) if p.suffix.lower() in (".db", ".sqlite", ".sqlite3") else self._list_json(p)
            if not existing:
                continue

            targets = existing if delete_all else [
                r for r in existing
                if (not client_id or str(r.get("client_id") or "") == str(client_id))
                and (not computer_name or str(r.get("computer_name") or "") == str(computer_name))
                and (
                    not os_username
                    or str(r.get("os_username") or r.get("service_user") or "") == str(os_username)
                )
            ]
            if not targets:
                continue

            try:
                backup = self._backup(p)
                backups.append(str(backup))
                for r in targets:
                    cid = str(r.get("client_id") or "")
                    comp = str(r.get("computer_name") or "")
                    user = str(r.get("os_username") or r.get("service_user") or "")
                    if p.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                        c = self._delete_sqlite(p, cid, comp, user, token_only=token_only)
                    else:
                        c = self._delete_json(p, cid, comp, user, token_only=token_only)
                    if c:
                        changed.append({"source": str(p), "client_id": cid, "changes": c})
            except Exception as e:
                errors.append({"source": str(p), "error": str(e)})

        if changed:
            return {
                "ok": True,
                "changed": changed,
                "backups": backups,
                "errors": errors,
                "message": (
                    "Da thu hoi token state." if token_only
                    else "Da xoa client registration + token state. Client co the bootstrap lai."
                ),
            }
        return {
            "ok": False,
            "changed": [],
            "backups": backups,
            "errors": errors,
            "message": (
                "Khong tim thay registry/token storage phu hop de thay doi. "
                "Can cung cap integration_adapter_auto.py neu Adapter dung storage rieng."
            ),
        }


def start_local_admin_server(adapter_module, base: Path, port: int | None = None):
    base = Path(base).resolve()
    key_file = Path(os.environ.get("KSNK_ADAPTER_LOCAL_ADMIN_KEY_FILE") or (base / ".adapter_secrets" / "local_admin.key"))
    port = int(port or os.environ.get("KSNK_ADAPTER_LOCAL_ADMIN_PORT", str(DEFAULT_LOCAL_ADMIN_PORT)) or DEFAULT_LOCAL_ADMIN_PORT)
    manager = AdapterClientRegistryManager(adapter_module, base)

    def read_key():
        try:
            return key_file.read_text(encoding="utf-8").strip()
        except Exception:
            return ""

    class Handler(BaseHTTPRequestHandler):
        server_version = "KSNKLocalTokenAdmin/1.0"

        def log_message(self, fmt, *args):
            return

        def _auth(self):
            expected = read_key()
            got = self.headers.get("X-KSNK-Local-Admin-Key", "")
            return bool(expected and secrets.compare_digest(expected, got))

        def _json(self, status, obj):
            raw = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                # The local app_run caller may time out/refresh and close its socket
                # before this thread finishes.  Do not crash/log a server traceback;
                # the next refresh can reuse the short-lived registry cache.
                return None

        def _body(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 1024 * 1024:
                    return {}
                return json.loads(self.rfile.read(n).decode("utf-8")) or {}
            except Exception:
                return {}

        def _allowed(self):
            return self.client_address[0] in ("127.0.0.1", "::1") and self._auth()

        def do_GET(self):
            if not self._allowed():
                return self._json(403, {"ok": False, "error": "LOCAL_ADMIN_FORBIDDEN"})
            path = urllib.parse.urlparse(self.path).path
            if path == "/health":
                return self._json(200, {"ok": True, "service": "ksnk-local-token-admin"})
            if path == "/clients":
                return self._json(200, manager.list_clients())
            return self._json(404, {"ok": False, "error": "NOT_FOUND"})

        def do_POST(self):
            if not self._allowed():
                return self._json(403, {"ok": False, "error": "LOCAL_ADMIN_FORBIDDEN"})
            path = urllib.parse.urlparse(self.path).path
            body = self._body()
            if path == "/clients/revoke":
                r = manager.mutate(
                    client_id=str(body.get("client_id") or ""),
                    computer_name=str(body.get("computer_name") or ""),
                    os_username=str(body.get("os_username") or ""),
                    token_only=True,
                )
                return self._json(200 if r.get("ok") else 409, r)
            if path == "/clients/delete":
                r = manager.mutate(
                    client_id=str(body.get("client_id") or ""),
                    computer_name=str(body.get("computer_name") or ""),
                    os_username=str(body.get("os_username") or ""),
                    token_only=False,
                )
                return self._json(200 if r.get("ok") else 409, r)
            if path == "/clients/delete-all":
                if str(body.get("confirm") or "") != "DELETE_ALL_CLIENTS":
                    return self._json(400, {"ok": False, "message": "Thieu xac nhan DELETE_ALL_CLIENTS."})
                r = manager.mutate(delete_all=True, token_only=False)
                return self._json(200 if r.get("ok") else 409, r)
            return self._json(404, {"ok": False, "error": "NOT_FOUND"})

    httpd = ThreadingHTTPServer((LOCAL_ADMIN_HOST, port), Handler)
    th = threading.Thread(target=httpd.serve_forever, name="ksnk-local-token-admin", daemon=True)
    th.start()
    print(f"[TOKEN ADMIN] Local bridge: http://{LOCAL_ADMIN_HOST}:{port} (localhost only)")
    return httpd
