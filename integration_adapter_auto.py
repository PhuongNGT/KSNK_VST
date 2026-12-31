# -*- coding: utf-8 -*-
"""KSNK Connect 1.2.4-r6 service-identity security layer.

Architecture:
    IPC React/NestJS Gateway/BFF :5173 -> Adapter :5002 -> AI :5000

Bootstrap:
    Client ở đây là IPC backend/deployment (service-to-service), KHÔNG phải
    browser hay từng máy/người giám sát. Bootstrap secret được cấp qua runtime
    environment hoặc secret file và không phải mật khẩu tài khoản AI. Sau
    bootstrap, Adapter cấp token riêng cho từng IPC deployment/service identity
    và token được rotate theo chu kỳ.

Business API nằm trong integration_adapter_core.py.
"""
from __future__ import annotations
import os, time, json, hashlib, secrets, sqlite3, socket, ipaddress
from pathlib import Path

from flask import request, jsonify, g

import ipc_transfer_monitor as _ipc_auth_monitor

import integration_adapter_core as core

SECURITY_LAYER_VERSION = core.ADAPTER_BUILD_ID + "+service-security"
VERSION = SECURITY_LAYER_VERSION
app = core.app
BASE = Path(__file__).resolve().parent
SEC_DB = Path(os.environ.get("AI_ADAPTER_AUTO_SECURITY_DB") or (BASE / "integration_auto_security.db"))

BOOTSTRAP_USER = str(os.environ.get("AI_ADAPTER_BOOTSTRAP_USER") or "ksnk-bootstrap")
def _secret_value(env_name: str, file_env_name: str = "") -> str:
    v=str(os.environ.get(env_name) or "").strip()
    if v: return v
    fp=str(os.environ.get(file_env_name) or "").strip() if file_env_name else ""
    if fp:
        try: return Path(fp).read_text(encoding="utf-8").strip()
        except Exception: return ""
    return ""

BOOTSTRAP_PASSWORD = _secret_value("AI_ADAPTER_BOOTSTRAP_PASSWORD","AI_ADAPTER_BOOTSTRAP_PASSWORD_FILE")
TOKEN_SYNC_DAYS = max(1, int(os.environ.get("AI_ADAPTER_TOKEN_SYNC_DAYS") or 7))
TOKEN_SYNC_SEC = TOKEN_SYNC_DAYS * 86400
TOKEN_GRACE_SEC = max(300, int(os.environ.get("AI_ADAPTER_TOKEN_GRACE_SEC") or 3600))
PENDING_MAX_SEC = max(600, int(os.environ.get("AI_ADAPTER_PENDING_TOKEN_MAX_SEC") or 86400))
ENFORCE_FIRST_IP = str(os.environ.get("AI_ADAPTER_ENFORCE_FIRST_IP") or "0").lower() in ("1","true","yes","on")
MAX_ACTIVE_CLIENTS = max(1, int(os.environ.get("AI_ADAPTER_MAX_ACTIVE_CLIENTS") or 20))
TRANSPORT_MODE = str(os.environ.get("AI_ADAPTER_TRANSPORT_MODE") or "private").strip().lower()
TRUST_PROXY_TLS = str(os.environ.get("AI_ADAPTER_TRUST_PROXY_TLS") or "0").lower() in ("1","true","yes","on")
DEFAULT_CLIENT_SCOPES=("sessions:read","media:read","feedback:write")

# AUTO wrapper owns integration authentication; disable the core auth hook to avoid double authentication.
_funcs = list(app.before_request_funcs.get(None, []))
app.before_request_funcs[None] = [f for f in _funcs if getattr(f, "__name__", "") != "auth_api"]


def _now() -> int:
    return int(time.time())


def _hash(v: str) -> str:
    return hashlib.sha256(str(v or "").encode("utf-8")).hexdigest()


def _db():
    c = sqlite3.connect(str(SEC_DB), timeout=30)
    c.row_factory = sqlite3.Row
    return c


def _init_db():
    c = _db()
    c.executescript("""
    CREATE TABLE IF NOT EXISTS clients(
      client_id TEXT PRIMARY KEY,
      computer_hash TEXT NOT NULL,
      username_hash TEXT NOT NULL,
      first_ip TEXT,
      last_ip TEXT,
      current_token_hash TEXT NOT NULL,
      pending_token_hash TEXT,
      previous_token_hash TEXT,
      previous_expires_at INTEGER,
      token_issued_at INTEGER NOT NULL,
      token_sync_due_at INTEGER NOT NULL,
      pending_issued_at INTEGER,
      status TEXT NOT NULL DEFAULT 'active',
      created_at INTEGER NOT NULL,
      last_seen_at INTEGER NOT NULL
    );
    CREATE UNIQUE INDEX IF NOT EXISTS idx_clients_current_token ON clients(current_token_hash);
    CREATE TABLE IF NOT EXISTS security_audit(
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      at INTEGER NOT NULL,
      action TEXT NOT NULL,
      client_id TEXT,
      remote_ip TEXT,
      detail_json TEXT
    );
    """)
    cols={str(r[1]) for r in c.execute("PRAGMA table_info(clients)").fetchall()}
    if "scopes_json" not in cols:
        try: c.execute("ALTER TABLE clients ADD COLUMN scopes_json TEXT")
        except Exception: pass
    default_scopes=json.dumps(list(DEFAULT_CLIENT_SCOPES),separators=(",",":"))
    try: c.execute("UPDATE clients SET scopes_json=? WHERE scopes_json IS NULL OR TRIM(scopes_json)=''",(default_scopes,))
    except Exception: pass
    c.commit(); c.close()


_init_db()


def _audit(action: str, client_id: str = "", detail=None):
    try:
        c = _db()
        c.execute("INSERT INTO security_audit(at,action,client_id,remote_ip,detail_json) VALUES(?,?,?,?,?)",
                  (_now(), action, client_id or None, request.remote_addr,
                   json.dumps(detail or {}, ensure_ascii=False)))
        c.commit(); c.close()
    except Exception:
        pass


def _jerr(status: int, code: str, message: str):
    return jsonify({"ok":False,"error":{"code":code,"message":message},"security_version":VERSION}), status


def _new_token() -> str:
    return "KSNK-" + secrets.token_urlsafe(48)


def _find_token(token: str):
    h = _hash(token)
    c = _db()
    row = c.execute("""SELECT *,
      CASE
        WHEN current_token_hash=? THEN 'current'
        WHEN pending_token_hash=? THEN 'pending'
        WHEN previous_token_hash=? THEN 'previous'
        ELSE '' END AS token_kind
      FROM clients
      WHERE status='active' AND (current_token_hash=? OR pending_token_hash=? OR previous_token_hash=?)
      LIMIT 1""", (h,h,h,h,h,h)).fetchone()
    c.close()
    return row


def _identity_ok(row) -> bool:
    # X-KSNK-Computer = IPC backend node/deployment identifier.
    # X-KSNK-User = IPC service principal/name. Neither field is the human reviewer.
    cid = str(request.headers.get("X-KSNK-Client-ID") or "")
    comp = str(request.headers.get("X-KSNK-Computer") or "")
    user = str(request.headers.get("X-KSNK-User") or "")
    if not cid or not comp or not user:
        return False
    if cid != str(row["client_id"]):
        return False
    if comp and _hash(comp.lower()) != str(row["computer_hash"]):
        return False
    if user and _hash(user.lower()) != str(row["username_hash"]):
        return False
    if ENFORCE_FIRST_IP and row["first_ip"] and str(request.remote_addr or "") != str(row["first_ip"]):
        return False
    return True



def _row_scopes(row):
    try:
        v=json.loads(str(row["scopes_json"] or "[]"))
        return {str(x) for x in v if str(x)} if isinstance(v,list) else set()
    except Exception:
        return set()

def _required_scope(path: str, method: str):
    m=str(method or "GET").upper();p=str(path or "")
    if p.startswith("/integration/v1/security/") or p=="/integration/v1/health": return None
    if p.startswith("/integration/v1/datasets") or p.startswith("/integration/v1/training-jobs") or p.startswith("/integration/v1/models"):
        return "retrain:admin"
    if p.endswith("/media") or p.endswith("/thumbnail"):
        return "media:read"
    if p.startswith("/integration/v1/human-feedback"):
        return "feedback:write"
    if p.startswith("/integration/v1/sessions"):
        return "sessions:read"
    return "sessions:read"

def _transport_allowed():
    mode=TRANSPORT_MODE
    if mode in ("tls","https","required"):
        secure=bool(request.is_secure)
        if TRUST_PROXY_TLS and str(request.headers.get("X-Forwarded-Proto") or "").lower()=="https": secure=True
        return secure,"TLS_REQUIRED" if not secure else ""
    if mode in ("private","internal","lan"):
        try:
            rip=ipaddress.ip_address(str(request.remote_addr or ""))
            return bool(rip.is_private or rip.is_loopback),"PRIVATE_NETWORK_REQUIRED"
        except Exception:
            return False,"PRIVATE_NETWORK_REQUIRED"
    return True,""

@app.before_request
def auto_token_auth():
    p = request.path
    if not p.startswith("/integration/v1/"):
        return None
    allowed,transport_error=_transport_allowed()
    if not allowed:
        return _jerr(426 if transport_error=="TLS_REQUIRED" else 403,transport_error,
                     "Kết nối phải dùng HTTPS/TLS." if transport_error=="TLS_REQUIRED" else "Adapter chỉ cho phép mạng nội bộ/private ở chế độ hiện tại.")
    if p == "/integration/v1/security/bootstrap":
        return None

    a = str(request.headers.get("Authorization") or "")
    if not a.lower().startswith("bearer "):
        return _jerr(401,"UNAUTHORIZED","Thiếu Authorization: Bearer <token>.")
    token = a.split(" ",1)[1].strip()
    row = _find_token(token)
    if not row:
        return _jerr(401,"TOKEN_INVALID","Integration token không hợp lệ.")
    if not _identity_ok(row):
        _audit("identity_mismatch", str(row["client_id"]))
        return _jerr(401,"CLIENT_IDENTITY_MISMATCH","Thiếu hoặc sai X-KSNK-Client-ID / X-KSNK-Computer / X-KSNK-User.")
    required=_required_scope(p,request.method)
    scopes=_row_scopes(row)
    if required and required not in scopes:
        _audit("scope_denied",str(row["client_id"]),{"required":required,"path":p})
        return _jerr(403,"SCOPE_DENIED",f"Client không có quyền {required}.")
    if required=="retrain:admin":
        try:
            remote=ipaddress.ip_address(str(request.remote_addr or ""))
            local_only=bool(remote.is_loopback)
        except Exception:
            local_only=False
        if not local_only:
            _audit("retrain_admin_remote_denied",str(row["client_id"]),{"path":p})
            return _jerr(403,"RETRAIN_ADMIN_LOCAL_ONLY","retrain:admin chỉ được thực hiện cục bộ trên máy AI.")

    kind = str(row["token_kind"] or "")
    now = _now()
    if kind == "previous" and int(row["previous_expires_at"] or 0) < now:
        return _jerr(401,"TOKEN_EXPIRED","Token cũ đã hết thời gian grace.")
    # Pending token is intentionally accepted only for commit/recovery.
    if kind == "pending" and p not in (
        "/integration/v1/security/token/commit",
        "/integration/v1/security/status",
        "/integration/v1/health",
    ):
        return _jerr(409,"TOKEN_NOT_COMMITTED","Token mới chưa được commit.")
    # Previous token may only recover/sync, not access normal business data.
    if kind == "previous" and not p.startswith("/integration/v1/security/"):
        return _jerr(401,"TOKEN_ROTATED","Token đã được xoay; client cần đồng bộ token mới.")

    g.ksnk_client_id = str(row["client_id"])
    g.ksnk_token_kind = kind
    c = _db()
    c.execute("UPDATE clients SET last_seen_at=?,last_ip=? WHERE client_id=?",
              (now, str(request.remote_addr or ""), g.ksnk_client_id))
    c.commit(); c.close()
    return None


@app.post("/integration/v1/security/bootstrap")
def security_bootstrap():
    # Bootstrap is allowed only from a private/loopback address and requires
    # the runtime secret configured outside source. There is no integration
    # bootstrap password fallback in this wrapper.
    try:
        rip=ipaddress.ip_address(str(request.remote_addr or ""))
        if not (rip.is_private or rip.is_loopback):
            return _jerr(403,"BOOTSTRAP_NETWORK_BLOCKED","Bootstrap chỉ cho phép từ mạng nội bộ/private.")
    except Exception:
        return _jerr(403,"BOOTSTRAP_NETWORK_INVALID","Không xác định được IP bootstrap hợp lệ.")
    if not BOOTSTRAP_PASSWORD:
        return _jerr(503,"BOOTSTRAP_SECRET_NOT_CONFIGURED",
                     "AI chưa cấu hình bootstrap secret runtime. Không có mật khẩu mặc định trong source.")
    p = request.get_json(silent=True) or {}
    username = str(p.get("username") or "")
    password = str(p.get("password") or "")
    computer = str(p.get("computer_name") or "").strip()
    os_user = str(p.get("os_username") or "").strip()

    if not computer or not os_user:
        return _jerr(422,"SERVICE_IDENTITY_REQUIRED",
                     "computer_name (IPC backend node/deployment) và os_username (service principal) là bắt buộc.")
    if username != BOOTSTRAP_USER or not secrets.compare_digest(password, BOOTSTRAP_PASSWORD):
        _audit("bootstrap_bad_credential", detail={"computer":computer})
        return _jerr(401,"BOOTSTRAP_CREDENTIAL_INVALID","Sai tài khoản/bootstrap secret.")
    c = _db()
    comp_hash = _hash(computer.lower())
    user_hash = _hash(os_user.lower())
    now = _now()

    # SERVICE CLIENT: each IPC backend deployment/node+service identity gets one
    # client_id/token. Browser/workstation identities are never registered here.
    # Re-bootstrap of the same backend identity is rejected to avoid replacing
    # a live service token accidentally.
    same = c.execute("""SELECT * FROM clients
                        WHERE status='active' AND computer_hash=? AND username_hash=?
                        ORDER BY created_at DESC LIMIT 1""",
                     (comp_hash,user_hash)).fetchone()
    if same:
        c.close()
        _audit("bootstrap_existing_same_client", str(same["client_id"]), {"computer":computer})
        return _jerr(409,"CLIENT_STATE_ALREADY_EXISTS",
                     "IPC backend/service identity này đã đăng ký. Hãy dùng token đang lưu ở IPC secret store hoặc reset đúng client phía AI.")

    active_count = int(c.execute("SELECT COUNT(*) FROM clients WHERE status='active'").fetchone()[0])
    if active_count >= MAX_ACTIVE_CLIENTS:
        c.close()
        _audit("bootstrap_max_clients", detail={"active_count":active_count,"computer":computer})
        return _jerr(403,"MAX_CLIENTS_REACHED",
                     f"Đã đạt giới hạn {MAX_ACTIVE_CLIENTS} IPC service client active.")

    client_id = "ipc-" + secrets.token_hex(12)
    token = _new_token()
    due = now + TOKEN_SYNC_SEC
    scopes_json=json.dumps(list(DEFAULT_CLIENT_SCOPES),separators=(",",":"))
    c.execute("""INSERT INTO clients(
      client_id,computer_hash,username_hash,first_ip,last_ip,current_token_hash,
      token_issued_at,token_sync_due_at,status,created_at,last_seen_at,scopes_json)
      VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
      (client_id,comp_hash,user_hash,str(request.remote_addr or ""),str(request.remote_addr or ""),
       _hash(token),now,due,"active",now,now,scopes_json))
    c.commit(); c.close()
    _audit("bootstrap_success", client_id, {"computer":computer,"sync_days":TOKEN_SYNC_DAYS})
    return jsonify({
        "ok":True,
        "client_id":client_id,
        "token_type":"Bearer",
        "integration_token":token,
        "issued_at":now,
        "next_sync_at":due,
        "sync_interval_days":TOKEN_SYNC_DAYS,
        "scopes":list(DEFAULT_CLIENT_SCOPES),
        "message":"Bootstrap thành công cho IPC backend/service identity. Token này không đại diện browser hay người giám sát.",
    })


@app.get("/integration/v1/security/status")
def security_status():
    cid = g.ksnk_client_id
    c = _db(); row = c.execute("SELECT * FROM clients WHERE client_id=?",(cid,)).fetchone(); c.close()
    return jsonify({
        "ok":True,
        "client_id":cid,
        "token_kind":getattr(g,"ksnk_token_kind",""),
        "token_issued_at":int(row["token_issued_at"]),
        "next_sync_at":int(row["token_sync_due_at"]),
        "sync_interval_days":TOKEN_SYNC_DAYS,
        "scopes":sorted(_row_scopes(row)),
        "transport_mode":TRANSPORT_MODE,
        "server_time":_now(),
    })


@app.post("/integration/v1/security/token/sync")
def security_token_sync():
    cid = g.ksnk_client_id
    force = bool((request.get_json(silent=True) or {}).get("force"))
    c = _db(); row = c.execute("SELECT * FROM clients WHERE client_id=?",(cid,)).fetchone()
    now = _now()
    if not row:
        c.close(); return _jerr(404,"CLIENT_NOT_FOUND","Không tìm thấy client.")

    # Clean abandoned pending token; current token remains valid.
    if row["pending_token_hash"] and now - int(row["pending_issued_at"] or 0) > PENDING_MAX_SEC:
        c.execute("UPDATE clients SET pending_token_hash=NULL,pending_issued_at=NULL WHERE client_id=?",(cid,))
        c.commit()
        row = c.execute("SELECT * FROM clients WHERE client_id=?",(cid,)).fetchone()

    if not force and now < int(row["token_sync_due_at"] or 0):
        due = int(row["token_sync_due_at"])
        c.close()
        return jsonify({"ok":True,"rotated":False,"client_id":cid,"next_sync_at":due,
                        "sync_interval_days":TOKEN_SYNC_DAYS})

    # A sync request made with an old previous token is allowed to recover by
    # creating another pending token while the current token remains safe.
    new_token = _new_token()
    c.execute("UPDATE clients SET pending_token_hash=?,pending_issued_at=? WHERE client_id=?",
              (_hash(new_token), now, cid))
    c.commit(); c.close()
    _audit("token_prepare", cid)
    return jsonify({
        "ok":True,
        "rotated":True,
        "commit_required":True,
        "client_id":cid,
        "integration_token":new_token,
        "prepared_at":now,
        "next_sync_at_after_commit":now + TOKEN_SYNC_SEC,
    })


@app.post("/integration/v1/security/token/commit")
def security_token_commit():
    cid = g.ksnk_client_id
    kind = str(getattr(g,"ksnk_token_kind","") or "")
    c = _db(); row = c.execute("SELECT * FROM clients WHERE client_id=?",(cid,)).fetchone()
    if not row:
        c.close(); return _jerr(404,"CLIENT_NOT_FOUND","Không tìm thấy client.")
    now = _now()

    if kind == "current" and not row["pending_token_hash"]:
        c.close()
        return jsonify({"ok":True,"committed":True,"already_committed":True,
                        "client_id":cid,"next_sync_at":int(row["token_sync_due_at"])})
    if kind != "pending":
        c.close()
        return _jerr(409,"PENDING_TOKEN_REQUIRED","Commit phải dùng token mới vừa được AI cấp.")

    old_hash = str(row["current_token_hash"])
    new_hash = str(row["pending_token_hash"])
    due = now + TOKEN_SYNC_SEC
    c.execute("""UPDATE clients SET
        previous_token_hash=?,previous_expires_at=?,current_token_hash=?,
        pending_token_hash=NULL,pending_issued_at=NULL,
        token_issued_at=?,token_sync_due_at=?
        WHERE client_id=?""",
        (old_hash,now+TOKEN_GRACE_SEC,new_hash,now,due,cid))
    c.commit(); c.close()
    _audit("token_commit", cid, {"next_sync_at":due})
    return jsonify({"ok":True,"committed":True,"client_id":cid,"next_sync_at":due,
                    "old_token_grace_sec":TOKEN_GRACE_SEC})


@app.get("/integration/v1/security/clients/self")
def client_self():
    cid = g.ksnk_client_id
    c = _db(); r = c.execute("SELECT client_id,status,created_at,last_seen_at,token_sync_due_at,scopes_json FROM clients WHERE client_id=?",(cid,)).fetchone(); c.close()
    client=None
    if r:
        client={"client_id":str(r["client_id"]),"status":str(r["status"]),
                "created_at":int(r["created_at"]),"last_seen_at":int(r["last_seen_at"]),
                "next_sync_at":int(r["token_sync_due_at"]),"scopes":sorted(_row_scopes(r))}
    return jsonify({"ok":True,"client":client})


# Surface security version in root without altering core API contracts.
_original_root = app.view_functions.get("root")
if _original_root:
    def root_auto():
        rv = _original_root()
        try:
            payload = rv.get_json() if hasattr(rv,"get_json") else None
            if isinstance(payload,dict):
                payload["auto_security_version"] = VERSION
                payload["token_sync_days"] = TOKEN_SYNC_DAYS
                payload["token_scope"] = "per-client-scoped"
                payload["default_client_scopes"] = list(DEFAULT_CLIENT_SCOPES)
                payload["transport_mode"] = TRANSPORT_MODE
                payload["max_active_clients"] = MAX_ACTIVE_CLIENTS
                return jsonify(payload)
        except Exception:
            pass
        return rv
    app.view_functions["root"] = root_auto


@app.after_request
def _audit_ipc_auth_attempt(response):
    """Log reached HTTP requests (including before_request security rejections).

    This does not alter token validation, scopes, request or response status.
    Never log Authorization headers, token values, secrets or JSON bodies.
    """
    try:
        path=str(request.path or '')
        if path.startswith('/integration/v1/'):
            err=''
            if response.is_json:
                payload=response.get_json(silent=True)
                if isinstance(payload,dict):
                    error=payload.get('error')
                    if isinstance(error,dict):
                        err=str(error.get('code') or '')
            cid=str(getattr(g,'ksnk_client_id','') or request.headers.get('X-KSNK-Client-ID') or '')
            _ipc_auth_monitor.record_ipc_connection(
                remote_ip=str(request.remote_addr or ''), client_id=cid,
                method=request.method, path=path,
                status_code=int(response.status_code),error_code=err,
                authenticated=bool(getattr(g,'ksnk_client_id',None)))
    except Exception:
        pass
    return response
