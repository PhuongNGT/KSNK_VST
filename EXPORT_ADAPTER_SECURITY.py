import sqlite3
import csv
from pathlib import Path
from datetime import datetime, timezone, timedelta

BASE = Path(r"D:\website")
DB = BASE / "integration_auto_security.db"
OUT = BASE / ("SECURITY_REPORT_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
OUT.mkdir(parents=True, exist_ok=True)

VN = timezone(timedelta(hours=7))
log = []

def note(msg):
    print(msg)
    log.append(str(msg))

def export_csv(name, headers, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    note(f"{name}: {len(rows)} rows")

def vn_time(value):
    try:
        if value is None:
            return ""
        return datetime.fromtimestamp(int(value), VN).isoformat()
    except Exception:
        return ""

try:
    if not DB.is_file():
        raise FileNotFoundError(str(DB))

    con = sqlite3.connect(
        DB.resolve().as_uri() + "?mode=ro",
        uri=True,
        timeout=15
    )
    con.execute("PRAGMA query_only=ON")
    con.row_factory = sqlite3.Row

    tables = {
        r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }

    note("KSNK ADAPTER SECURITY DIAGNOSTIC")
    note("Database: integration_auto_security.db")

    if "clients" in tables:
        rows = con.execute("SELECT * FROM clients").fetchall()
        result = []

        for r in rows:
            d = dict(r)
            result.append([
                d.get("client_id", ""),
                d.get("status", ""),
                d.get("scopes_json", ""),
                vn_time(d.get("created_at")),
                vn_time(d.get("last_seen_at")),
                vn_time(d.get("token_issued_at")),
                vn_time(d.get("token_sync_due_at")),
                vn_time(d.get("previous_expires_at")),
                bool(d.get("pending_token_hash")),
                d.get("last_ip", "")
            ])

        export_csv(
            "01_CLIENT_STATUS.csv",
            [
                "client_id", "status", "scopes",
                "created_at_VN", "last_seen_at_VN",
                "token_issued_at_VN", "token_sync_due_at_VN",
                "previous_expires_at_VN",
                "has_pending_token", "last_ip"
            ],
            result
        )

    if "security_audit" in tables:
        rows = con.execute("""
            SELECT at, action, client_id, remote_ip
            FROM security_audit
            ORDER BY at DESC
            LIMIT 5000
        """).fetchall()

        export_csv(
            "02_SECURITY_AUDIT.csv",
            ["time_VN", "action", "client_id", "remote_ip"],
            [
                [
                    vn_time(r["at"]),
                    r["action"],
                    r["client_id"],
                    r["remote_ip"]
                ]
                for r in rows
            ]
        )

        summary = con.execute("""
            SELECT action, COUNT(*) AS total
            FROM security_audit
            GROUP BY action
            ORDER BY total DESC
        """).fetchall()

        export_csv(
            "03_SECURITY_SUMMARY.csv",
            ["action", "total"],
            [[r["action"], r["total"]] for r in summary]
        )

    con.close()
    note("DONE - READ ONLY")

except Exception as e:
    note("ERROR: " + type(e).__name__ + ": " + str(e))

finally:
    (OUT / "KET_QUA_SECURITY.txt").write_text(
        "\n".join(log), encoding="utf-8-sig"
    )
    print("REPORT FOLDER:", OUT)
