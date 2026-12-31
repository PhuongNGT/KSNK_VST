# -*- coding: utf-8 -*-
"""Revoke ALL active KSNK R6 Adapter client tokens while preserving audit/history.

Run on the AI server next to integration_auto_security.db.
This does NOT delete AI model/session data. It revokes service clients so every IPC
client must bootstrap again. A timestamped DB backup is created first.
"""
from pathlib import Path
import sqlite3, shutil, time, sys

BASE = Path(__file__).resolve().parent
DB = BASE / 'integration_auto_security.db'

if not DB.exists():
    raise SystemExit(f'Không tìm thấy {DB.name} trong {BASE}')

stamp = time.strftime('%Y%m%d_%H%M%S')
backup = BASE / f'integration_auto_security.before_reset_{stamp}.db'
shutil.copy2(DB, backup)

c = sqlite3.connect(str(DB), timeout=30)
try:
    c.execute('BEGIN IMMEDIATE')
    rows = c.execute("SELECT client_id FROM clients WHERE status='active'").fetchall()
    ids = [r[0] for r in rows]
    now = int(time.time())
    c.execute("""
        UPDATE clients
           SET status='revoked',
               pending_token_hash=NULL,
               pending_issued_at=NULL,
               previous_token_hash=NULL,
               previous_expires_at=NULL
         WHERE status='active'
    """)
    for cid in ids:
        c.execute("INSERT INTO security_audit(at,action,client_id,remote_ip,detail_json) VALUES(?,?,?,?,?)",
                  (now,'admin_reset_all_tokens',cid,'local-admin','{"reason":"manual full rebootstrap"}'))
    c.commit()
finally:
    c.close()

print(f'[PASS] Revoked clients: {len(ids)}')
for cid in ids:
    print(' -', cid)
print('[PASS] Audit/history preserved.')
print('[PASS] Backup:', backup)
print('[NEXT] Trên từng IPC client: xóa token local rồi bootstrap lại.')
