"""Read-only transport audit for Flask dashboard and Adapter journal.
Only completed HTTP responses are logged. A 206/200 response is not proof the
client persisted the full video. No credential, body, or actual media bytes logged.
"""
from __future__ import annotations
import sqlite3, time, json, re
from pathlib import Path
from datetime import datetime, timezone
from flask import request, jsonify
BASE=Path(__file__).resolve().parent
DB=BASE/'ipc_transport_audit.db'
FEEDBACK_DB=BASE/'ipc_original_feedback.db'
KEEP_ROWS=10000

def connect():
    con=sqlite3.connect(str(DB),timeout=.25)
    con.row_factory=sqlite3.Row
    con.execute('PRAGMA busy_timeout=250')
    con.execute('CREATE TABLE IF NOT EXISTS transfers (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, direction TEXT NOT NULL, category TEXT NOT NULL, reference_id TEXT, method TEXT NOT NULL, status_code INTEGER NOT NULL, status TEXT NOT NULL, bytes_reported INTEGER, note TEXT)')
    # Additive migration: preserve existing audit records/database.
    cols={row[1] for row in con.execute('PRAGMA table_info(transfers)')}
    for name in ('remote_ip','client_id','error_code'):
        if name not in cols:
            con.execute(f'ALTER TABLE transfers ADD COLUMN {name} TEXT')
    con.commit()
    return con

def install_adapter(app):
    @app.after_request
    def _ipc_transfer_log(response):
        try:
            path=str(request.path or '')
            if not path.startswith('/integration/v1/'):return response
            category=None;direction=None;ref=None
            if re.fullmatch(r'/integration/v1/sessions/[^/]+/media',path):
                category='video_http';direction='AI_TO_IPC';ref=path.rsplit('/',2)[-2]
            elif path=='/integration/v1/human-feedback' and request.method=='POST':
                category='ipc_feedback';direction='IPC_TO_AI'
                d=request.get_json(silent=True)
                if isinstance(d,dict):ref=str(d.get('feedback_id') or '')[:128]
            if not category:return response
            code=int(response.status_code)
            if category=='video_http':
                status='HTTP_PARTIAL' if code==206 else ('HTTP_RESPONSE_OK' if code==200 else 'HTTP_ERROR')
            else:
                status='ACCEPTED' if code==201 else ('DUPLICATE' if code==200 else 'REJECTED')
            # Response size is not byte-transfer confirmation. Do not log Range headers.
            size=response.calculate_content_length() if category=='video_http' else None
            c=connect()
            try:
                c.execute('INSERT INTO transfers(created_at,direction,category,reference_id,method,status_code,status,bytes_reported,note) VALUES(?,?,?,?,?,?,?,?,?)',
                    (datetime.now(timezone.utc).isoformat(),direction,category,ref,request.method,code,status,size,
                     'HTTP response only; not proof client stored full file' if category=='video_http' else ''))
                c.execute('DELETE FROM transfers WHERE id IN (SELECT id FROM transfers ORDER BY id DESC LIMIT -1 OFFSET ?)',(KEEP_ROWS,))
                c.commit()
            finally:c.close()
        except Exception:
            pass # dashboard must never break an IPC transfer
        return response


def record_ipc_connection(*, remote_ip='', client_id='', method='', path='', status_code=0, error_code='', authenticated=False):
    """Audit HTTP requests that reached Adapter; never store token/secret/body.

    Called from the existing security wrapper's after_request handler, including
    authentication failures blocked by before_request. Best-effort only.
    """
    try:
        method=str(method or '')[:12]
        path=str(path or '').split('?',1)[0]
        if not path.startswith('/integration/v1/'):
            return False
        code=int(status_code)
        err=str(error_code or '')[:96]
        if code in (401,403,426) or err in ('TOKEN_EXPIRED','TOKEN_ROTATED','TOKEN_INVALID',
            'TOKEN_NOT_COMMITTED','CLIENT_IDENTITY_MISMATCH','SCOPE_DENIED',
            'BOOTSTRAP_CREDENTIAL_INVALID','BOOTSTRAP_SECRET_NOT_CONFIGURED'):
            status='AUTH_FAILED'
        elif authenticated:
            status='CONNECTED' if code < 400 else 'REQUEST_FAILED'
        elif path=='/integration/v1/security/bootstrap' and code < 400:
            status='BOOTSTRAP_OK'
        else:
            status='REQUEST_FAILED' if code>=400 else 'UNVERIFIED'
        # Persist only sanitized metadata; IP/client are limited in length.
        c=connect()
        try:
            c.execute('INSERT INTO transfers(created_at,direction,category,reference_id,method,status_code,status,bytes_reported,note,remote_ip,client_id,error_code) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                      (datetime.now(timezone.utc).isoformat(),'IPC_TO_AI','ipc_connection',None,
                       method,code,status,None,path[:240],str(remote_ip)[:64],str(client_id)[:128],err))
            c.execute('DELETE FROM transfers WHERE id IN (SELECT id FROM transfers ORDER BY id DESC LIMIT -1 OFFSET ?)',(KEEP_ROWS,))
            c.commit()
        finally:
            c.close()
        return True
    except Exception:
        return False

def status_snapshot(limit=75):
    limit=max(1,min(200,int(limit)))
    result={'ok':True,'journal_available':DB.exists(),'received_feedback_total':0,'priority_counts':{},'transfer_counts':{},'rows':[], 'sampled_at':datetime.now(timezone.utc).isoformat(),
            'scope_note':'HTTP 200/206 means Adapter responded; IPC file integrity/storage is not confirmed. Only IPC original feedback has durable acceptance tracking.'}
    if DB.exists():
        try:
            c=sqlite3.connect(f'file:{DB}?mode=ro',uri=True,timeout=.3);c.row_factory=sqlite3.Row
            result['rows']=[dict(x) for x in c.execute('SELECT created_at,direction,category,reference_id,method,status_code,status,bytes_reported,remote_ip,client_id,error_code,note FROM transfers ORDER BY id DESC LIMIT ?', (limit,)).fetchall()]
            result['transfer_counts']={r['status']:r['n'] for r in c.execute('SELECT status,COUNT(*) AS n FROM transfers GROUP BY status')}
            c.close()
        except sqlite3.Error:
            result['journal_error']='BUSY_OR_UNAVAILABLE'
    if FEEDBACK_DB.exists():
        try:
            c=sqlite3.connect(f'file:{FEEDBACK_DB}?mode=ro',uri=True,timeout=.3);c.row_factory=sqlite3.Row
            result['received_feedback_total']=c.execute('SELECT COUNT(*) FROM ipc_feedback').fetchone()[0]
            result['priority_counts']={r['priority_state']:r['n'] for r in c.execute('SELECT priority_state,COUNT(*) AS n FROM ipc_feedback GROUP BY priority_state')}
            # Include older received feedback even if journal was only recently enabled.
            existing={r.get('reference_id') for r in result['rows'] if r.get('category')=='ipc_feedback'}
            for r in c.execute('SELECT received_at,feedback_id,priority_state FROM ipc_feedback ORDER BY received_at DESC LIMIT ?', (min(limit,50),)):
                if r['feedback_id'] not in existing:
                    result['rows'].append({'created_at':r['received_at'],'direction':'IPC_TO_AI','category':'ipc_feedback_stored',
                       'reference_id':r['feedback_id'],'method':'DB','status_code':201,'status':'STORED', 'priority_state':r['priority_state'],'bytes_reported':None})
            c.close()
            result['rows'].sort(key=lambda r:str(r.get('created_at') or ''),reverse=True)
            result['rows']=result['rows'][:limit]
        except sqlite3.Error:result['feedback_db_error']='BUSY_OR_UNAVAILABLE'
    return result
