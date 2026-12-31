"""IPC original/1 durable acceptance; independent of AI session/PID/SID.
Never enqueue unverified recorder device timestamps into the AI scheduler.
"""
import os,sqlite3,json,hashlib,secrets,datetime,re,threading
import ipc_camera_mapping
from pathlib import Path
from flask import request,jsonify
BASE=Path(__file__).resolve().parent
DB=BASE/'ipc_original_feedback.db'
MAX_BYTES=int(os.getenv('IPC_FEEDBACK_MAX_BYTES','10485760'))
PRIORITY_FILE=BASE/'ipc_verified_priority.json'
PRIORITY_LOCK=threading.RLock()

def _queue_verified(fid, d):
    job,state=ipc_camera_mapping.resolve(d.get('source_reference'),d.get('observation'))
    if not job:return state
    job['feedback_id']=fid
    with PRIORITY_LOCK:
        try:
            rows=json.loads(PRIORITY_FILE.read_text(encoding='utf-8')) if PRIORITY_FILE.is_file() else []
            if not isinstance(rows,list):return 'priority_queue_invalid'
            if any(isinstance(x,dict) and x.get('feedback_id')==fid for x in rows):return 'queued_verified'
            rows.append(job)
            tmp=PRIORITY_FILE.with_name(PRIORITY_FILE.name+'.tmp')
            tmp.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
            os.replace(tmp,PRIORITY_FILE)
            return 'queued_verified'
        except (OSError,ValueError):return 'priority_queue_write_failed'

def canonical(v):
    return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def hash_body(data):
    d=dict(data);d.pop('payload_sha256',None)
    return hashlib.sha256(canonical(d).encode('utf-8')).hexdigest()
def conn():
    c=sqlite3.connect(DB,timeout=10);c.row_factory=sqlite3.Row;c.execute('PRAGMA busy_timeout=10000')
    c.execute("CREATE TABLE IF NOT EXISTS ipc_feedback(feedback_id TEXT PRIMARY KEY,idempotency_key TEXT NOT NULL UNIQUE,payload_sha256 TEXT NOT NULL,review_id TEXT NOT NULL,revision INTEGER NOT NULL,body_json TEXT NOT NULL,received_at TEXT NOT NULL,priority_state TEXT NOT NULL)")
    c.commit();return c
def error(code,msg,status): return jsonify({'ok':False,'error':{'code':code,'message':msg}}),status
def accept():
    if (request.content_length or 0)>MAX_BYTES:return error('PAYLOAD_TOO_LARGE','Feedback exceeds max size',413)
    d=request.get_json(silent=True)
    if not isinstance(d,dict):return error('INVALID_JSON','Expected JSON object',400)
    if d.get('schema_version')!='ipc-original/1' or d.get('source_kind')!='ipc_original':return error('INVALID_SCHEMA','Expected ipc-original/1 source_kind=ipc_original',422)
    fid=str(d.get('feedback_id') or '').strip();rid=str(d.get('review_id') or '').strip();sid=str(d.get('session_id') or '').strip()
    idem=str(request.headers.get('Idempotency-Key') or '').strip();body_idem=str(d.get('idempotency_key') or '').strip()
    if not fid or not rid or not sid.startswith('ipc-') or not idem or idem!=body_idem:return error('INVALID_IDENTITY','feedback_id, review_id, ipc-session and matching Idempotency-Key required',422)
    if d.get('ai_event_id') is not None:return error('INVALID_AI_EVENT','ipc_original requires ai_event_id=null',422)
    try: revision=int(d.get('review_revision'));assert revision>=1 and int(d.get('revision',revision))==revision
    except Exception:return error('INVALID_REVISION','Revision invalid',422)
    ref=d.get('source_reference');obs=d.get('observation');subject=d.get('subject')
    if not isinstance(ref,dict) or not str(ref.get('camera_uid') or '') or not isinstance(obs,dict) or not isinstance(subject,dict) or not str(subject.get('id') or ''):return error('INVALID_SOURCE','camera_uid, observation and subject required',422)
    try: a=float(obs['startSec']);b=float(obs['endSec']);assert 0<=a<=b and b-a<=86400
    except Exception:return error('INVALID_OBSERVATION','Invalid observation time bounds',422)
    if d.get('training_use') is not False or (isinstance(d.get('training_context'),dict) and d['training_context'].get('eligible') is not False):return error('TRAINING_NOT_ALLOWED','IPC original ingestion cannot authorize training',422)
    expected=str(d.get('payload_sha256') or '').lower()
    try: actual=hash_body(d)
    except Exception:return error('INVALID_PAYLOAD','Noncanonical JSON',422)
    if not re.fullmatch('[0-9a-f]{64}',expected) or not secrets.compare_digest(expected,actual):return error('PAYLOAD_HASH_MISMATCH','SHA256 mismatch',422)
    c=conn()
    try:
        c.execute('BEGIN IMMEDIATE')
        old=c.execute('SELECT * FROM ipc_feedback WHERE idempotency_key=? OR feedback_id=?',(idem,fid)).fetchone()
        if old:
            if old['feedback_id']!=fid or old['idempotency_key']!=idem or old['payload_sha256']!=actual:
                c.rollback();return error('IDEMPOTENCY_MISMATCH','ID/key already used with another payload',409)
            c.commit();return jsonify({'accepted':True,'status':'duplicate','duplicate':True,'feedback_id':fid,'idempotency_key':idem,'payload_sha256':actual}),200
        stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
        c.execute('INSERT INTO ipc_feedback VALUES(?,?,?,?,?,?,?,?)',(fid,idem,actual,rid,revision,canonical(d),stamp,'time_unverified'))
        c.commit()
        priority_state=_queue_verified(fid,d)
        c.execute('UPDATE ipc_feedback SET priority_state=? WHERE feedback_id=?',(priority_state,fid));c.commit()
        return jsonify({'accepted':True,'status':'accepted','duplicate':False,'feedback_id':fid,'idempotency_key':idem,'payload_sha256':actual}),201
    except sqlite3.Error:
        c.rollback();return error('STORAGE_UNAVAILABLE','Durable feedback storage unavailable',503)
    finally:c.close()
def lookup(fid,trace=False):
    c=conn()
    try:r=c.execute('SELECT * FROM ipc_feedback WHERE feedback_id=?',(fid,)).fetchone()
    finally:c.close()
    if not r:return error('FEEDBACK_NOT_FOUND','Unknown feedback',404)
    ans={'accepted':True,'status':'accepted','feedback_status':'accepted','feedback_id':r['feedback_id'],'idempotency_key':r['idempotency_key'],'payload_sha256':r['payload_sha256'],'received_at':r['received_at']}
    if trace:ans.update({'archive_status':'not_requested','dataset_status':'not_included','training_status':'not_started','priority_state':r['priority_state']})
    return jsonify(ans),200
def install(app):
    original_post=app.view_functions['feedback_post'];original_get=app.view_functions['feedback_get'];original_trace=app.view_functions['feedback_trace']
    def post():
        d=request.get_json(silent=True)
        if isinstance(d,dict) and d.get('schema_version')=='ipc-original/1':return accept()
        return original_post()
    def get(fid):
        if fid.startswith(''):
            c=conn()
            try: exists=c.execute('SELECT 1 FROM ipc_feedback WHERE feedback_id=?',(fid,)).fetchone() is not None
            finally:c.close()
            if exists:return lookup(fid)
        return original_get(fid)
    def trace(fid):
        c=conn()
        try: exists=c.execute('SELECT 1 FROM ipc_feedback WHERE feedback_id=?',(fid,)).fetchone() is not None
        finally:c.close()
        return lookup(fid,True) if exists else original_trace(fid)
    app.view_functions['feedback_post']=post
    app.view_functions['feedback_get']=get
    app.view_functions['feedback_trace']=trace
