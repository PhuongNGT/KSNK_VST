# -*- coding: utf-8 -*-
"""
SMART KSNK AI Integration Adapter v1.2.4-r6

Selected additions:
- IPC API CONTRACT
- FEEDBACK CONTRACT
- DATASET/RETRAIN TRACE
- SECURITY HANDOFF
- OPENAPI FINAL

AI core/app_run.py is NOT modified.
"""
import os,re,json,time,hashlib,sqlite3,secrets,threading,platform,subprocess,mimetypes,uuid,socket,queue,base64,shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime, timezone, timedelta
from urllib.parse import quote
import requests
from flask import Flask,jsonify,request,Response,send_file,g

VERSION="1.2.4"
CONTRACT_VERSION="1.0"
ADAPTER_BUILD_ID="1.2.7-r11b-procedure-classification-nonblock-start+v96-r1"
BASE=Path(__file__).resolve().parent
CFG_PATH=BASE/"config_integration.json"
SECRETS_PATH=BASE/".adapter_secrets.json"
DB_PATH=BASE/"integration_adapter.db"

DEFAULT={
 "ai_backend_url":"http://127.0.0.1:5000",
 "listen_host":"0.0.0.0",
 "listen_port":5002,
 "connect_timeout_sec":5,
 "read_timeout_sec":60,
 "verify_tls":False,
 "ai_service_username":"",
 "ai_service_password":"",
 "integration_service_token":"",
 "snapshot_ttl_sec":10,
 "session_index_refresh_sec":10,
 "snapshot_retention_sec":600,
 "media_probe_timeout_sec":3,
 "retention_video_days":3,
 "session_media_retention_days":0,
 "retention_feedback_days":3650,
 "deployment_name":"SMART-KSNK-AI-ADAPTER"
}

KSNK_TZ=timezone(timedelta(hours=7), name="Asia/Bangkok")

def now_dt():
    return datetime.now(KSNK_TZ)

def now_iso():
    return now_dt().isoformat()

def _load_json_file(path):
    try:
        if Path(path).exists():
            d=json.loads(Path(path).read_text(encoding="utf-8"))
            return d if isinstance(d,dict) else {}
    except Exception:
        pass
    return {}

def load_cfg():
    c=dict(DEFAULT)
    c.update(_load_json_file(CFG_PATH))
    # Runtime secret file created by START_ADAPTER on first run.
    sec=_load_json_file(SECRETS_PATH)
    for k in ("ai_service_username","ai_service_password","integration_service_token"):
        if sec.get(k):
            c[k]=sec[k]
    env={
      "AI_ADAPTER_BACKEND_URL":"ai_backend_url",
      "AI_ADAPTER_AI_USERNAME":"ai_service_username",
      "AI_ADAPTER_AI_PASSWORD":"ai_service_password",
      "AI_ADAPTER_SERVICE_TOKEN":"integration_service_token",
    }
    for ek,ck in env.items():
        v=os.environ.get(ek)
        if v:
            c[ck]=v
    c["ai_backend_url"]=str(c.get("ai_backend_url") or "http://127.0.0.1:5000").rstrip("/")
    return c

CFG=load_cfg()
AI_BASE=CFG["ai_backend_url"]

app=Flask(__name__)
HTTP=requests.Session()
AUTH_LOCK=threading.Lock()
AUTH_AT=0.0
SNAP_LOCK=threading.Lock()
SNAP={}
DURATION_CACHE_LOCK=threading.Lock()
DURATION_CACHE={}
MEDIA_PROBE_LOCK=threading.Lock()
MEDIA_PROBE_CACHE={}
MEDIA_PROBE_INFLIGHT=set()
MEDIA_PROBE_EXECUTOR=ThreadPoolExecutor(max_workers=max(1,int(os.environ.get("AI_ADAPTER_MEDIA_PROBE_WORKERS") or 4)))

LOCAL_SESSION_ROOT=BASE/"runs"/"video_output"/"sessions"
V96_MANIFEST_ROOT=BASE/"runs"/"video_output"/"session_manifests"

# ============================================================
# DB
# ============================================================
# SQLite concurrency hardening for IPC reads + background index refresh.
# WAL lets /sessions read while the index worker is writing.
# busy_timeout prevents transient writer contention from immediately surfacing
# as "database is locked".
_SQLITE_INIT_LOCK=threading.RLock()
_SQLITE_WAL_READY=False

def db():
    global _SQLITE_WAL_READY
    c=sqlite3.connect(str(DB_PATH),timeout=30,isolation_level=None)
    c.row_factory=sqlite3.Row
    try:
        c.execute("PRAGMA busy_timeout=15000")
        c.execute("PRAGMA foreign_keys=ON")
        with _SQLITE_INIT_LOCK:
            if not _SQLITE_WAL_READY:
                try:
                    mode=str(c.execute("PRAGMA journal_mode=WAL").fetchone()[0] or "").lower()
                    _SQLITE_WAL_READY=(mode=="wal")
                except sqlite3.OperationalError:
                    # Another process/old Adapter may briefly own the DB.
                    # Continue; busy_timeout + later connections can recover.
                    pass
        try:
            c.execute("PRAGMA synchronous=NORMAL")
        except Exception:
            pass
    except Exception:
        pass
    # Preserve legacy transaction semantics after connection PRAGMAs.
    c.isolation_level=""
    return c

def table_columns(conn, table):
    try:
        return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    except Exception:
        return set()

def init_db():
    c=db()
    c.executescript("""
    CREATE TABLE IF NOT EXISTS session_registry(
      source_key TEXT PRIMARY KEY,
      session_id TEXT NOT NULL UNIQUE,
      camera_id TEXT NOT NULL,
      video_name TEXT NOT NULL,
      first_seen_at TEXT NOT NULL,
      last_seen_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS feedback(
      feedback_id TEXT PRIMARY KEY,
      idempotency_key TEXT NOT NULL UNIQUE,
      trace_id TEXT NOT NULL UNIQUE,
      session_id TEXT NOT NULL,
      revision INTEGER NOT NULL,
      supersedes_feedback_id TEXT,
      effective INTEGER NOT NULL DEFAULT 1,
      feedback_status TEXT NOT NULL DEFAULT 'accepted',
      training_use INTEGER NOT NULL DEFAULT 0,
      dataset_status TEXT NOT NULL DEFAULT 'pending',
      dataset_version TEXT,
      training_job_id TEXT,
      payload_sha256 TEXT,
      payload_json TEXT NOT NULL,
      received_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS datasets(
      dataset_version TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      source TEXT NOT NULL,
      status TEXT NOT NULL,
      locked INTEGER NOT NULL DEFAULT 0,
      parent_version TEXT,
      sample_count INTEGER,
      created_at TEXT NOT NULL,
      notes TEXT
    );

    CREATE TABLE IF NOT EXISTS dataset_feedback(
      dataset_version TEXT NOT NULL,
      feedback_id TEXT NOT NULL,
      added_at TEXT NOT NULL,
      PRIMARY KEY(dataset_version,feedback_id)
    );

    CREATE TABLE IF NOT EXISTS training_jobs(
      training_job_id TEXT PRIMARY KEY,
      dataset_version TEXT NOT NULL,
      status TEXT NOT NULL,
      model_version TEXT,
      created_at TEXT NOT NULL,
      started_at TEXT,
      completed_at TEXT,
      notes TEXT
    );

    CREATE TABLE IF NOT EXISTS models(
      model_version TEXT PRIMARY KEY,
      training_job_id TEXT,
      dataset_version TEXT,
      status TEXT NOT NULL,
      production INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL,
      notes TEXT
    );

    CREATE TABLE IF NOT EXISTS audit_trail(
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      action TEXT NOT NULL,
      object_id TEXT,
      at TEXT NOT NULL,
      detail_json TEXT
    );
    """)
    # Compatibility migration from earlier Adapter schemas.
    def _cols(table):
        try:
            return {str(r[1]) for r in c.execute(f"PRAGMA table_info({table})").fetchall()}
        except Exception:
            return set()

    fb_cols=_cols("feedback")
    migrations=[
      ("trace_id","TEXT"),
      ("feedback_status","TEXT NOT NULL DEFAULT 'accepted'"),
      ("training_use","INTEGER NOT NULL DEFAULT 0"),
      ("dataset_status","TEXT NOT NULL DEFAULT 'pending'"),
      ("dataset_version","TEXT"),
      ("training_job_id","TEXT"),
      ("payload_sha256","TEXT"),
    ]
    for col,decl in migrations:
        if col not in fb_cols:
            try:
                c.execute(f"ALTER TABLE feedback ADD COLUMN {col} {decl}")
            except Exception:
                pass

    # Populate trace_id for rows created by v1.0/v1.1.
    try:
        rows=c.execute("SELECT feedback_id,trace_id FROM feedback").fetchall()
        for r in rows:
            if not r["trace_id"]:
                tr="trace_"+hashlib.sha256(str(r["feedback_id"]).encode()).hexdigest()[:24]
                c.execute("UPDATE feedback SET trace_id=? WHERE feedback_id=?",(tr,r["feedback_id"]))
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_feedback_trace_id ON feedback(trace_id)")
    except Exception:
        pass

    # MFH is immutable Version 1 baseline.
    c.execute("""
      INSERT OR IGNORE INTO datasets
      (dataset_version,name,source,status,locked,parent_version,sample_count,created_at,notes)
      VALUES(?,?,?,?,?,?,?,?,?)
    """,(
      "MFH_V1","MFH Baseline V1","MFH","baseline",1,None,None,now_iso(),
      "Mốc dataset gốc. Không ghi đè hoặc trộn trực tiếp feedback vào MFH_V1."
    ))
    c.commit(); c.close()

init_db()

def audit_log(action,obj="",detail=None):
    try:
        c=db()
        c.execute("INSERT INTO audit_trail(action,object_id,at,detail_json) VALUES(?,?,?,?)",
                  (action,str(obj or ""),now_iso(),json.dumps(detail or {},ensure_ascii=False)))
        c.commit(); c.close()
    except Exception:
        pass

def _request_id():
    try:
        return str(getattr(g,"request_id","") or "")
    except Exception:
        return ""

def api_meta():
    return {
      "request_id":_request_id() or ("req_"+uuid.uuid4().hex[:24]),
      "contract_version":CONTRACT_VERSION,
      "adapter_build_id":ADAPTER_BUILD_ID,
    }

def jerr(status,code,msg,details=None):
    d={"ok":False,"error":{"code":code,"message":msg},"generated_at":now_iso(),**api_meta()}
    if details is not None:
        d["error"]["details"]=details
    return jsonify(d),status

@app.before_request
def assign_request_context():
    if request.path.startswith("/integration/v1/"):
        rid=str(request.headers.get("X-Request-ID") or "").strip()
        g.request_id=rid[:128] if rid else ("req_"+uuid.uuid4().hex[:24])

@app.after_request
def add_contract_headers(response):
    if request.path.startswith("/integration/v1/"):
        response.headers["X-Request-ID"]=_request_id()
        response.headers["X-Contract-Version"]=CONTRACT_VERSION
        response.headers["X-Adapter-Build-ID"]=ADAPTER_BUILD_ID
        if response.status_code != 304 and response.is_json:
            try:
                data=response.get_json(silent=True)
                if isinstance(data,dict):
                    data.setdefault("request_id",_request_id() or ("req_"+uuid.uuid4().hex[:24]))
                    data.setdefault("contract_version",CONTRACT_VERSION)
                    data.setdefault("adapter_build_id",ADAPTER_BUILD_ID)
                    data.setdefault("generated_at",now_iso())
                    response.set_data(json.dumps(data,ensure_ascii=False,separators=(",",":")))
                    response.mimetype="application/json"
            except Exception:
                pass
    return response

def canonical_payload_json(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))

@app.errorhandler(404)
def integration_json_404(err):
    if request.path.startswith("/integration/v1/"):
        return jerr(404,"NOT_FOUND","Integration endpoint không tồn tại.")
    return err

@app.errorhandler(405)
def integration_json_405(err):
    if request.path.startswith("/integration/v1/"):
        return jerr(405,"METHOD_NOT_ALLOWED","HTTP method không được hỗ trợ cho endpoint này.")
    return err

@app.errorhandler(500)
def integration_json_500(err):
    if request.path.startswith("/integration/v1/"):
        return jerr(500,"INTERNAL_ERROR","Adapter gặp lỗi nội bộ; tra request_id trong log để đối chiếu.", {"retryable":False})
    return err

def payload_sha256(value):
    return hashlib.sha256(canonical_payload_json(value).encode("utf-8")).hexdigest()

def payload_sha256_from_text(value):
    try:
        return payload_sha256(json.loads(str(value or "{}")))
    except Exception:
        return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()

def feedback_hash_material(value):
    d=dict(value or {}) if isinstance(value,dict) else value
    if isinstance(d,dict):
        d.pop("payload_sha256",None)
    return d

def feedback_payload_sha256(value):
    return payload_sha256(feedback_hash_material(value))

# ============================================================
# Service auth
# ============================================================
@app.before_request
def auth_api():
    if not request.path.startswith("/integration/v1/"):
        return None
    exp=str(CFG.get("integration_service_token") or "")
    if not exp:
        return jerr(503,"SERVICE_TOKEN_NOT_CONFIGURED","Integration service token chưa được cấu hình.")
    a=str(request.headers.get("Authorization") or "")
    if not a.lower().startswith("bearer "):
        return jerr(401,"UNAUTHORIZED","Thiếu Authorization: Bearer <service-token>.")
    tok=a.split(" ",1)[1].strip()
    if not secrets.compare_digest(tok,exp):
        return jerr(401,"UNAUTHORIZED","Bearer token không hợp lệ.")
    return None

# ============================================================
# Existing AI login
# ============================================================
def creds():
    return str(CFG.get("ai_service_username") or ""),str(CFG.get("ai_service_password") or "")

def ai_login(force=False):
    global AUTH_AT
    u,p=creds()
    if not u or not p:
        raise RuntimeError("Chưa cấu hình tài khoản dịch vụ AI.")
    with AUTH_LOCK:
        if not force and AUTH_AT and time.time()-AUTH_AT<120:
            return True
        r=HTTP.post(AI_BASE+"/login",data={"username":u,"password":p},
                    timeout=(CFG["connect_timeout_sec"],CFG["read_timeout_sec"]),
                    verify=CFG["verify_tls"],allow_redirects=False)
        if r.status_code not in (200,302,303):
            raise RuntimeError(f"AI login HTTP {r.status_code}")
        if r.status_code==200 and "password" in (r.text or "").lower():
            raise RuntimeError("AI login không thành công")
        AUTH_AT=time.time()
        return True

def ai_req(method,path,**kw):
    ai_login(False)
    kw.setdefault("timeout",(CFG["connect_timeout_sec"],CFG["read_timeout_sec"]))
    kw.setdefault("verify",CFG["verify_tls"])
    kw.setdefault("allow_redirects",False)
    r=HTTP.request(method,AI_BASE+path,**kw)
    if r.status_code in (301,302,303,307,308) and "/login" in str(r.headers.get("Location","")):
        ai_login(True)
        r=HTTP.request(method,AI_BASE+path,**kw)
    return r

def ai_json(path,params=None):
    r=ai_req("GET",path,params=params or {})
    if r.status_code!=200:
        raise RuntimeError(f"{path} HTTP {r.status_code}")
    try:
        return r.json()
    except Exception:
        raise RuntimeError(f"{path} không trả JSON")

# ============================================================
# Media / duration / session helpers
# ============================================================
def _date_time_from_video(video):
    n=os.path.basename(str(video or ""))
    m=re.search(r"_(\d{8})_(\d{6})",n)
    if m:
        return m.group(1),m.group(2)
    m=re.search(r"(\d{8})",n)
    return (m.group(1),None) if m else (None,None)

def resolve_local_session_path(cam,video):
    video=os.path.basename(str(video or ""))
    if not video:
        return None

    cam_ids=_v96_storage_camera_ids(cam)
    if not cam_ids:
        return None

    # A canonicalized copy/hardlink may also have a semantic camera token in
    # the basename. Try both the supplied basename and camera-token variants.
    names=[video]
    supplied_cam=os.path.basename(str(cam or ""))
    aid=_v96_ai_camera_id(supplied_cam)
    legacy=V96_LEGACY_CAMERA_ID.get(aid)
    if legacy and aid:
        for old,new in ((legacy,aid),(aid,legacy)):
            if old and old in video:
                alt=video.replace(old,new)
                if alt not in names:
                    names.append(alt)

    d,_=_date_time_from_video(video)
    date_dirs=[]
    if d:
        date_dirs=[d,f"{d[:4]}-{d[4:6]}-{d[6:8]}"]

    candidates=[]
    for cid in cam_ids:
        for nm in names:
            for date_dir in date_dirs:
                candidates += [
                    LOCAL_SESSION_ROOT/cid/date_dir/nm,
                    LOCAL_SESSION_ROOT/cid/date_dir/"session"/nm,
                    LOCAL_SESSION_ROOT/cid/date_dir/"Session"/nm,
                ]
            candidates.append(LOCAL_SESSION_ROOT/cid/nm)

    for p in candidates:
        try:
            if p.is_file():
                return str(p.resolve())
        except Exception:
            pass

    # Last-resort bounded recursive lookup under only the two known camera roots.
    for cid in cam_ids:
        root=LOCAL_SESSION_ROOT/cid
        try:
            if root.is_dir():
                wanted=set(names)
                for dp,dns,fns in os.walk(str(root)):
                    dns[:]=[x for x in dns if x.lower() not in ("thumbnails","__pycache__")]
                    hit=next((nm for nm in wanted if nm in fns),None)
                    if hit:
                        return str(Path(dp,hit).resolve())
        except Exception:
            pass
    return None

def probe_duration_sec(path):
    if not path:
        return None
    try:
        p=Path(path); st=p.stat()
        key=f"{p.resolve()}|{int(st.st_mtime)}|{int(st.st_size)}"
    except Exception:
        return None
    with DURATION_CACHE_LOCK:
        if key in DURATION_CACHE:
            return DURATION_CACHE[key]
    v=None
    try:
        cp=subprocess.run([
          "ffprobe","-v","error","-show_entries","format=duration",
          "-of","default=noprint_wrappers=1:nokey=1",str(p)
        ],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=8)
        if cp.returncode==0 and (cp.stdout or "").strip():
            v=round(float((cp.stdout or "").strip().splitlines()[-1]),3)
    except Exception:
        v=None
    with DURATION_CACHE_LOCK:
        DURATION_CACHE[key]=v
    return v


def _media_file_identity(path):
    if not path:
        return None,None,None
    try:
        p=Path(path); st=p.stat()
        return p,st,f"{p.resolve()}|{int(st.st_mtime_ns)}|{int(st.st_size)}"
    except Exception:
        return None,None,None

def _media_generation_id(path):
    p,st,key=_media_file_identity(path)
    if not key:
        return None
    return "media-"+hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]

def _deep_probe_media(path):
    """Validate one MP4 outside the list request.

    Preferred check is ffprobe. If ffprobe is unavailable, OpenCV first-frame
    decode is used as an equivalent fallback. We never classify a stable file
    as corrupt only because the validation tool itself is missing.
    """
    p,st,key=_media_file_identity(path)
    if not p or not st:
        return {"status":"missing","validation":"file-not-found","duration_sec":None,"checked_at":now_iso()}
    age=max(0.0,time.time()-float(st.st_mtime))
    if int(st.st_size)<2048 or age<6.0:
        return {"status":"processing","validation":"file-still-changing","duration_sec":None,"checked_at":now_iso()}
    try:
        cp=subprocess.run([
          "ffprobe","-v","error","-select_streams","v:0",
          "-show_entries","stream=codec_type:format=duration,format_name",
          "-of","json",str(p)
        ],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
          timeout=max(1,int(CFG.get("media_probe_timeout_sec",3))))
        if cp.returncode==0:
            data=json.loads(cp.stdout or "{}")
            streams=data.get("streams") or []
            fmt=data.get("format") or {}
            try: dur=float(fmt.get("duration") or 0)
            except Exception: dur=0.0
            if streams and dur>0.05:
                return {"status":"ready","validation":"ffprobe","duration_sec":round(dur,3),"checked_at":now_iso()}
            return {"status":"corrupt","validation":"ffprobe-invalid","duration_sec":None,"checked_at":now_iso()}
        return {"status":"corrupt","validation":"ffprobe-failed","duration_sec":None,"checked_at":now_iso()}
    except FileNotFoundError:
        pass
    except subprocess.TimeoutExpired:
        return {"status":"processing","validation":"ffprobe-timeout-retry","duration_sec":None,"checked_at":now_iso()}
    except Exception:
        pass
    try:
        import cv2
        cap=cv2.VideoCapture(str(p))
        ok=bool(cap.isOpened())
        frame_ok=False
        fps=float(cap.get(cv2.CAP_PROP_FPS) or 0) if ok else 0.0
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if ok else 0
        if ok:
            frame_ok,_=cap.read()
        cap.release()
        dur=(frames/fps) if fps>0.01 else 0.0
        if ok and frame_ok:
            return {"status":"ready","validation":"opencv-decode","duration_sec":round(dur,3) if dur>0 else None,"checked_at":now_iso()}
        return {"status":"corrupt","validation":"opencv-decode-failed","duration_sec":None,"checked_at":now_iso()}
    except Exception as e:
        # KSNK contract: existence/size alone is never enough to publish ready.
        return {"status":"failed","validation":"media-validator-unavailable","duration_sec":None,"checked_at":now_iso(),"reason":"ffprobe/opencv unavailable"}

def _store_media_probe(key,result):
    if not key:
        return result
    with MEDIA_PROBE_LOCK:
        MEDIA_PROBE_CACHE[key]=dict(result or {})
        MEDIA_PROBE_INFLIGHT.discard(key)
    return result

def _probe_worker(path,key):
    try:
        return _store_media_probe(key,_deep_probe_media(path))
    except Exception:
        return _store_media_probe(key,{"status":"failed","validation":"probe-exception","duration_sec":None,"checked_at":now_iso()})

def media_readiness(path,schedule=True,sync=False):
    p,st,key=_media_file_identity(path)
    if not p or not st:
        return {"status":"missing","validation":"file-not-found","duration_sec":None,"checked_at":None}
    age=max(0.0,time.time()-float(st.st_mtime))
    if int(st.st_size)<2048 or age<6.0:
        return {"status":"processing","validation":"file-still-changing","duration_sec":None,"checked_at":None}
    with MEDIA_PROBE_LOCK:
        cached=MEDIA_PROBE_CACHE.get(key)
    if cached:
        return dict(cached)
    if sync:
        return _store_media_probe(key,_deep_probe_media(path))
    if schedule:
        submit=False
        with MEDIA_PROBE_LOCK:
            if key not in MEDIA_PROBE_INFLIGHT:
                MEDIA_PROBE_INFLIGHT.add(key); submit=True
        if submit:
            MEDIA_PROBE_EXECUTOR.submit(_probe_worker,str(p),key)
        return {"status":"processing","validation":"validation-pending","duration_sec":None,"checked_at":None}
    return {"status":"processing","validation":"not-yet-validated","duration_sec":None,"checked_at":None}

def summary_sidecar_from_path(path):
    if not path:
        return {}
    pp=Path(path)
    for sp in (pp.with_suffix(".summary.json"),Path(str(pp)+".summary.json")):
        try:
            if sp.is_file():
                d=json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(d,dict):
                    return d
        except Exception:
            pass
    return {}

def summary_sidecar(cam,video):
    return summary_sidecar_from_path(resolve_local_session_path(cam,video))

def observed_iso(video,time_text=None):
    d,t=_date_time_from_video(video)
    if not d:
        return None
    if not t:
        tt=re.sub(r"\D","",str(time_text or ""))
        t=tt[:6] if len(tt)>=6 else "000000"
    try:
        return datetime.strptime(d+t,"%Y%m%d%H%M%S").replace(tzinfo=KSNK_TZ).isoformat()
    except Exception:
        return None

def normalize_class(v):
    s=str(v or "").strip().lower()
    folded=s.replace("đ","d")
    if s in ("none","no_wash","khong_rua_tay","không rửa tay") or "khong_rua" in folded:
        return "no_wash"
    if s in ("routine","thuong_quy","thường quy") or "thuong_quy" in folded or "thuong quy" in folded:
        return "routine"
    if s in ("surgical","ngoai_khoa","ngoại khoa") or "ngoai_khoa" in folded or "ngoai khoa" in folded:
        return "surgical"
    return "unclassified"

def extract_ai_classification(summary,compare=None):
    """Resolve the IPC 4-class contract from app_run's FINAL procedure result.

    Priority:
      1) final_decision.procedure_type
      2) final_procedure_type
      3) procedure_type
      4) wash_type
      5) legacy compare/label fields

    review_required is intentionally NOT a classification.  A Session may be
    surgical/routine AND review_required=True at the same time.
    """
    if isinstance(summary,dict):
        final=summary.get("final_decision") if isinstance(summary.get("final_decision"),dict) else {}

        # Authoritative app_run result.
        vals=[
            final.get("procedure_type"),
            summary.get("final_procedure_type"),
            summary.get("procedure_type"),
            summary.get("wash_type"),
        ]
        for v in vals:
            c=normalize_class(v)
            if c!="unclassified":
                return c

    # Compare data is enrichment only; it must never override final summary JSON.
    vals=[]
    if isinstance(compare,dict):
        vals += [compare.get(k) for k in (
            "procedure_type","final_procedure_type","wash_type",
            "ai_class","ai_classification","classification","bucket","ai_label"
        )]

    if isinstance(summary,dict):
        final=summary.get("final_decision") if isinstance(summary.get("final_decision"),dict) else {}
        vals += [final.get(k) for k in ("class","code","label")]
        vals += [summary.get(k) for k in ("classification","final_class","final_label","decision")]

    for v in vals:
        c=normalize_class(v)
        if c!="unclassified":
            return c
    return "unclassified"


def _v96_manifest_ai_classification(d):
    """Read procedure from V96 manifest without treating REVIEW_REQUIRED as a class."""
    if not isinstance(d,dict):
        return "unclassified"

    trace=d.get("decision_trace") if isinstance(d.get("decision_trace"),dict) else {}
    fusion=trace.get("fusion_analysis") if isinstance(trace.get("fusion_analysis"),dict) else {}

    vals=[
        fusion.get("procedure_type"),
        d.get("final_procedure_type"),
        d.get("procedure_type"),
        d.get("procedure_suggestion"),
        d.get("ai_classification"),
    ]
    for v in vals:
        c=normalize_class(v)
        if c!="unclassified":
            return c
    return "unclassified"


def _v96_manifest_review_required(d):
    if not isinstance(d,dict):
        return False
    if isinstance(d.get("review_required"),bool):
        return bool(d.get("review_required"))
    trace=d.get("decision_trace") if isinstance(d.get("decision_trace"),dict) else {}
    fusion=trace.get("fusion_analysis") if isinstance(trace.get("fusion_analysis"),dict) else {}
    return bool(fusion.get("review_required") is True or str(d.get("ai_classification") or "")=="review_required")

def extract_steps(summary):
    if not isinstance(summary,dict):
        return []
    vals=[]
    who=summary.get("who_fallback_analysis")
    if isinstance(who,dict):
        vals += who.get("steps_seen") or []
    for k in ("steps_seen","steps","detected_steps","procedure_steps"):
        if isinstance(summary.get(k),list):
            vals += summary[k]
    out=[]; seen=set()
    for x in vals:
        label=str(x.get("label") or x.get("name") or x.get("step") or "") if isinstance(x,dict) else str(x)
        label=label.strip()
        if label and label not in seen:
            seen.add(label); out.append(label)
    return out[:50]

def extract_evidence(summary,sid):
    raw=[]
    if isinstance(summary,dict):
        for k in ("evidence_timeline","evidence","evidence_segments","segments","timeline"):
            if isinstance(summary.get(k),list):
                raw += summary[k]
    out=[]
    for i,x in enumerate(raw):
        if not isinstance(x,dict):
            continue
        code=str(x.get("criterion_code") or x.get("code") or x.get("criterion") or x.get("step") or f"EVID-{i+1:03d}")
        st=x.get("start_seconds",x.get("start_sec",x.get("start",x.get("t0"))))
        en=x.get("end_seconds",x.get("end_sec",x.get("end",x.get("t1"))))
        res=str(x.get("ai_result") or x.get("result") or x.get("status") or "unknown").lower()
        res={"true":"pass","false":"fail","ok":"pass","passed":"pass","failed":"fail","na":"not_applicable"}.get(res,res)
        if res not in ("pass","fail","not_applicable","unknown"):
            res="unknown"
        conf=x.get("confidence")
        try: conf=float(conf) if conf is not None else None
        except Exception: conf=None
        eid="ev_"+hashlib.sha256(f"{sid}|{code}|{st}|{en}|{i}".encode()).hexdigest()[:20]
        out.append({"evidence_id":eid,"criterion_code":code,"start_seconds":st,"end_seconds":en,
                    "ai_result":res,"confidence":conf})
    return out

def metrics_snapshot(summary):
    if not isinstance(summary,dict):
        return {}
    out={}
    for k in ("active_sec","raw_active_sec","water_time","motion_v","raw_motion_v","avg_far",
              "v48_forearm_contact_hits","v48_forearm_contact_duration_sec",
              "v48_forearm_scrub_confirmed","v53_soap_confirmed","final_decision"):
        if k in summary:
            v=summary[k]
            if isinstance(v,(str,int,float,bool,dict,list)) or v is None:
                out[k]=v
    return out



# ============================================================================
# V96 R2 camera identity compatibility
# ============================================================================
V96_LEGACY_CAMERA_ID={
    "dsa_l6":"cam1",
    "pttn_l6":"cam2",
    "gmhs_1_2":"cam3",
    "gmhs_3_6":"cam4",
    "gmhs_7_10":"cam6",
    "gmhs_11_14":"cam8",
    "cam9":"cam9",
    "pm15":"cam10",
}
V96_CAMERA_DISPLAY_NAME={
    "dsa_l6":"DSA L6.4",
    "pttn_l6":"VST L6",
    "gmhs_1_2":"GMHS 1-2",
    "gmhs_3_6":"GMHS 3-6 (3)",
    "gmhs_7_10":"GMHS 7-10(4)",
    "gmhs_11_14":"GMHS 11-14(5)",
    "cam9":"RUA TAY 4B L4.83",
    "pm15":"PM15",
}
V96_AI_CAMERA_FROM_LEGACY={v:k for k,v in V96_LEGACY_CAMERA_ID.items()}

def _v96_cam_norm(v):
    s=str(v or "").strip().lower()
    s=re.sub(r"\s+"," ",s)
    return s

V96_AI_CAMERA_FROM_DISPLAY={
    _v96_cam_norm(name):aid for aid,name in V96_CAMERA_DISPLAY_NAME.items()
}
V96_CAMERA_REGISTRY_CACHE={"at":0.0,"items":{}}
V96_CAMERA_REGISTRY_LOCK=threading.RLock()

def _v96_fetch_camera_registry(force=False):
    now=time.time()
    with V96_CAMERA_REGISTRY_LOCK:
        if (not force and V96_CAMERA_REGISTRY_CACHE["items"] and
            now-float(V96_CAMERA_REGISTRY_CACHE["at"] or 0)<30):
            return dict(V96_CAMERA_REGISTRY_CACHE["items"])
    items={}
    try:
        r=ai_req("GET","/api/v96/camera_registry",params={"refresh":"1" if force else "0"})
        if r.status_code==200:
            d=r.json() or {}
            for x in d.get("items") or []:
                if not isinstance(x,dict):continue
                aid=str(x.get("ai_camera_id") or "")
                if aid:items[aid]=x
    except Exception as e:
        print(f"[ADAPTER][V96-CAMERA] registry fallback: {type(e).__name__}")
    if not items:
        # Compatibility-only fallback. Names remain unverified.
        for aid,legacy in V96_LEGACY_CAMERA_ID.items():
            items[aid]={"ai_camera_id":aid,"camera_id":legacy,"legacy_camera_id":legacy,
                        "camera_uid":None,"display_name":None,"display_name_source":"unverified",
                        "mapping_status":"unknown"}
    with V96_CAMERA_REGISTRY_LOCK:
        V96_CAMERA_REGISTRY_CACHE["at"]=time.time()
        V96_CAMERA_REGISTRY_CACHE["items"]=items
    return dict(items)

def _v96_identity(ai_camera_id):
    aid=str(ai_camera_id or "")
    return dict(_v96_fetch_camera_registry(False).get(aid) or {
        "ai_camera_id":aid,
        "camera_id":V96_LEGACY_CAMERA_ID.get(aid,aid),
        "legacy_camera_id":V96_LEGACY_CAMERA_ID.get(aid,aid),
        "display_name":None,
        "display_name_source":"unverified",
    })

def _v96_ai_camera_id(external_or_ai):
    c=str(external_or_ai or "").strip()
    if not c:
        return c
    # Normalize legacy/user-entered variants before any lookup.
    n=_v96_cam_norm(c)
    compact=re.sub(r"[^a-z0-9]+","",n)
    special={
        "cam9":"cam9",
        "camera9":"cam9",
        "cam09":"cam9",
        "cam10":"pm15",
        "cam010":"pm15",
        "cam1":"dsa_l6",
        "cam01":"dsa_l6",
        "cam2":"pttn_l6",
        "cam02":"pttn_l6",
        "cam3":"gmhs_1_2",
        "cam03":"gmhs_1_2",
        "cam4":"gmhs_3_6",
        "cam04":"gmhs_3_6",
        "cam6":"gmhs_7_10",
        "cam06":"gmhs_7_10",
        "cam8":"gmhs_11_14",
        "cam08":"gmhs_11_14",
    }
    if compact in special:
        return special[compact]
    if c in V96_LEGACY_CAMERA_ID:
        return c
    if c in V96_AI_CAMERA_FROM_LEGACY:
        return V96_AI_CAMERA_FROM_LEGACY[c]
    return V96_AI_CAMERA_FROM_DISPLAY.get(n,c)

def _v96_display_camera_name(ai_or_external):
    aid=_v96_ai_camera_id(ai_or_external)
    ident=_v96_identity(aid)
    return str(
        ident.get("display_name")
        or V96_CAMERA_DISPLAY_NAME.get(aid)
        or aid
    )

def _v96_external_camera_id(ai_camera_id):
    # KSNK3 currently builds the camera dropdown from camera_name but submits that
    # selected value as camera_id.  Returning the same public value in both fields
    # keeps the already-deployed IPC filter working without changing KSNK3.
    aid=_v96_ai_camera_id(ai_camera_id)
    return _v96_display_camera_name(aid)

def _v96_storage_camera_ids(ai_or_external):
    """Canonical semantic ID first, then legacy camX; used for old/new media."""
    aid=_v96_ai_camera_id(ai_or_external)
    vals=[]
    for x in (aid,V96_LEGACY_CAMERA_ID.get(aid)):
        x=str(x or "").strip()
        if x and x not in vals:
            vals.append(x)
    if aid=="cam9":
        for x in ("cam9","cam 9","cam_9","cam-9"):
            if x not in vals:
                vals.append(x)
    return vals

# ============================================================================
# V96 manifest-first compatibility extension
# ============================================================================
def _v96_read_manifest(path):
    try:
        d=json.loads(Path(path).read_text(encoding="utf-8"));return d if isinstance(d,dict) else {}
    except Exception:return {}

def _v96_manifest_for_media(cam,video,path=None):
    summary=summary_sidecar_from_path(path) if path else {}
    event_id=str(summary.get("v96_event_id") or "")
    if not event_id:return {}
    d,_=_date_time_from_video(video)
    if d:
        p=V96_MANIFEST_ROOT/str(cam)/str(d)/(event_id+".session.json")
        if p.is_file():return _v96_read_manifest(p)
    return {}

def _v96_manifest_rows():
    rows=[]
    try:
        if not V96_MANIFEST_ROOT.is_dir():return rows
        for p in V96_MANIFEST_ROOT.rglob("*.session.json"):
            d=_v96_read_manifest(p)
            if d.get("session_id") and d.get("ai_camera_id"):rows.append((p,d))
    except Exception as e:print(f"[ADAPTER][V96-MANIFEST] scan: {type(e).__name__}")
    return rows

def _v96_public_manifest(d):
    anchor=d.get("source_anchor") if isinstance(d.get("source_anchor"),dict) else None
    tl=d.get("media_timeline") if isinstance(d.get("media_timeline"),dict) else None
    return {"session_id":str(d.get("session_id") or d.get("event_id") or ""),"event_id":d.get("event_id"),"wash_sid":d.get("wash_sid"),
      "camera_id":_v96_display_camera_name(str(d.get("ai_camera_id") or d.get("camera_id") or "")),"ai_camera_id":_v96_ai_camera_id(str(d.get("ai_camera_id") or d.get("camera_id") or "")),"legacy_camera_id":V96_LEGACY_CAMERA_ID.get(_v96_ai_camera_id(str(d.get("ai_camera_id") or d.get("camera_id") or "")),_v96_ai_camera_id(str(d.get("ai_camera_id") or d.get("camera_id") or ""))),"camera_uid":_v96_identity(_v96_ai_camera_id(str(d.get("ai_camera_id") or d.get("camera_id") or ""))).get("camera_uid"),"camera_name":_v96_display_camera_name(str(d.get("ai_camera_id") or d.get("camera_id") or "")),"recorder_id":_v96_identity(str(d.get("ai_camera_id") or d.get("camera_id") or "")).get("recorder_id"),"recorder_channel":_v96_identity(str(d.get("ai_camera_id") or d.get("camera_id") or "")).get("recorder_channel_ui"),
      "observed_at":d.get("observed_at"),"analysis_status":d.get("analysis_status"),"ai_status":d.get("analysis_status"),
      "ai_classification":_v96_manifest_ai_classification(d),"review_required":_v96_manifest_review_required(d),
      "media_status":d.get("media_status","missing"),"media_reason":d.get("media_reason"),"media_revision":d.get("media_revision"),"artifact_id":d.get("artifact_id"),"artifact_sha256":d.get("artifact_sha256"),
      "source_anchor":anchor,"decision_trace":d.get("decision_trace") or {},"media_timeline":tl,"wash_active_sec":d.get("wash_active_sec"),"event_span_sec":d.get("event_span_sec"),
      "media_duration_sec":(tl or {}).get("media_duration_sec") if tl else None,"manifest_revision":d.get("manifest_revision"),"updated_at":d.get("updated_at"),"pipeline_version":d.get("build_id")}

# ============================================================
# Stable session registry
# ============================================================
def canonical_session_id(cam,video,conn=None):
    """
    Stable adapter ID persisted in SQLite.

    When called from the persistent-index refresh, reuse the caller's SQLite
    connection.  Opening a second writer while the index connection already
    owns a write transaction can raise ``sqlite3.OperationalError: database is
    locked`` and make every later Session normalize fail.

    Collision guard:
    historical/migrated files can share cam+date+SID+PID.
    If the human-readable candidate already belongs to another source_key,
    append a deterministic short hash instead of raising UNIQUE constraint.
    """
    cam=str(cam or "")
    video=os.path.basename(str(video or ""))
    own_conn = conn is None
    c = conn if conn is not None else db()

    # Preserve an existing SID for this exact video_name across camera aliases.
    # This is critical after camX -> semantic migration.
    try:
        existing=c.execute(
            "SELECT source_key,session_id,camera_id FROM session_registry WHERE video_name=? ORDER BY last_seen_at DESC LIMIT 1",
            (video,)
        ).fetchone()
    except Exception:
        existing=None
    if existing:
        sid=str(existing["session_id"])
        try:
            c.execute("UPDATE session_registry SET last_seen_at=? WHERE session_id=?",(now_iso(),sid))
            if own_conn:c.commit()
        except Exception:
            pass
        if own_conn:c.close()
        return sid

    cam=_v96_ai_camera_id(cam)
    key=f"{cam}|{video}"
    r=c.execute("SELECT session_id FROM session_registry WHERE source_key=?",(key,)).fetchone()
    if r:
        c.execute("UPDATE session_registry SET last_seen_at=? WHERE source_key=?",(now_iso(),key))
        if own_conn:
            c.commit()
        sid=r["session_id"]
        if own_conn:
            c.close()
        return sid

    d,_=_date_time_from_video(video)
    sm=re.search(r"(?i)SID0*(\\d+)",video)
    pm=re.search(r"(?i)PID0*(\\d+)",video)
    if cam and d and sm and pm:
        base_sid=f"sid-{cam}-{d}-{int(sm.group(1)):06d}-{int(pm.group(1))}"
    else:
        base_sid="sid-"+hashlib.sha256(key.encode()).hexdigest()[:28]

    sid=base_sid
    owned=c.execute("SELECT source_key FROM session_registry WHERE session_id=?",(sid,)).fetchone()
    if owned and str(owned["source_key"])!=key:
        sid=base_sid+"-"+hashlib.sha256(key.encode()).hexdigest()[:8]

    # Extremely defensive second collision guard.
    n=0
    while True:
        owned=c.execute("SELECT source_key FROM session_registry WHERE session_id=?",(sid,)).fetchone()
        if not owned or str(owned["source_key"])==key:
            break
        n+=1
        sid=base_sid+"-"+hashlib.sha256((key+"|"+str(n)).encode()).hexdigest()[:10]

    ts=now_iso()
    try:
        c.execute("""INSERT INTO session_registry
          (source_key,session_id,camera_id,video_name,first_seen_at,last_seen_at)
          VALUES(?,?,?,?,?,?)""",(key,sid,cam,video,ts,ts))
        if own_conn:
            c.commit()
    except sqlite3.IntegrityError:
        # Another worker may have inserted concurrently.
        r=c.execute("SELECT session_id FROM session_registry WHERE source_key=?",(key,)).fetchone()
        if r:
            sid=r["session_id"]
        else:
            if own_conn:
                c.close()
            raise
    if own_conn:
        c.close()
    return sid

def compare_index(comp):
    rows=comp.get("rows") or comp.get("items") or comp.get("data") or []
    idx={}
    for r in rows:
        if isinstance(r,dict):
            fn=os.path.basename(str(r.get("video") or r.get("filename") or r.get("file") or ""))
            if fn:
                idx[fn]=r
    return rows,idx

def normalize_session(v,compare=None,db_conn=None,sync_probe=False):
    cam=str(v.get("cam") or v.get("camera_id") or "")
    video=str(v.get("filename") or v.get("video") or v.get("file") or "")
    sid=canonical_session_id(cam,video,conn=db_conn)
    path=resolve_local_session_path(cam,video)
    summary=summary_sidecar_from_path(path)
    ev=extract_evidence(summary,sid)
    d=v.get("duration_seconds",v.get("duration_sec",v.get("duration")))
    try: d=float(d) if d is not None else None
    except Exception: d=None

    probe=media_readiness(path,schedule=not bool(sync_probe),sync=bool(sync_probe)) if path else {
      "status":"missing","validation":"file-not-found","duration_sec":None,"checked_at":None
    }
    media_status=str(probe.get("status") or "missing")
    if d is None and probe.get("duration_sec") is not None:
        try: d=float(probe.get("duration_sec"))
        except Exception: d=None

    updated_at=None; generation=None
    if path:
        try:
            st=Path(path).stat()
            updated_at=datetime.fromtimestamp(st.st_mtime,KSNK_TZ).isoformat()
            generation=_media_generation_id(path)
        except Exception:
            pass

    model_version=None; pipeline_version=None
    if isinstance(summary,dict):
        model_version=summary.get("model_version") or summary.get("ai_model_version")
        pipeline_version=summary.get("pipeline_version") or summary.get("app_version") or summary.get("source_version")

    playable=(media_status=="ready")
    v96m=_v96_manifest_for_media(cam,video,path)
    v96pub=_v96_public_manifest(v96m) if v96m else {}
    _aid=_v96_ai_camera_id(cam)
    _public_cam=_v96_display_camera_name(_aid)
    base_out={
      "session_id":sid,
      # KSNK3 compatibility: frontend selects camera_name and backend filters camera_id.
      # Therefore these two public fields intentionally match.
      "camera_id":_public_cam,
      "camera_name":_public_cam,
      # Stable technical identities remain available separately.
      "ai_camera_id":_aid,
      "legacy_camera_id":V96_LEGACY_CAMERA_ID.get(_aid,_aid),
      "camera_uid":_v96_identity(_aid).get("camera_uid"),
      "camera_name_source":_v96_identity(_aid).get("display_name_source") or "it_snapshot",
      "recorder_id":_v96_identity(_aid).get("recorder_id"),
      "recorder_channel":_v96_identity(_aid).get("recorder_channel_ui"),
      "observed_at":observed_iso(video,v.get("time") or v.get("observed_at")),
      "duration_seconds":d,
      "duration_sec":d,
      "ai_classification":extract_ai_classification(summary,compare),
      "ai_status":"completed" if path else "failed",
      "model_version":model_version,
      "pipeline_version":pipeline_version,
      "media_status":media_status,
      "media_validation":probe.get("validation"),
      "media_generation_id":generation,
      "updated_at":updated_at,
      "video_url":f"/integration/v1/sessions/{sid}/media" if playable else None,
      "thumbnail_url":f"/integration/v1/sessions/{sid}/thumbnail" if playable else None,
      "evidence_available":bool(ev),
      "video_name":video,
      "_path":path,
      "_summary":summary,
      "_evidence":ev
    }
    # Preserve the authoritative procedure class before manifest enrichment.
    _summary_class=extract_ai_classification(summary,compare)

    for _k,_v in v96pub.items():
        if _v is not None:
            base_out[_k]=_v

    # R11 classification contract:
    # - app_run final procedure is authoritative when available;
    # - manifest may provide a valid class only as fallback;
    # - review_required stays an independent boolean and never overwrites class.
    _manifest_class=normalize_class(base_out.get("ai_classification"))
    if _summary_class!="unclassified":
        base_out["ai_classification"]=_summary_class
        base_out["classification_source"]="summary_final_procedure"
    elif _manifest_class!="unclassified":
        base_out["ai_classification"]=_manifest_class
        base_out["classification_source"]="manifest_procedure_fallback"
    else:
        base_out["ai_classification"]="unclassified"
        base_out["classification_source"]="unclassified"

    if "review_required" not in base_out:
        _fd=summary.get("final_decision") if isinstance(summary,dict) and isinstance(summary.get("final_decision"),dict) else {}
        base_out["review_required"]=bool(
            _fd.get("review_required") is True
            or (summary.get("review_required") is True if isinstance(summary,dict) else False)
        )

    # R10: physical MP4 validation is authoritative for playability.
    # Manifest data enriches the Session but may not downgrade/upgrade the actual
    # file readiness independently of the validator result.
    physical_status=str(probe.get("status") or "missing")
    base_out["media_status"]=physical_status
    base_out["media_validation"]=probe.get("validation")
    base_out["media_generation_id"]=generation
    if probe.get("duration_sec") is not None:
        try:
            _pd=float(probe.get("duration_sec"))
            base_out["duration_seconds"]=_pd
            base_out["duration_sec"]=_pd
        except Exception:
            pass
    playable=(physical_status=="ready")
    base_out["video_url"]=f"/integration/v1/sessions/{sid}/media" if playable else None
    base_out["thumbnail_url"]=f"/integration/v1/sessions/{sid}/thumbnail" if playable else None
    return base_out


def _compact_date(date):
    d=re.sub(r"\D","",str(date or ""))
    if len(d)>=8:
        return d[:8]
    return now_dt().strftime("%Y%m%d")


def _local_camera_ids(cam="all"):
    c=str(cam or "all").strip()
    if c and c!="all":
        return [os.path.basename(c)]
    out=[]
    try:
        if LOCAL_SESSION_ROOT.is_dir():
            for p in LOCAL_SESSION_ROOT.iterdir():
                if p.is_dir() and re.fullmatch(r"[A-Za-z0-9_-]+",p.name):
                    out.append(p.name)
    except Exception:
        pass
    return sorted(set(out), key=lambda x:int(re.search(r"\d+",x).group()) if re.search(r"\d+",x) else 9999)


def _local_session_files(date,cam="all"):
    """Fast local equivalent of app_run /summary/cut_videos.

    Adapter is deployed beside app_run.py and therefore shares
    runs/video_output/sessions.  Reading finalized MP4 names locally avoids
    blocking on the heavy Flask dashboard while YOLO/hourly analysis is busy.
    """
    compact=_compact_date(date)
    dashed=f"{compact[:4]}-{compact[4:6]}-{compact[6:8]}"
    rows=[]; seen=set(); now=time.time()
    for cam_id in _local_camera_ids(cam):
        for dname in (compact,dashed):
            root=LOCAL_SESSION_ROOT/cam_id/dname
            if not root.is_dir():
                continue
            scan_dirs=[root]
            # Legacy layouts sometimes add one Session/session level.
            for sub in (root/"session",root/"Session"):
                if sub.is_dir(): scan_dirs.append(sub)
            for folder in scan_dirs:
                try:
                    names=list(folder.iterdir())
                except Exception:
                    continue
                for p in names:
                    try:
                        if not p.is_file() or p.suffix.lower()!=".mp4":
                            continue
                        fn=p.name; low=fn.lower()
                        if low.endswith(("_clean.mp4","_overlay.mp4","_raw.mp4")):
                            continue
                        key=(cam_id,fn)
                        if key in seen:
                            continue
                        st=p.stat()
                        # Keep the Session in the catalog even while the file is
                        # still being finalized. normalize_session() will expose
                        # media_status=processing and will not publish a video URL.
                        seen.add(key)
                        rows.append({"cam":cam_id,"filename":fn})
                    except Exception:
                        continue
    return rows


def _build_local_snapshot(date,cam="all",reason="local-primary"):
    rows=_local_session_files(date,cam)
    sessions=[]
    for v in rows:
        try:
            sessions.append(normalize_session(v,None))
        except Exception as e:
            print(f"[ADAPTER][LOCAL] skip media: {type(e).__name__}")
    sessions.sort(key=lambda x:(str(x.get("observed_at") or ""),str(x.get("video_name") or "")), reverse=True)
    kpi={
      "cut_session_total":len(sessions),
      "ai_event_total":len(sessions),
      "comparison_row_total":0,
      "media_available_total":sum(1 for x in sessions if x["media_status"]=="ready"),
      "media_missing_total":sum(1 for x in sessions if x["media_status"]=="missing"),
      "media_processing_total":sum(1 for x in sessions if x["media_status"]=="processing"),
      "media_corrupt_total":sum(1 for x in sessions if x["media_status"]=="corrupt"),
      "media_failed_total":sum(1 for x in sessions if x["media_status"]=="failed"),
      "duration_available_total":sum(1 for x in sessions if x["duration_seconds"] is not None),
    }
    can=json.dumps({"date":date,"cam":cam,"ids":[x["session_id"] for x in sessions],"kpi":kpi,"source":reason},sort_keys=True)
    return {"date":date,"camera_id":cam,"generated_at":now_iso(),
            "snapshot_version":"snap-"+hashlib.sha256(can.encode()).hexdigest()[:20],
            "kpi":kpi,"sessions":sessions,"data_source":reason}


def snapshot(date,cam="all",force=False):
    key=f"{date}|{cam}"
    ttl=max(1,int(CFG.get("snapshot_ttl_sec",60)))
    with SNAP_LOCK:
        old=SNAP.get(key)
        if old and not force and time.time()-old["t"]<ttl:
            return old["v"]

    # LOCAL-FIRST: this is the same canonical Session directory used by app_run.
    # It stays responsive even while /summary/cut_videos is blocked by analysis.
    out=_build_local_snapshot(date,cam,"local-session-scan")

    # Optional light enrichment from compare_data. Never block the IPC contract.
    # Disabled by default; enable only if the AI dashboard is known to respond fast.
    if str(os.environ.get("AI_ADAPTER_ENRICH_FROM_BACKEND") or "0").lower() in ("1","true","yes","on"):
        try:
            # Preserve existing login session if available, but cap the request tightly.
            ai_login(False)
            r=HTTP.get(AI_BASE+"/summary/compare_data",params={"date":date,"cam":cam},
                       timeout=(2,5),verify=CFG["verify_tls"],allow_redirects=False)
            if r.status_code==200:
                comp=r.json(); crows,cidx=compare_index(comp)
                # Re-normalize only to enrich classification fields; paths remain local.
                enriched=[]
                for x in out["sessions"]:
                    fn=x.get("video_name")
                    v={"cam":x.get("camera_id"),"filename":fn,
                       "duration_seconds":x.get("duration_seconds")}
                    enriched.append(normalize_session(v,cidx.get(fn)))
                out["sessions"]=enriched
                out["kpi"]["comparison_row_total"]=len(crows)
                for k in ("ai_event_total","total_ai_events","total_events","legacy_camera_summary_equivalent","total_ai","total"):
                    if k in comp:
                        try: out["kpi"]["ai_event_total"]=int(comp[k]); break
                        except Exception: pass
                out["data_source"]="local-session-scan+compare-enrichment"
        except Exception as e:
            print(f"[ADAPTER][ENRICH] skipped: {type(e).__name__}")

    with SNAP_LOCK:
        SNAP[key]={"t":time.time(),"v":out}
    return out

def public_session(s):
    return {k:v for k,v in s.items() if not k.startswith("_")}

def find_session(sid,date=None,cam="all"):
    # Persistent index is authoritative for catalog/detail, including missing/expired media.
    try:
        c=db();r=c.execute("SELECT session_json FROM session_index_v124 WHERE session_id=?",(sid,)).fetchone();c.close()
        if r:
            pub=json.loads(r["session_json"] or "{}")
            path=resolve_local_session_path(str(pub.get("ai_camera_id") or _v96_ai_camera_id(pub.get("camera_id")) or ""),str(pub.get("video_name") or pub.get("video") or ""))
            pub["_path"]=path if path and Path(path).is_file() else None
            pub["_summary"]=summary_sidecar_from_path(path) if pub.get("_path") else {}
            pub["_evidence"]=extract_evidence(pub.get("_summary") or {}, sid)
            return pub
    except Exception:
        pass
    c=db()
    r=c.execute("SELECT camera_id,video_name FROM session_registry WHERE session_id=?",(sid,)).fetchone()
    c.close()
    if r:
        return normalize_session({"cam":r["camera_id"],"filename":r["video_name"]},None)
    if date:
        ss=snapshot(date,cam)
        for x in ss["sessions"]:
            if x["session_id"]==sid:
                return x
    return None

# ============================================================
# Health
# ============================================================
@app.get("/")
def root():
    return jsonify({"service":"SMART KSNK AI Integration Adapter","service_version":VERSION,
                    "contract_version":CONTRACT_VERSION,"port":CFG["listen_port"],
                    "ai_core_modified":False})

@app.get("/integration/v1/health")
def health():
    """Lightweight and sanitized health endpoint.

    No heavy summary call is made and no filesystem path, RTSP URL or credential
    is returned to IPC.
    """
    out={"ok":True,"service":"ai-integration-adapter","service_version":VERSION,
         "deployment_name":CFG.get("deployment_name"),"generated_at":now_iso(),
         **api_meta(),"checks":{}}
    try:
        c=db(); c.execute("SELECT 1"); c.close()
        out["checks"]["adapter_db"]={"ok":True}
    except Exception as e:
        print(f"[ADAPTER][HEALTH] database: {type(e).__name__}")
        out["ok"]=False; out["checks"]["adapter_db"]={"ok":False,"reason":"database-unavailable"}

    try:
        host="127.0.0.1"; port=5000
        m=re.match(r"^https?://([^/:]+)(?::(\d+))?",str(AI_BASE))
        if m:
            host=m.group(1); port=int(m.group(2) or (443 if str(AI_BASE).startswith("https://") else 80))
        with socket.create_connection((host,port),timeout=2.0):
            pass
        out["checks"]["ai_core"]={"ok":True,"tcp":True}
    except Exception as e:
        print(f"[ADAPTER][HEALTH] ai_core: {type(e).__name__}")
        out["ok"]=False; out["checks"]["ai_core"]={"ok":False,"tcp":False,"reason":"ai-core-unreachable"}

    try:
        exists=LOCAL_SESSION_ROOT.is_dir()
        out["checks"]["session_storage"]={"ok":exists}
        if not exists: out["ok"]=False
    except Exception as e:
        print(f"[ADAPTER][HEALTH] session_storage: {type(e).__name__}")
        out["ok"]=False; out["checks"]["session_storage"]={"ok":False,"reason":"session-storage-unavailable"}
    ffprobe_ok=bool(shutil.which("ffprobe"));opencv_ok=False
    if not ffprobe_ok:
        try:
            import cv2 as _cv2
            opencv_ok=True
        except Exception:
            opencv_ok=False
    out["checks"]["media_validator"]={"ok":bool(ffprobe_ok or opencv_ok),"ffprobe":ffprobe_ok,"opencv_fallback":opencv_ok}
    out["checks"]["evidence_clip_tool"]={"ok":bool(shutil.which("ffmpeg"))}
    if not out["checks"]["media_validator"]["ok"] or not out["checks"]["evidence_clip_tool"]["ok"]:out["ok"]=False
    return jsonify(out),(200 if out["ok"] else 503)


@app.get("/integration/v1/cameras")
def v96_cameras_registry():
    """Exact eight cameras; public camera_id==camera_name for deployed KSNK3."""
    force=str(request.args.get("refresh") or "").lower() in ("1","true","yes","on")
    reg=_v96_fetch_camera_registry(force=force)
    order=("dsa_l6","pttn_l6","gmhs_1_2","gmhs_3_6","gmhs_7_10","gmhs_11_14","cam9","pm15")
    items=[]
    for aid in order:
        x=dict(reg.get(aid) or {})
        for k in list(x.keys()):
            if "password" in k.lower() or "credential" in k.lower() or "rtsp" in k.lower():
                x.pop(k,None)
        public_name=_v96_display_camera_name(aid)
        x["ai_camera_id"]=aid
        x["legacy_camera_id"]=V96_LEGACY_CAMERA_ID.get(aid,aid)
        x["camera_id"]=public_name
        x["camera_name"]=public_name
        x["display_name"]=public_name
        items.append(x)
    return jsonify({"ok":True,"schema_version":"camera_registry_v96_r3_ksnk3_compat",
                    "items":items,"generated_at":now_iso(),**api_meta()})

@app.get("/integration/v1/sessions/<session_id>/source-time")
def v96_resolve_source_time(session_id):
    import math
    s=find_session(session_id)
    if not s: return jerr(404,"SESSION_NOT_FOUND","Không tìm thấy phiên",{"retryable":False})
    try:
        t=float(request.args.get("t"))
        if not math.isfinite(t) or t<0: raise ValueError()
    except (TypeError,ValueError):
        return jerr(400,"INVALID_TIME","t phải là số giây hữu hạn không âm",{"retryable":False})
    tl=s.get("media_timeline")
    if not isinstance(tl,dict):
        return jerr(409,"TIMELINE_UNAVAILABLE","Phiên chưa có media timeline",{"retryable":False})
    # R3 manufactured original/output PTS. Do not turn a hand-edited true flag into
    # an exact-seek claim. A later field-validated resolver needs its own contract test.
    return jerr(409,"TIMING_UNVERIFIED",
        "Chưa xác minh PTS nguồn, PTS file cuối và sai số seek của player; chỉ tra quanh sự kiện khi anchor đủ tin cậy.",
        {"retryable":False,"exact_seek_eligible":False,"source_anchor":s.get("source_anchor"),
         "media_revision":tl.get("media_revision"),"artifact_id":tl.get("artifact_id")})


@app.get("/integration/v1/time-sync")
def v96_time_sync():
    """Return AI/Adapter/recorder observed time; optional client time can be supplied."""
    upstream={}
    try:
        r=ai_req("GET","/api/v96/time_sync",params={"refresh":request.args.get("refresh","0")})
        if r.status_code==200:upstream=r.json() or {}
    except Exception as e:
        upstream={"ok":False,"error":{"code":"AI_TIME_SYNC_UNAVAILABLE"}}
    client_time=str(request.headers.get("X-KSNK-Client-Time") or request.args.get("client_time") or "").strip() or None
    body={
        "ok":bool(upstream.get("ok",False)),
        "schema_version":"time_sync_v96_r2",
        "adapter_time":now_iso(),
        "ai_server_time":upstream.get("ai_server_time"),
        "client_time":client_time,
        "recorders":upstream.get("recorders") or [],
        "note":"Clock observations only; not a verified exact-seek clock mapping.",
        **api_meta()
    }
    return jsonify(body), (200 if body["ok"] else 503)

# ============================================================
# IPC API CONTRACT
# ============================================================
@app.get("/integration/v1/sessions")
def sessions_list():
    """Canonical persistent-index Session list for the current IPC contract."""
    return _v124_sessions_list()

@app.get("/integration/v1/sessions/<sid>")
def session_detail(sid):
    s=find_session(sid)
    if not s: return jerr(404,"SESSION_NOT_FOUND","Không tìm thấy session_id.")
    out=public_session(s)
    out["evidence_timeline"]=s.get("_evidence") or []
    out["ai_steps"]=extract_steps(s.get("_summary") or {})
    out["metrics_snapshot"]=metrics_snapshot(s.get("_summary") or {})
    if str(request.args.get("validate_media") or "").lower() in ("1","true","yes") and s.get("_path"):
        pr=media_readiness(s.get("_path"),schedule=False,sync=True)
        out["media_status"]=pr.get("status")
        out["media_validation"]=pr.get("validation")
        if out.get("duration_sec") is None and pr.get("duration_sec") is not None:
            out["duration_sec"]=out["duration_seconds"]=pr.get("duration_sec")
    out.update(api_meta())
    return jsonify(out)

@app.get("/integration/v1/sessions/<sid>/media")
def session_media(sid):
    s=find_session(sid)
    if not s:return jerr(404,"SESSION_NOT_FOUND","Không tìm thấy Session.")
    declared=str(s.get("media_status") or "")
    if declared=="expired":return jerr(404,"MEDIA_EXPIRED","Media đã hết retention nhưng Session vẫn còn trong catalog.",{"media_status":"expired"})
    if not s.get("_path") or not Path(s["_path"]).is_file():
        return jerr(404,"MEDIA_MISSING","Không tìm thấy source media.",{"media_status":"missing"})
    p=s["_path"]
    current_gen=_media_generation_id(p) or ""
    indexed_gen=str(s.get("media_generation_id") or "")
    # R10 fast path: the index has already synchronously validated finalized MP4s.
    # Re-running ffprobe for every browser Range request adds seconds of startup
    # latency. Revalidate only if the indexed fingerprint no longer matches.
    if declared=="ready" and indexed_gen and current_gen and secrets.compare_digest(indexed_gen,current_gen):
        st="ready"; pr={"status":"ready","validation":"indexed-fingerprint"}
    else:
        pr=media_readiness(p,schedule=False,sync=True)
        st=str(pr.get("status") or "failed")
    if st=="processing":
        return jerr(409,"MEDIA_PROCESSING","Video vẫn đang được hoàn tất; vui lòng thử lại sau.")
    if st in ("corrupt","failed"):
        return jerr(422,"MEDIA_CORRUPT" if st=="corrupt" else "MEDIA_FAILED",
                    "Video chưa vượt qua bước kiểm tra trước khi phát.",
                    {"media_status":st,"validation":pr.get("validation")})
    if st!="ready":
        return jerr(404,"MEDIA_MISSING","Media không tồn tại.")
    rv=send_file(p,mimetype=mimetypes.guess_type(p)[0] or "video/mp4",
                 conditional=True,etag=True,max_age=60)
    rv.headers["Accept-Ranges"]="bytes"
    rv.headers["Cache-Control"]="private, max-age=60"
    rv.headers["X-Media-Status"]="ready"
    rv.headers["X-Media-Generation-ID"]=current_gen
    return rv

@app.get("/integration/v1/sessions/<sid>/thumbnail")
def session_thumbnail(sid):
    s=find_session(sid)
    if not s:return jerr(404,"SESSION_NOT_FOUND","Không tìm thấy session.")
    if str(s.get("media_status") or "")=="expired":return jerr(404,"MEDIA_EXPIRED","Media đã hết retention.")
    p=s.get("_path")
    if not p or not Path(p).is_file():return jerr(404,"MEDIA_MISSING","Không tìm thấy source media.")
    current_gen=_media_generation_id(p) or ""
    indexed_gen=str(s.get("media_generation_id") or "")
    if str(s.get("media_status") or "")=="ready" and indexed_gen and current_gen and secrets.compare_digest(indexed_gen,current_gen):
        pr={"status":"ready","validation":"indexed-fingerprint"};st="ready"
    else:
        pr=media_readiness(p,schedule=False,sync=True);st=str(pr.get("status") or "failed")
    if st=="processing":return jerr(409,"MEDIA_PROCESSING","Video đang được hoàn tất.")
    if st!="ready":return jerr(422,"MEDIA_CORRUPT" if st=="corrupt" else "MEDIA_FAILED","Video chưa vượt qua readiness validation.",{"media_status":st,"validation":pr.get("validation")})
    try:
        r=ai_req("GET","/video_thumb",params={"cam":s.get("ai_camera_id") or _v96_ai_camera_id(s.get("camera_id")),"file":s.get("video_name") or s.get("video")},stream=True)
    except Exception:
        return jerr(502,"THUMBNAIL_UPSTREAM_ERROR","AI thumbnail service tạm thời không khả dụng.",{"retryable":True})
    if r.status_code!=200:
        return jerr(502,"THUMBNAIL_UPSTREAM_ERROR","AI thumbnail service không trả thumbnail hợp lệ.",{"retryable":True})
    return Response(r.content,status=200,headers={"Content-Type":r.headers.get("Content-Type","image/jpeg"),"X-Media-Generation-ID":current_gen,"Cache-Control":"private, max-age=300"})

# ============================================================
# FEEDBACK CONTRACT
# ============================================================
def feedback_row(fid):
    c=db(); r=c.execute("SELECT * FROM feedback WHERE feedback_id=?",(fid,)).fetchone(); c.close()
    if not r: return None
    d=dict(r)
    if not d.get("feedback_status"):
        d["feedback_status"]=d.get("status") or "accepted"
    d.setdefault("dataset_status","pending")
    d.setdefault("dataset_version",None)
    d.setdefault("training_job_id",None)
    d.setdefault("trace_id","trace_"+hashlib.sha256(str(fid).encode()).hexdigest()[:24])
    raw_payload=d.get("payload_json")
    try: d["payload"]=json.loads(d.pop("payload_json"))
    except Exception: d["payload"]={}
    if not d.get("payload_sha256"):
        d["payload_sha256"]=payload_sha256_from_text(raw_payload)
    return d

@app.post("/integration/v1/human-feedback")
def feedback_post():
    d=request.get_json(silent=True) or {}
    fid=str(d.get("feedback_id") or "").strip()
    sid=str(d.get("session_id") or "").strip()
    idem=str(request.headers.get("Idempotency-Key") or "").strip()
    if not fid or not sid or not idem:
        return jerr(400,"INVALID_FEEDBACK","feedback_id, session_id và Idempotency-Key là bắt buộc.")

    # The current IPC feedback contract is validated before this storage handler runs.
    human_class=str(d.get("human_classification") or "").strip()
    if human_class not in ("no_wash","routine","surgical"):
        return jerr(400,"INVALID_CLASSIFICATION","human_classification phải là no_wash|routine|surgical.")

    try:
        rev=int(d.get("review_revision") or d.get("revision") or 1)
    except Exception:
        rev=1
    sup=str(d.get("supersedes_feedback_id") or "").strip() or None
    tu=d.get("training_use",False)
    training_use=bool(tu.get("eligible",False)) if isinstance(tu,dict) else bool(tu)
    canonical_json=canonical_payload_json(d)
    psha=feedback_payload_sha256(d)
    supplied_hash=str(d.get("payload_sha256") or "").strip().lower()
    if not supplied_hash:
        return jerr(422,"PAYLOAD_HASH_REQUIRED","payload_sha256 là bắt buộc theo KSNK contract.")
    if not secrets.compare_digest(supplied_hash,psha):
        return jerr(422,"PAYLOAD_HASH_MISMATCH",
                    "payload_sha256 không khớp nội dung feedback đã nhận.",
                    {"computed_payload_sha256":psha})

    c=db()
    # Serialize feedback writers before the idempotency lookup.  Without this,
    # two requests with the same key can both pass the SELECT and race on the
    # UNIQUE constraint, causing one request to return HTTP 500.
    try:
        c.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as e:
        c.close()
        return jerr(503,"FEEDBACK_DB_BUSY","Feedback database đang bận; có thể retry.",{"retryable":True})
    # Feedback must point to a Session already known by the Adapter registry.
    if not c.execute("SELECT 1 FROM session_registry WHERE session_id=?",(sid,)).fetchone():
        c.close()
        return jerr(404,"SESSION_NOT_FOUND","session_id chưa tồn tại trong danh mục Session của Adapter.")
    dup=c.execute("SELECT * FROM feedback WHERE idempotency_key=?",(idem,)).fetchone()
    if dup:
        old_hash=str(dup["payload_sha256"] or "") if "payload_sha256" in dup.keys() else ""
        if not old_hash:
            old_hash=feedback_payload_sha256(json.loads(dup["payload_json"] or "{}")) if dup["payload_json"] else payload_sha256_from_text(dup["payload_json"])
            try:
                c.execute("UPDATE feedback SET payload_sha256=? WHERE feedback_id=?",(old_hash,dup["feedback_id"])); c.commit()
            except Exception:
                pass
        if not secrets.compare_digest(old_hash,psha):
            c.close()
            return jerr(409,"IDEMPOTENCY_MISMATCH",
                        "Idempotency-Key đã được dùng cho một nội dung feedback khác.",
                        {"feedback_id":dup["feedback_id"],"stored_payload_sha256":old_hash,"received_payload_sha256":psha})
        c.close()
        return jsonify({
          "accepted":True,"feedback_id":dup["feedback_id"],"session_id":dup["session_id"],
          "revision":dup["revision"],"accepted_at":dup["received_at"],
          "duplicate":True,"trace_id":dup["trace_id"],"payload_sha256":old_hash,**api_meta()
        }),200

    if c.execute("SELECT 1 FROM feedback WHERE feedback_id=?",(fid,)).fetchone():
        c.close(); return jerr(409,"FEEDBACK_ID_EXISTS","feedback_id đã tồn tại với Idempotency-Key khác.")

    if sup:
        old=c.execute("SELECT * FROM feedback WHERE feedback_id=?",(sup,)).fetchone()
        if not old:
            c.close(); return jerr(409,"SUPERSEDED_FEEDBACK_NOT_FOUND","supersedes_feedback_id không tồn tại.")
        if old["session_id"]!=sid:
            c.close(); return jerr(409,"SUPERSEDE_SESSION_MISMATCH","Revision mới phải thuộc cùng session.")
        if rev<=int(old["revision"]):
            c.close(); return jerr(409,"REVISION_NOT_INCREMENTED","revision mới phải lớn hơn revision cũ.")

    ts=now_iso(); trace="trace_"+uuid.uuid4().hex

    # Local DB migration compatibility only; the external IPC API contract remains strict.
    cols=table_columns(c,"feedback")
    row_values={
      "feedback_id":fid,
      "idempotency_key":idem,
      "trace_id":trace,
      "session_id":sid,
      "revision":rev,
      "supersedes_feedback_id":sup,
      "effective":1,
      "feedback_status":"accepted",
      "status":"accepted",
      "training_use":1 if training_use else 0,
      "dataset_status":"pending",
      "dataset_version":None,
      "training_job_id":None,
      "payload_sha256":psha,
      "payload_json":canonical_json,
      "mirrored_to_ai":0,
      "mirror_error":"",
      "received_at":ts,
      "updated_at":ts,
    }
    insert_cols=[k for k in row_values if k in cols]
    placeholders=",".join("?" for _ in insert_cols)
    sql="INSERT INTO feedback ("+",".join(insert_cols)+") VALUES ("+placeholders+")"
    try:
        c.execute(sql,tuple(row_values[k] for k in insert_cols))
    except Exception as e:
        c.rollback(); c.close()
        return jerr(500,"FEEDBACK_DB_INSERT_FAILED","Không lưu được feedback vào Adapter DB.",{
          "exception_type":type(e).__name__,
          "db_columns":sorted(cols)
        })

    if sup:
        c.execute("UPDATE feedback SET effective=0,updated_at=? WHERE feedback_id=?",(ts,sup))
    c.commit(); c.close()
    audit_log("feedback_accepted",fid,{"session_id":sid,"revision":rev,"supersedes":sup})

    return jsonify({"accepted":True,"feedback_id":fid,"session_id":sid,"revision":rev,
                    "accepted_at":ts,"duplicate":False,"trace_id":trace,
                    "payload_sha256":psha,**api_meta()}),201

@app.get("/integration/v1/human-feedback/<fid>")
def feedback_get(fid):
    d=feedback_row(fid)
    if not d: return jerr(404,"FEEDBACK_NOT_FOUND","Không tìm thấy feedback.")
    return jsonify({
      "feedback_status":d["feedback_status"],
      "feedback_id":d["feedback_id"],
      "session_id":d["session_id"],
      "revision":d["revision"],
      "effective":bool(d["effective"]),
      "dataset_status":d["dataset_status"],
      "dataset_version":d["dataset_version"],
      "training_job_id":d["training_job_id"],
      "trace_id":d["trace_id"],
      "payload_sha256":d.get("payload_sha256"),
      "received_at":d["received_at"],
      "payload":d["payload"],
      **api_meta()
    })

@app.get("/integration/v1/human-feedback/<fid>/trace")
def feedback_trace(fid):
    d=feedback_row(fid)
    if not d: return jerr(404,"FEEDBACK_NOT_FOUND","Không tìm thấy feedback.")
    model_version=None
    if d["training_job_id"]:
        c=db()
        r=c.execute("SELECT model_version FROM training_jobs WHERE training_job_id=?",(d["training_job_id"],)).fetchone()
        c.close()
        model_version=r["model_version"] if r else None
    return jsonify({
      "feedback_status":d["feedback_status"],
      "dataset_status":d["dataset_status"],
      "dataset_version":d["dataset_version"],
      "training_job_id":d["training_job_id"],
      "model_version":model_version,
      "feedback_id":d["feedback_id"],
      "trace_id":d["trace_id"],
      "payload_sha256":d.get("payload_sha256"),
      **api_meta()
    })

# ============================================================
# DATASET / RETRAIN TRACE
# ============================================================
@app.get("/integration/v1/datasets")
def datasets_list():
    c=db(); rows=[dict(x) for x in c.execute("SELECT * FROM datasets ORDER BY created_at").fetchall()]; c.close()
    return jsonify({"items":rows,"generated_at":now_iso()})

@app.get("/integration/v1/datasets/<version>")
def dataset_get(version):
    c=db(); r=c.execute("SELECT * FROM datasets WHERE dataset_version=?",(version,)).fetchone()
    if not r:
        c.close(); return jerr(404,"DATASET_NOT_FOUND","Không tìm thấy dataset version.")
    f=[x["feedback_id"] for x in c.execute("SELECT feedback_id FROM dataset_feedback WHERE dataset_version=?",(version,)).fetchall()]
    c.close()
    d=dict(r); d["feedback_ids"]=f
    return jsonify(d)

@app.post("/integration/v1/datasets/build-next")
def dataset_build_next():
    """Build a versioned dataset artifact from approved archived feedback (AI-only)."""
    return _v124_dataset_build_next()

@app.get("/integration/v1/training-jobs")
def jobs_list():
    c=db(); rows=[dict(x) for x in c.execute("SELECT * FROM training_jobs ORDER BY created_at DESC").fetchall()]; c.close()
    return jsonify({"items":rows})

@app.post("/integration/v1/training-jobs")
def jobs_create():
    """Queue training only from a verified dataset artifact (AI-only)."""
    return _v124_jobs_create()

@app.get("/integration/v1/models")
def models_list():
    c=db(); rows=[dict(x) for x in c.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()]; c.close()
    return jsonify({"items":rows})

@app.post("/integration/v1/models")
def models_create():
    """Disable metadata-only model creation; real training artifacts are required (AI-only)."""
    return _v124_models_create_disabled()



# ============================================================
# IPC/KSNK compatibility extensions
# Persistent session index, incremental sync, stable snapshots,
# audit archive and stricter feedback validation.
# AI core/app_run.py remains unchanged.
# ============================================================
V124_INDEX_READY=threading.Event()
V124_INDEX_REFRESHING=threading.Event()
V124_INDEX_STOP=threading.Event()
V124_INDEX_THREAD=None
V124_ARCHIVE_QUEUE=queue.Queue()
V124_ARCHIVE_THREAD=None
V124_ARCHIVE_ROOT=BASE/"runs"/"video_output"/"retrain_dataset_archive"/"ksnk_feedback"

# KSNK CONNECT FIX r7:
# Never make an IPC HTTP response wait for the main Adapter SQLite writer.
# Request metrics are best-effort diagnostics and are written asynchronously.
V124_METRICS_QUEUE=queue.Queue(maxsize=max(256,int(os.environ.get("AI_ADAPTER_METRICS_QUEUE_MAX") or 2048)))
V124_METRICS_THREAD=None
V124_DATASET_ROOT=BASE/"runs"/"video_output"/"retrain_dataset_archive"/"datasets"

def _v124_init_db():
    c=db()
    c.executescript("""
    CREATE TABLE IF NOT EXISTS adapter_state_v124(
      state_key TEXT PRIMARY KEY,
      state_value TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS session_index_v124(
      session_id TEXT PRIMARY KEY,
      source_key TEXT NOT NULL UNIQUE,
      camera_id TEXT NOT NULL,
      observed_at TEXT,
      updated_at TEXT,
      change_seq INTEGER NOT NULL DEFAULT 0,
      media_status TEXT NOT NULL DEFAULT 'processing',
      source_mtime_ns INTEGER,
      source_size INTEGER,
      last_seen_scan TEXT,
      session_json TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_session_index_v124_date_cam
      ON session_index_v124(observed_at,camera_id);
    CREATE INDEX IF NOT EXISTS idx_session_index_v124_change
      ON session_index_v124(change_seq);
    CREATE TABLE IF NOT EXISTS session_snapshots_v124(
      snapshot_version TEXT PRIMARY KEY,
      query_key TEXT NOT NULL,
      source_watermark INTEGER NOT NULL,
      generated_at TEXT NOT NULL,
      expires_at INTEGER NOT NULL,
      items_json TEXT NOT NULL,
      kpi_json TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_session_snapshots_v124_query
      ON session_snapshots_v124(query_key,expires_at);
    CREATE TABLE IF NOT EXISTS evidence_archives_v124(
      feedback_id TEXT PRIMARY KEY,
      archive_id TEXT NOT NULL UNIQUE,
      status TEXT NOT NULL,
      manifest_sha256 TEXT,
      created_at TEXT NOT NULL,
      completed_at TEXT,
      error TEXT
    );
    CREATE TABLE IF NOT EXISTS api_metrics_v124(
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      at TEXT NOT NULL,
      request_id TEXT,
      method TEXT NOT NULL,
      path TEXT NOT NULL,
      status_code INTEGER NOT NULL,
      latency_ms REAL NOT NULL,
      snapshot_version TEXT,
      item_count INTEGER,
      cache_hit INTEGER,
      error_code TEXT
    );
    """)
    for table,cols in {
      "datasets":[("artifact_id","TEXT"),("artifact_sha256","TEXT"),("artifact_status","TEXT")],
      "training_jobs":[("artifact_status","TEXT"),("artifact_id","TEXT"),("artifact_sha256","TEXT"),
                       ("exit_code","INTEGER"),("metrics_json","TEXT"),("evaluation_status","TEXT"),
                       ("evaluation_sha256","TEXT")],
      "models":[("artifact_id","TEXT"),("artifact_sha256","TEXT"),("evaluation_sha256","TEXT"),("promotion_status","TEXT NOT NULL DEFAULT 'not_promoted'"),("promotion_updated_at","TEXT")],
      "feedback":[("archive_status","TEXT NOT NULL DEFAULT 'pending'"),("evidence_archive_id","TEXT"),
                  ("archive_manifest_sha256","TEXT")],
      "api_metrics_v124":[("snapshot_version","TEXT"),("item_count","INTEGER"),("cache_hit","INTEGER"),("error_code","TEXT")],
    }.items():
        existing=table_columns(c,table)
        for name,decl in cols:
            if name not in existing:
                try:c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
                except Exception:pass
    c.execute("INSERT OR IGNORE INTO adapter_state_v124(state_key,state_value,updated_at) VALUES('watermark','0',?)",(now_iso(),))
    c.execute("INSERT OR IGNORE INTO adapter_state_v124(state_key,state_value,updated_at) VALUES('last_index_refresh','',?)",(now_iso(),))
    c.commit(); c.close()

_v124_init_db()

def _v124_state(key,default=""):
    c=db(); r=c.execute("SELECT state_value FROM adapter_state_v124 WHERE state_key=?",(key,)).fetchone(); c.close()
    return str(r["state_value"]) if r else str(default)

def _v124_state_fast(key,default=""):
    """Health-path state read with a hard short wait; never stalls IPC health."""
    c=None
    try:
        c=sqlite3.connect(str(DB_PATH),timeout=0.20,isolation_level=None)
        c.row_factory=sqlite3.Row
        c.execute("PRAGMA busy_timeout=200")
        r=c.execute("SELECT state_value FROM adapter_state_v124 WHERE state_key=?",(key,)).fetchone()
        return str(r["state_value"]) if r else str(default)
    except Exception:
        return str(default)
    finally:
        if c is not None:
            try:c.close()
            except Exception:pass

def _v124_set_state(key,value,conn=None):
    own=conn is None; c=conn or db(); ts=now_iso()
    c.execute("INSERT INTO adapter_state_v124(state_key,state_value,updated_at) VALUES(?,?,?) ON CONFLICT(state_key) DO UPDATE SET state_value=excluded.state_value,updated_at=excluded.updated_at",(key,str(value),ts))
    if own:c.commit();c.close()

def _v124_current_watermark():
    try:return int(_v124_state("watermark","0") or 0)
    except Exception:return 0

def _v124_public_from_row(r):
    try:return json.loads(r["session_json"] or "{}")
    except Exception:return {}

def _v124_discover_date_cam():
    out=[]
    try:
        if not LOCAL_SESSION_ROOT.is_dir():return out
        for camdir in LOCAL_SESSION_ROOT.iterdir():
            if not camdir.is_dir() or not re.fullmatch(r"[A-Za-z0-9_-]+",camdir.name):continue
            for ddir in camdir.iterdir():
                if not ddir.is_dir():continue
                compact=re.sub(r"\D","",ddir.name)
                if len(compact)==8 and compact.startswith("20"):
                    out.append((camdir.name,f"{compact[:4]}-{compact[4:6]}-{compact[6:8]}"))
    except Exception as e:
        print(f"[ADAPTER][INDEX] discover: {type(e).__name__}")
    return sorted(set(out))

def _v124_retention_expired(pub, now=None):
    days=int(CFG.get("session_media_retention_days",0) or 0)
    if days<=0:
        return False
    raw=str(pub.get("observed_at") or "").strip()
    try:
        dt=datetime.fromisoformat(raw)
        if dt.tzinfo is None: dt=dt.replace(tzinfo=KSNK_TZ)
        return (now_dt()-dt.astimezone(KSNK_TZ)).total_seconds() >= days*86400
    except Exception:
        return False

_V124_INDEX_DB_LOCK=threading.RLock()

def _v124_reconcile_manifest_media_conflicts(conn, candidates, scan_id, next_seq):
    """Promote finalized MP4 rows over stale manifest-only rows for same SID.

    Returns number promoted. This runs before the normal upsert loop so old DB
    state from previous builds is repaired without deleting the DB.
    """
    promoted=0
    for v in candidates:
        cam=str(v.get("cam") or "")
        video=str(v.get("filename") or "")
        path=resolve_local_session_path(cam,video)
        if not path or not Path(path).is_file():
            continue
        try:
            sess=normalize_session(v,None,db_conn=conn,sync_probe=True)
        except Exception:
            continue
        pub=public_session(sess)
        sid=str(pub.get("session_id") or "")
        if not sid:
            continue
        row=conn.execute(
            "SELECT source_key,media_status,session_json FROM session_index_v124 WHERE session_id=?",
            (sid,)
        ).fetchone()
        if not row:
            continue
        old_source=str(row["source_key"] or "")
        if not old_source.startswith("manifest|"):
            continue

        source_key=f"{cam}|{video}"
        try:
            st=Path(path).stat()
            mtime_ns=int(st.st_mtime_ns); size=int(st.st_size)
        except Exception:
            mtime_ns=size=None

        aid=_v96_ai_camera_id(cam)
        pub["ai_camera_id"]=aid
        pub["legacy_camera_id"]=V96_LEGACY_CAMERA_ID.get(aid,aid)
        pub["camera_id"]=pub["camera_name"]=_v96_display_camera_name(aid)
        pub["updated_at"]=now_iso()
        ser=canonical_payload_json(pub)

        # Remove only an existing duplicate source_key row if it belongs to a
        # different SID. Never touch session_registry or any media file.
        dup=conn.execute(
            "SELECT session_id FROM session_index_v124 WHERE source_key=?",
            (source_key,)
        ).fetchone()
        if dup and str(dup["session_id"]) != sid:
            conn.execute("DELETE FROM session_index_v124 WHERE source_key=?",(source_key,))

        conn.execute("""UPDATE session_index_v124 SET
            source_key=?,camera_id=?,observed_at=?,updated_at=?,change_seq=?,
            media_status=?,source_mtime_ns=?,source_size=?,last_seen_scan=?,session_json=?
            WHERE session_id=?""",
            (source_key,aid,pub.get("observed_at"),pub.get("updated_at"),next_seq,
             pub.get("media_status") or "processing",mtime_ns,size,scan_id,ser,sid))
        promoted += 1
        print(f"[ADAPTER][INDEX] RECONCILED_MEDIA sid={sid} {old_source} -> {source_key}", flush=True)
    return promoted

def _v124_refresh_index():
    # Only one refresh may own the index write transaction at a time.
    if not _V124_INDEX_DB_LOCK.acquire(blocking=False):
        return {"changed":0,"watermark":_v124_current_watermark(),"scanned":0,"skipped":"refresh-already-running"}

    V124_INDEX_REFRESHING.set()
    c=None
    try:
        scan_id="scan_"+uuid.uuid4().hex[:16]
        changed=[]; seen=set(); candidates=[]
        for cam,date in _v124_discover_date_cam():
            for v in _local_session_files(date,cam):
                candidates.append(v)

        c=db()
        c.execute("PRAGMA busy_timeout=15000")
        # One explicit writer transaction. WAL keeps readers available.
        c.execute("BEGIN IMMEDIATE")

        old={str(r["source_key"]):r for r in c.execute("SELECT * FROM session_index_v124").fetchall()}
        try:
            row=c.execute("SELECT state_value FROM adapter_state_v124 WHERE state_key='watermark'").fetchone()
            current_wm=int(row["state_value"] or 0) if row else 0
        except Exception:
            current_wm=0
        next_seq=current_wm+1
        any_change=False

        # Repair stale manifest-only rows from earlier Adapter builds before
        # processing the current scan. This avoids endless UNIQUE sid conflicts.
        _promoted=_v124_reconcile_manifest_media_conflicts(c,candidates,scan_id,next_seq)
        if _promoted:
            any_change=True
            print(f"[ADAPTER][INDEX] reconciled_media_total={_promoted}", flush=True)

        for v in candidates:
            cam=str(v.get("cam") or "")
            video=str(v.get("filename") or "")
            source_key=f"{cam}|{video}"
            seen.add(source_key)
            path=resolve_local_session_path(cam,video)
            try:
                st=Path(path).stat() if path else None
                mtime_ns=int(st.st_mtime_ns) if st else None
                size=int(st.st_size) if st else None
            except Exception:
                mtime_ns=size=None

            try:
                sess=normalize_session(v,None,db_conn=c,sync_probe=True)
            except Exception as e:
                print(f"[ADAPTER][INDEX] normalize failed: {type(e).__name__}: {e} | cam={cam} video={video}")
                continue

            pub=public_session(sess)
            sid=str(pub.get("session_id") or "")
            if not sid:
                continue

            # Preserve the SID already attached to this exact source_key.
            # This avoids UNIQUE(source_key) failure after alias/canonical migrations.
            by_source=c.execute(
                "SELECT session_id FROM session_index_v124 WHERE source_key=?",
                (source_key,)
            ).fetchone()
            if by_source and str(by_source["session_id"]) != sid:
                sid=str(by_source["session_id"])
                pub["session_id"]=sid

            prev=old.get(source_key)
            if prev is None:
                prev=c.execute(
                    "SELECT * FROM session_index_v124 WHERE source_key=?",
                    (source_key,)
                ).fetchone()
            prev_pub=_v124_public_from_row(prev) if prev else {}

            compare_pub=dict(pub); compare_pub.pop("updated_at",None)
            compare_prev=dict(prev_pub); compare_prev.pop("updated_at",None)
            row_changed=(
                (not prev)
                or canonical_payload_json(compare_prev)!=canonical_payload_json(compare_pub)
                or prev["source_mtime_ns"]!=mtime_ns
                or prev["source_size"]!=size
            )
            if row_changed:
                pub["updated_at"]=now_iso()
                any_change=True
                changed.append(sid)
                seq=next_seq
            else:
                pub["updated_at"]=prev_pub.get("updated_at") or pub.get("updated_at") or now_iso()
                seq=int(prev["change_seq"] or 0)

            ser=canonical_payload_json(pub)

            try:
                # source_key is the stable file identity, therefore upsert by source_key.
                c.execute("""INSERT INTO session_index_v124
                  (session_id,source_key,camera_id,observed_at,updated_at,change_seq,media_status,source_mtime_ns,source_size,last_seen_scan,session_json)
                  VALUES(?,?,?,?,?,?,?,?,?,?,?)
                  ON CONFLICT(source_key) DO UPDATE SET
                    camera_id=excluded.camera_id,observed_at=excluded.observed_at,
                    updated_at=excluded.updated_at,change_seq=excluded.change_seq,
                    media_status=excluded.media_status,source_mtime_ns=excluded.source_mtime_ns,
                    source_size=excluded.source_size,last_seen_scan=excluded.last_seen_scan,
                    session_json=excluded.session_json""",
                  (sid,source_key,_v96_ai_camera_id(cam),pub.get("observed_at"),pub.get("updated_at"),seq,
                   pub.get("media_status") or "missing",mtime_ns,size,scan_id,ser))
            except sqlite3.IntegrityError as e:
                # The same logical V96 event can first enter the index from its
                # manifest (manifest|evt-...) and later from the finalized MP4.
                # Finalized physical media MUST replace the manifest-only row;
                # otherwise IPC sees the Session but video_url/media_status remain missing.
                owned=c.execute(
                    "SELECT session_id,source_key,camera_id,media_status,source_mtime_ns,source_size,session_json "
                    "FROM session_index_v124 WHERE session_id=?",
                    (sid,)
                ).fetchone()
                if owned:
                    old_source=str(owned["source_key"] or "")
                    try:
                        owned_pub=json.loads(owned["session_json"] or "{}")
                    except Exception:
                        owned_pub={}

                    current_aid=_v96_ai_camera_id(cam)
                    old_aid=_v96_ai_camera_id(
                        owned_pub.get("ai_camera_id")
                        or owned_pub.get("legacy_camera_id")
                        or owned.get("camera_id")
                    )
                    current_is_semantic=(str(cam)==str(current_aid))
                    old_is_semantic=(
                        bool(old_aid)
                        and (
                            str(owned_pub.get("ai_camera_id") or "")==str(old_aid)
                            or str(owned.get("camera_id") or "")==str(old_aid)
                        )
                    )
                    current_has_media=bool(path and Path(path).is_file())
                    old_is_manifest=old_source.startswith("manifest|")
                    old_media_status=str(owned["media_status"] or owned_pub.get("media_status") or "")
                    old_has_media=not old_is_manifest and old_media_status in ("ready","processing")

                    # Promotion rules:
                    # 1) real MP4 always replaces manifest-only record;
                    # 2) canonical semantic folder wins over legacy camX duplicate;
                    # 3) otherwise keep the already indexed media row to avoid flip-flop.
                    promote=bool(
                        current_has_media and (
                            old_is_manifest
                            or not old_has_media
                            or (current_is_semantic and not old_is_semantic)
                        )
                    )

                    if promote:
                        c.execute("""UPDATE session_index_v124 SET
                          source_key=?,camera_id=?,observed_at=?,updated_at=?,change_seq=?,
                          media_status=?,source_mtime_ns=?,source_size=?,last_seen_scan=?,session_json=?
                          WHERE session_id=?""",
                          (source_key,current_aid,pub.get("observed_at"),pub.get("updated_at"),seq,
                           pub.get("media_status") or "processing",mtime_ns,size,scan_id,ser,sid))
                        print(f"[ADAPTER][INDEX] MEDIA_PROMOTED sid={sid} {old_source} -> {source_key}")
                    else:
                        # Mark the surviving row as seen so cleanup cannot turn it missing.
                        if old_source:
                            seen.add(old_source)
                else:
                    print(f"[ADAPTER][INDEX] IntegrityError skipped sid={sid} source={source_key}: {e}")

        # V96 manifest rows.
        for mp,md in _v96_manifest_rows():
            pub=_v96_public_manifest(md)
            sid=str(pub.get("session_id") or "")
            cam=str(pub.get("camera_id") or "")
            if not sid or not cam:
                continue
            source_key="manifest|"+sid
            seen.add(source_key)
            vname=str(md.get("video_name") or md.get("artifact_name") or (sid+".mp4"))

            # If finalized media already owns this SID, the manifest enriches logical
            # existence only; it must not replace the playable row with media_status=missing.
            existing_sid=c.execute(
                "SELECT source_key,media_status,session_json FROM session_index_v124 WHERE session_id=?",
                (sid,)
            ).fetchone()
            if existing_sid and not str(existing_sid["source_key"] or "").startswith("manifest|"):
                existing_source=str(existing_sid["source_key"] or "")
                seen.add(existing_source)
                try:
                    ep=json.loads(existing_sid["session_json"] or "{}")
                except Exception:
                    ep={}
                # Preserve media fields and add manifest-only metadata that is absent.
                merged=dict(pub)
                merged.update(ep)
                # Ensure technical/public camera identity remains KSNK3-compatible.
                aid=_v96_ai_camera_id(merged.get("ai_camera_id") or cam)
                merged["ai_camera_id"]=aid
                merged["legacy_camera_id"]=V96_LEGACY_CAMERA_ID.get(aid,aid)
                merged["camera_id"]=merged["camera_name"]=_v96_display_camera_name(aid)
                c.execute(
                    "UPDATE session_index_v124 SET session_json=?,last_seen_scan=? WHERE session_id=?",
                    (canonical_payload_json(merged),scan_id,sid)
                )
                continue

            row=c.execute("SELECT source_key FROM session_registry WHERE session_id=?",(sid,)).fetchone()
            if not row:
                try:
                    c.execute("""INSERT OR IGNORE INTO session_registry
                      (source_key,session_id,camera_id,video_name,first_seen_at,last_seen_at)
                      VALUES(?,?,?,?,?,?)""",
                      (source_key,sid,cam,vname,now_iso(),now_iso()))
                except sqlite3.IntegrityError:
                    pass

            prev=old.get(source_key)
            prev_pub=_v124_public_from_row(prev) if prev else {}
            compare_pub=dict(pub);compare_pub.pop("updated_at",None)
            compare_prev=dict(prev_pub);compare_prev.pop("updated_at",None)
            row_changed=(not prev) or canonical_payload_json(compare_prev)!=canonical_payload_json(compare_pub)
            if row_changed:
                pub["updated_at"]=pub.get("updated_at") or now_iso()
                any_change=True;changed.append(sid);seq=next_seq
            else:
                pub["updated_at"]=prev_pub.get("updated_at") or pub.get("updated_at") or now_iso()
                seq=int(prev["change_seq"] or 0)

            try:
                c.execute("""INSERT INTO session_index_v124
                  (session_id,source_key,camera_id,observed_at,updated_at,change_seq,media_status,source_mtime_ns,source_size,last_seen_scan,session_json)
                  VALUES(?,?,?,?,?,?,?,?,?,?,?)
                  ON CONFLICT(session_id) DO UPDATE SET
                    camera_id=excluded.camera_id,observed_at=excluded.observed_at,
                    updated_at=excluded.updated_at,change_seq=excluded.change_seq,
                    media_status=excluded.media_status,last_seen_scan=excluded.last_seen_scan,
                    session_json=excluded.session_json""",
                  (sid,source_key,cam,pub.get("observed_at"),pub.get("updated_at"),seq,
                   pub.get("media_status") or "missing",None,None,scan_id,canonical_payload_json(pub)))
            except sqlite3.IntegrityError as e:
                # A media-backed row with the same SID may already exist. Keep it;
                # manifest information will be picked up on its next normalize pass.
                print(f"[ADAPTER][INDEX] manifest duplicate kept sid={sid}: {e}")

        # Catalog survives source deletion.
        for source_key,prev in old.items():
            if source_key in seen:
                continue
            pub=_v124_public_from_row(prev)
            target="expired" if _v124_retention_expired(pub) else "missing"
            validation="retention-expired" if target=="expired" else "file-not-found"
            if pub.get("media_status")!=target:
                pub["media_status"]=target
                pub["media_validation"]=validation
                pub["video_url"]=None
                pub["thumbnail_url"]=None
                pub["updated_at"]=now_iso()
                c.execute("""UPDATE session_index_v124
                             SET media_status=?,updated_at=?,change_seq=?,session_json=?
                             WHERE session_id=?""",
                          (target,pub["updated_at"],next_seq,canonical_payload_json(pub),prev["session_id"]))
                any_change=True
                changed.append(prev["session_id"])

        if any_change:
            _v124_set_state("watermark",next_seq,c)
        _v124_set_state("last_index_refresh",now_iso(),c)
        c.commit()
        V124_INDEX_READY.set()
        return {"changed":len(changed),"watermark":next_seq if any_change else current_wm,"scanned":len(candidates)}

    except sqlite3.OperationalError as e:
        if c is not None:
            try:c.rollback()
            except Exception:pass
        print(f"[ADAPTER][INDEX] SQLite busy/locked; retry next cycle: {e}")
        return {"changed":0,"watermark":_v124_current_watermark(),"scanned":0,"error":"sqlite-busy"}
    except Exception as e:
        if c is not None:
            try:c.rollback()
            except Exception:pass
        print(f"[ADAPTER][INDEX] refresh failed: {type(e).__name__}: {e}")
        return {"changed":0,"watermark":_v124_current_watermark(),"scanned":0,"error":type(e).__name__}
    finally:
        if c is not None:
            try:c.close()
            except Exception:pass
        V124_INDEX_REFRESHING.clear()
        _V124_INDEX_DB_LOCK.release()

def _v124_index_worker():
    while not V124_INDEX_STOP.is_set():
        try:_v124_refresh_index()
        except Exception as e:print(f"[ADAPTER][INDEX] refresh: {type(e).__name__}")
        V124_INDEX_STOP.wait(max(5,int(CFG.get("session_index_refresh_sec",30))))

def _v124_make_query_key(date,cam,updated_since,since_watermark):
    # R9: standard IPC review queue is MEDIA-BACKED sessions only.
    # Include the scope in the snapshot key so old R8 snapshots that contained
    # manifest-only events can never be reused after upgrade.
    return canonical_payload_json({
        "date":date,"camera_id":cam,"updated_since":updated_since or "",
        "since_watermark":since_watermark or "",
        "catalog_scope":"finalized-review-session-v3-classification",
    })

def _v124_parse_wm(v):
    x=str(v or "").strip().lower().replace("wm-","")
    try:return max(0,int(x))
    except Exception:return 0

def _v124_query_index(date,cam="all",updated_since="",since_watermark=""):
    compact=_compact_date(date); iso_date=f"{compact[:4]}-{compact[4:6]}-{compact[6:8]}"
    # R9: keep V96 manifest/event rows in the persistent index for audit/recovery,
    # but DO NOT expose manifest-only events as videos/sessions to the IPC grading queue.
    # A real finalized/in-progress Session discovered from runs/video_output/sessions
    # always has a physical source_key (cam|video.mp4), while logical event-only rows
    # use source_key='manifest|<event_id>'.  Filtering here preserves manifests without
    # inflating "Ghi nhận N phiên" / "Chờ chấm" counts.
    sql=("SELECT * FROM session_index_v124 "
         "WHERE substr(observed_at,1,10)=? "
         "AND source_key NOT LIKE 'manifest|%' "
         "AND media_status='ready'")
    args=[iso_date]
    if cam and cam!="all":
        sql+=" AND camera_id=?"
        args.append(_v96_ai_camera_id(cam))
    if updated_since:sql+=" AND updated_at>?";args.append(str(updated_since))
    wm=_v124_parse_wm(since_watermark)
    if wm:sql+=" AND change_seq>?";args.append(wm)
    sql+=" ORDER BY observed_at DESC, session_id DESC"
    last_exc=None
    for _attempt in range(4):
        c=None
        try:
            c=db()
            c.execute("PRAGMA busy_timeout=5000")
            rows=c.execute(sql,args).fetchall()
            c.close()
            return [_v124_public_from_row(r) for r in rows]
        except sqlite3.OperationalError as e:
            last_exc=e
            if c is not None:
                try:c.close()
                except Exception:pass
            time.sleep(0.12*(_attempt+1))
    print(f"[ADAPTER][INDEX-READ] database busy after retry: {last_exc}")
    return []

def _v124_class_counts(items):
    out={"surgical":0,"routine":0,"no_wash":0,"unclassified":0}
    for x in items or []:
        c=normalize_class((x or {}).get("ai_classification"))
        out[c if c in out else "unclassified"] += 1
    return out


def _v124_kpi(items):
    return {
      "cut_session_total":len(items),"ai_event_total":None,"comparison_row_total":None,
      "media_available_total":sum(1 for x in items if x.get("media_status")=="ready"),
      "media_missing_total":sum(1 for x in items if x.get("media_status")=="missing"),
      "media_processing_total":sum(1 for x in items if x.get("media_status")=="processing"),
      "media_corrupt_total":sum(1 for x in items if x.get("media_status")=="corrupt"),
      "media_failed_total":sum(1 for x in items if x.get("media_status")=="failed"),
      "media_expired_total":sum(1 for x in items if x.get("media_status")=="expired"),
      "duration_available_total":sum(1 for x in items if x.get("duration_seconds") is not None),
      "classification_counts":_v124_class_counts(items),
    }

def _v124_get_snapshot(date,cam,updated_since="",since_watermark="",requested="",force=False):
    now=int(time.time())
    qk=_v124_make_query_key(date,cam,updated_since,since_watermark)

    # Snapshot cache is an optimization only. A locked snapshot table must never
    # make /integration/v1/sessions fail.
    c=None
    try:
        c=db()
        c.execute("PRAGMA busy_timeout=5000")
        if requested:
            r=c.execute("""SELECT * FROM session_snapshots_v124
                           WHERE snapshot_version=? AND query_key=? AND expires_at>?""",
                        (requested,qk,now)).fetchone()
            c.close(); c=None
            if not r:return None
            return {
                "snapshot_version":r["snapshot_version"],
                "source_watermark":int(r["source_watermark"]),
                "generated_at":r["generated_at"],
                "items":json.loads(r["items_json"]),
                "kpi":json.loads(r["kpi_json"]),
                "cache_hit":True
            }

        if not force:
            r=c.execute("""SELECT * FROM session_snapshots_v124
                           WHERE query_key=? AND expires_at>?
                           ORDER BY rowid DESC LIMIT 1""",(qk,now)).fetchone()
            # R10: a normal first-page request may reuse a snapshot only when it
            # was built from the current index watermark. Explicit snapshot/cursor
            # requests above remain stable for pagination even if newer rows arrive.
            current_wm=_v124_current_watermark()
            if r and int(r["source_watermark"] or 0)==int(current_wm):
                c.close(); c=None
                return {
                    "snapshot_version":r["snapshot_version"],
                    "source_watermark":int(r["source_watermark"]),
                    "generated_at":r["generated_at"],
                    "items":json.loads(r["items_json"]),
                    "kpi":json.loads(r["kpi_json"]),
                    "cache_hit":True
                }
        c.close(); c=None
    except sqlite3.OperationalError as e:
        if c is not None:
            try:c.close()
            except Exception:pass
        print(f"[ADAPTER][SNAPSHOT] cache read bypassed: {e}")

    # Authoritative read path.
    items=_v124_query_index(date,cam,updated_since,since_watermark)
    wm=_v124_current_watermark()
    gen=now_iso()
    kpi=_v124_kpi(items)
    material=canonical_payload_json({
        "q":qk,"wm":wm,
        "ids":[x.get("session_id") for x in items],
        "updated":[x.get("updated_at") for x in items]
    })
    sv="snap-"+hashlib.sha256(material.encode()).hexdigest()[:24]

    # Best-effort snapshot cache write (R8): NEVER wait behind the index writer.
    # The cache is optional; the authoritative response above has already been built.
    # Use the same process writer gate as the index refresh. If the index currently
    # owns it, skip this cache write immediately instead of generating SQLite
    # "database is locked" noise or delaying IPC/KSNK responses.
    c=None
    _snapshot_writer_gate=False
    try:
        _snapshot_writer_gate=_V124_INDEX_DB_LOCK.acquire(blocking=False)
        if _snapshot_writer_gate:
            c=db()
            # db() defaults to a long busy_timeout for authoritative writes. Snapshot
            # cache is disposable, so force fail-fast behavior for any external writer.
            c.execute("PRAGMA busy_timeout=0")
            c.execute("BEGIN IMMEDIATE")
            c.execute("DELETE FROM session_snapshots_v124 WHERE expires_at<=?",(now,))
            c.execute("""INSERT OR REPLACE INTO session_snapshots_v124
              (snapshot_version,query_key,source_watermark,generated_at,expires_at,items_json,kpi_json)
              VALUES(?,?,?,?,?,?,?)""",
              (sv,qk,wm,gen,now+max(60,int(CFG.get("snapshot_retention_sec",600))),
               canonical_payload_json(items),canonical_payload_json(kpi)))
            c.commit()
    except sqlite3.OperationalError:
        # Cache miss/write contention is non-fatal by design. Do not log the expected
        # lock race repeatedly; KSNK still receives the authoritative snapshot.
        if c is not None:
            try:c.rollback()
            except Exception:pass
    finally:
        if c is not None:
            try:c.close()
            except Exception:pass
        if _snapshot_writer_gate:
            try:_V124_INDEX_DB_LOCK.release()
            except Exception:pass

    return {
        "snapshot_version":sv,
        "source_watermark":wm,
        "generated_at":gen,
        "items":items,
        "kpi":kpi,
        "cache_hit":False
    }

def _v124_cursor_encode(sv,offset,ps):
    raw=canonical_payload_json({"s":sv,"o":int(offset),"ps":int(ps)}).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")

def _v124_cursor_decode(v):
    try:
        x=str(v or "");x += "="*((4-len(x)%4)%4);d=json.loads(base64.urlsafe_b64decode(x.encode()).decode())
        return str(d.get("s") or ""),max(0,int(d.get("o") or 0)),min(200,max(1,int(d.get("ps") or 50)))
    except Exception:return "",0,50

def _v124_sessions_list():
    date=str(request.args.get("date") or now_dt().strftime("%Y-%m-%d"));cam=str(request.args.get("camera_id") or "all")
    updated_since=str(request.args.get("updated_since") or "").strip();since_wm=str(request.args.get("since_watermark") or "").strip()
    force=False
    cursor=str(request.args.get("cursor") or "").strip();requested=str(request.args.get("snapshot_version") or "").strip();offset=0
    try:ps=min(200,max(1,int(request.args.get("page_size") or 50)))
    except Exception:ps=50
    try:page=max(1,int(request.args.get("page") or 1))
    except Exception:page=1
    if cursor:
        requested,offset,ps=_v124_cursor_decode(cursor);page=(offset//ps)+1
    elif requested:
        offset=(page-1)*ps
    else:
        offset=(page-1)*ps
    snap=_v124_get_snapshot(date,cam,updated_since,since_wm,requested,force)
    if requested and not snap:return jerr(409,"SNAPSHOT_EXPIRED","snapshot_version/cursor đã hết hạn; lấy lại trang đầu.")
    if not snap:return jerr(503,"INDEX_NOT_READY","Danh mục Session chưa sẵn sàng.")
    items=snap["items"];total=len(items);chunk=items[offset:offset+ps];next_offset=offset+len(chunk)
    etag=hashlib.sha256(f"{snap['snapshot_version']}|{offset}|{ps}".encode()).hexdigest()
    inm=str(request.headers.get("If-None-Match") or "").replace('W/','').strip().strip('"')
    if inm and secrets.compare_digest(inm,etag):
        rv=Response(status=304);rv.set_etag(etag);return rv
    last=_v124_state("last_index_refresh","");lag=None
    try:lag=max(0.0,(now_dt()-datetime.fromisoformat(last).astimezone(KSNK_TZ)).total_seconds()) if last else None
    except Exception:lag=None
    g.snapshot_version_v124=snap["snapshot_version"];g.item_count_v124=len(chunk);g.cache_hit_v124=bool(snap.get("cache_hit"))
    body={"items":chunk,"page":page,"page_size":ps,"total":total,"has_more":next_offset<total,
          "next_cursor":_v124_cursor_encode(snap["snapshot_version"],next_offset,ps) if next_offset<total else None,
          "generated_at":snap["generated_at"],"snapshot_version":snap["snapshot_version"],
          "source_watermark":"wm-"+str(snap["source_watermark"]),"next_watermark":"wm-"+str(_v124_current_watermark()),
          "sync_lag_sec":round(lag,3) if lag is not None else None,"refreshing":V124_INDEX_REFRESHING.is_set(),"retry_after_sec":max(5,int(CFG.get("session_index_refresh_sec",30))),
          "session_video_total":int(snap["kpi"].get("cut_session_total",total)),"ai_event_total":snap["kpi"].get("ai_event_total"),
          "comparison_row_total":snap["kpi"].get("comparison_row_total"),"playable_media_total":int(snap["kpi"].get("media_available_total",0)),
          "catalog_scope":"finalized-review-session-v3-classification",
          "data_source":"persistent-session-index","kpi":snap["kpi"],**api_meta()}
    rv=jsonify(body);rv.set_etag(etag);rv.headers["Cache-Control"]="private, no-cache";return rv

_v124_original_health=app.view_functions.get("health")
def _v124_health():
    rv=_v124_original_health() if _v124_original_health else jsonify({"ok":True})
    resp,status=(rv if isinstance(rv,tuple) else (rv,200))
    try:data=resp.get_json() or {}
    except Exception:data={}
    last=_v124_state_fast("last_index_refresh","");lag=None
    try:lag=max(0.0,(now_dt()-datetime.fromisoformat(last).astimezone(KSNK_TZ)).total_seconds()) if last else None
    except Exception:lag=None
    _wm=_v124_state_fast("watermark","0")
    data.setdefault("checks",{})["session_index"]={"ok":V124_INDEX_READY.is_set(),"refreshing":V124_INDEX_REFRESHING.is_set(),"last_refresh_at":last or None,"sync_lag_sec":round(lag,3) if lag is not None else None,"watermark":"wm-"+str(_wm)}
    if not V124_INDEX_READY.is_set():data["ok"]=False;status=503
    return jsonify(data),status
if _v124_original_health:app.view_functions["health"]=_v124_health

def _v124_iter_evidence(payload):
    out=[]
    for key in ("evidence_segments","evidence","segments"):
        v=payload.get(key)
        if isinstance(v,list):out.extend([x for x in v if isinstance(x,dict)])
    return out

def _v124_validate_feedback(payload):
    required=("schema_version","feedback_id","session_id","review_id","review_revision","human_classification","ai_classification","disagreement","checklist_version","checklist_results","evidence_segments","training_use","payload_sha256")
    missing=[k for k in required if k not in payload]
    if missing:
        return (422,"FEEDBACK_CONTRACT_MISSING","Thiếu trường bắt buộc: "+", ".join(missing))
    for key in ("schema_version","feedback_id","session_id","review_id","checklist_version"):
        if not str(payload.get(key) or "").strip():
            return (422,"FEEDBACK_CONTRACT_EMPTY",f"{key} không được để trống.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}",str(payload.get("payload_sha256") or "")):
        return (422,"PAYLOAD_HASH_REQUIRED","payload_sha256 phải là SHA-256 64 ký tự hex.")
    if not str(payload.get("media_generation_id") or "").strip():
        return (422,"MEDIA_FINGERPRINT_REQUIRED","media_generation_id của video đã audit là bắt buộc trong Version 1.")
    try:
        rr=int(payload.get("review_revision")); rv=int(payload.get("revision",rr))
        if rr<1 or rv!=rr:return (422,"REVIEW_REVISION_INVALID","review_revision/revision phải >=1 và đồng nhất.")
    except Exception:return (422,"REVIEW_REVISION_INVALID","review_revision phải là số nguyên >=1.")
    if not isinstance(payload.get("disagreement"),bool):return (422,"DISAGREEMENT_INVALID","disagreement phải là boolean.")
    ai=payload.get("ai_classification");human=normalize_class(payload.get("human_classification"))
    if ai is not None and str(ai) not in ("no_wash","routine","surgical","unclassified"):
        return (422,"AI_CLASSIFICATION_INVALID","ai_classification không thuộc contract.")
    expected_disagreement=bool(ai not in (None,"unclassified") and str(ai)!=human)
    if bool(payload.get("disagreement"))!=expected_disagreement:
        return (422,"DISAGREEMENT_MISMATCH","disagreement không khớp ai_classification/human_classification.")
    if not isinstance(payload.get("checklist_results"),list):return (422,"CHECKLIST_INVALID","checklist_results phải là danh sách.")
    if not isinstance(payload.get("evidence_segments"),list):return (422,"EVIDENCE_INVALID","evidence_segments phải là danh sách.")
    sid=str(payload.get("session_id") or "").strip();sess=find_session(sid) if sid else None
    if not sess:return (404,"SESSION_NOT_FOUND","session_id chưa tồn tại trong danh mục Session của Adapter.")
    if str(sess.get("media_status") or "")!="ready":
        return (409,"MEDIA_NOT_READY_FOR_FEEDBACK","Chỉ nhận feedback mới khi media_status=ready.")
    expected_gen=str(sess.get("media_generation_id") or "").strip()
    got_gen=str(payload.get("media_generation_id") or "").strip()
    if not expected_gen:return (409,"MEDIA_GENERATION_UNAVAILABLE","Session hiện tại chưa có media_generation_id ổn định.")
    if not secrets.compare_digest(got_gen,expected_gen):
        return (409,"MEDIA_GENERATION_MISMATCH","Video đã audit không còn cùng media_generation_id với Session hiện tại.")
    evidence=_v124_iter_evidence(payload);dur=None
    try:dur=float(sess.get("duration_sec")) if sess.get("duration_sec") is not None else None
    except Exception:dur=None
    if evidence and dur is None:
        probe=media_readiness(sess.get("_path"),schedule=False,sync=True) if sess.get("_path") else {}
        try:dur=float(probe.get("duration_sec")) if probe.get("duration_sec") is not None else None
        except Exception:dur=None
        if dur is None:return (422,"SESSION_DURATION_UNKNOWN","Không xác định được duration nên chưa thể kiểm chứng evidence timecode.")
    for i,e in enumerate(evidence):
        for k in ("criterion_id","conclusion","note"):
            if k not in e:return (422,"EVIDENCE_CONTRACT_MISSING",f"Evidence #{i+1} thiếu {k}.")
        if not str(e.get("criterion_id") or "").strip():
            return (422,"EVIDENCE_CRITERION_REQUIRED",f"Evidence #{i+1} thiếu criterion_id hợp lệ.")
        st=e.get("start_sec");en=e.get("end_sec")
        try:st=float(st);en=float(en)
        except Exception:return (422,"INVALID_EVIDENCE_TIMECODE",f"Evidence #{i+1} thiếu start/end hợp lệ.")
        if st<0 or en<st:return (422,"INVALID_EVIDENCE_TIMECODE",f"Evidence #{i+1} có khoảng thời gian không hợp lệ.")
        if dur is not None and en>dur+0.5:return (422,"EVIDENCE_OUT_OF_RANGE",f"Evidence #{i+1} vượt quá thời lượng Session ({dur:.3f}s).")
    # IPC owns checklist_version, criterion IDs and business rules. The Adapter only
    # validates transport structure/duplicate IDs/result enum; it does NOT hard-code
    # the IPC 17-step checklist or require IPC business-note rules.
    checklist=payload.get("checklist_results") or [];ids=[];seen=set()
    for i,x in enumerate(checklist):
        if not isinstance(x,dict):
            return (422,"CHECKLIST_INVALID",f"Checklist #{i+1} không phải object hợp lệ.")
        for k in ("criterion_id","result"):
            if k not in x:
                return (422,"CHECKLIST_CONTRACT_MISSING",f"Checklist #{i+1} thiếu {k}.")
        cid=str(x.get("criterion_id") or "")
        result=str(x.get("result") or "")
        if not cid:
            return (422,"CHECKLIST_CRITERION_REQUIRED",f"Checklist #{i+1} thiếu criterion_id.")
        if cid in seen:
            return (422,"CHECKLIST_DUPLICATE_CRITERION",f"Tiêu chí {cid} xuất hiện nhiều lần.")
        seen.add(cid);ids.append(cid)
        if result not in ("pass","fail","not_applicable"):
            return (422,"CHECKLIST_RESULT_INVALID",f"Kết quả tiêu chí {cid} không hợp lệ.")
    return None

def _v124_file_sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def _v124_safe_name(v):
    return re.sub(r"[^A-Za-z0-9._-]+","_",str(v or "evidence"))[:80] or "evidence"

def _v124_extract_evidence_clip(src,dst,start_sec,end_sec):
    duration=max(0.01,float(end_sec)-float(start_sec))
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-ss",f"{float(start_sec):.3f}","-i",str(src),"-t",f"{duration:.3f}",
         "-map","0:v:0","-map","0:a?","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-movflags","+faststart",str(dst)]
    try:
        cp=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=max(30,int(duration*4)+30))
    except FileNotFoundError:
        raise RuntimeError("ffmpeg-not-installed")
    if cp.returncode!=0 or not Path(dst).is_file() or Path(dst).stat().st_size<1024:
        raise RuntimeError("ffmpeg-evidence-clip-failed:"+(cp.stderr or "")[-500:])

def _v124_safe_archive_error(exc):
    """Return a trace-safe archive error code without leaking local paths/commands."""
    if isinstance(exc, FileNotFoundError):
        return "session-media-not-found"
    text=str(exc or "").lower()
    for code in ("ffmpeg-not-installed","ffmpeg-evidence-clip-failed","session-media-not-found"):
        if text.startswith(code):
            return code
    return "archive-"+type(exc).__name__.lower()

def _v124_archive_feedback(fid):
    c=db();fb=c.execute("SELECT * FROM feedback WHERE feedback_id=?",(fid,)).fetchone();c.close()
    if not fb:return
    sid=str(fb["session_id"]);sess=find_session(sid)
    if not sess:
        c=db();c.execute("UPDATE feedback SET archive_status='failed',updated_at=? WHERE feedback_id=?",(now_iso(),fid));c.execute("INSERT OR REPLACE INTO evidence_archives_v124(feedback_id,archive_id,status,created_at,error) VALUES(?,?,?,?,?)",(fid,"arc_"+hashlib.sha256(fid.encode()).hexdigest()[:24],"failed",now_iso(),"session-not-found"));c.commit();c.close();return
    cam=str(sess.get("camera_id") or "");video=str(sess.get("video_name") or "");main=sess.get("_path");date,_=_date_time_from_video(video);date=str(date or "")
    base=os.path.splitext(os.path.basename(video))[0]
    for suf in ("_clean","_overlay","_raw"):
        if base.endswith(suf):base=base[:-len(suf)]
    cand=[("session",Path(main) if main else None),
          ("clean",BASE/"runs"/"video_output"/"clean_sessions"/cam/date/(base+"_clean.mp4")),
          ("event",BASE/"runs"/"video_output"/"event_clips"/cam/date/(base+"_overlay.mp4"))]
    arc_id="arc_"+hashlib.sha256(f"{fid}|{sid}".encode()).hexdigest()[:24];dst=V124_ARCHIVE_ROOT/fid;tmp=dst.with_name(dst.name+".tmp")
    try:
        if dst.exists():shutil.rmtree(dst)
        if tmp.exists():shutil.rmtree(tmp)
        tmp.mkdir(parents=True,exist_ok=True);files=[]
        for kind,p in cand:
            if not p or not Path(p).is_file():continue
            target=tmp/(kind+Path(p).suffix.lower())
            try:os.link(str(p),str(target))
            except Exception:shutil.copy2(str(p),str(target))
            files.append({"kind":kind,"file":target.name,"size_bytes":target.stat().st_size,"sha256":_v124_file_sha256(target)})
        if not any(x["kind"]=="session" for x in files):raise FileNotFoundError("session-media-not-found")
        payload=json.loads(fb["payload_json"] or "{}")
        evidence_manifest=[]
        for idx,e in enumerate(_v124_iter_evidence(payload),1):
            st=float(e.get("start_sec")); en=float(e.get("end_sec")); cid=_v124_safe_name(e.get("criterion_id") or f"e{idx}")
            clip=tmp/f"evidence_{idx:02d}_{cid}_{st:.2f}_{en:.2f}.mp4"
            _v124_extract_evidence_clip(Path(main),clip,st,en)
            item={"kind":"evidence_clip","criterion_id":str(e.get("criterion_id") or ""),"start_sec":st,"end_sec":en,"file":clip.name,"size_bytes":clip.stat().st_size,"sha256":_v124_file_sha256(clip)}
            files.append(item);evidence_manifest.append(item)
        (tmp/"feedback.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2,sort_keys=True),encoding="utf-8")
        files.append({"kind":"feedback","file":"feedback.json","size_bytes":(tmp/"feedback.json").stat().st_size,"sha256":_v124_file_sha256(tmp/"feedback.json")})
        manifest={"archive_id":arc_id,"feedback_id":fid,"session_id":sid,"created_at":now_iso(),"media_generation_id":payload.get("media_generation_id"),"files":files,"evidence_clips":evidence_manifest,"retention":"independent-retrain-archive"}
        mtext=json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True);(tmp/"manifest.json").write_text(mtext,encoding="utf-8");msha=hashlib.sha256(mtext.encode()).hexdigest()
        dst.parent.mkdir(parents=True,exist_ok=True);os.replace(tmp,dst)
        c=db();c.execute("INSERT OR REPLACE INTO evidence_archives_v124(feedback_id,archive_id,status,manifest_sha256,created_at,completed_at,error) VALUES(?,?,?,?,?,?,NULL)",(fid,arc_id,"ready",msha,now_iso(),now_iso()));c.execute("UPDATE feedback SET archive_status='ready',evidence_archive_id=?,archive_manifest_sha256=?,updated_at=? WHERE feedback_id=?",(arc_id,msha,now_iso(),fid));c.commit();c.close()
    except Exception as e:
        shutil.rmtree(tmp,ignore_errors=True);c=db();c.execute("INSERT OR REPLACE INTO evidence_archives_v124(feedback_id,archive_id,status,created_at,error) VALUES(?,?,?,?,?)",(fid,arc_id,"failed",now_iso(),_v124_safe_archive_error(e)));c.execute("UPDATE feedback SET archive_status='failed',updated_at=? WHERE feedback_id=?",(now_iso(),fid));c.commit();c.close()

def _v124_archive_worker():
    while True:
        fid=V124_ARCHIVE_QUEUE.get()
        try:_v124_archive_feedback(fid)
        except Exception as e:print(f"[ADAPTER][ARCHIVE] {fid}: {type(e).__name__}")
        finally:V124_ARCHIVE_QUEUE.task_done()

def _v124_idempotency_precheck(payload):
    """Return an existing ACK before re-validating mutable Session/media state.

    This preserves true idempotency: a safe retry of an already accepted payload
    still returns the original ACK even if the Session media later changes.
    """
    idem=str(request.headers.get("Idempotency-Key") or "").strip()
    if not idem:
        return None
    supplied=str(payload.get("payload_sha256") or "").strip().lower()
    calc=feedback_payload_sha256(payload)
    if not re.fullmatch(r"[0-9a-f]{64}",supplied):
        return jerr(422,"PAYLOAD_HASH_REQUIRED","payload_sha256 phải là SHA-256 64 ký tự hex.")
    if not secrets.compare_digest(supplied,calc):
        return jerr(422,"PAYLOAD_HASH_MISMATCH","payload_sha256 không khớp nội dung feedback đã nhận.",{"computed_payload_sha256":calc})
    c=db();dup=c.execute("SELECT * FROM feedback WHERE idempotency_key=?",(idem,)).fetchone();c.close()
    if not dup:
        return None
    old_hash=str(dup["payload_sha256"] or "").lower()
    if not old_hash:
        try:old_hash=feedback_payload_sha256(json.loads(dup["payload_json"] or "{}"))
        except Exception:old_hash=payload_sha256_from_text(dup["payload_json"])
    if not secrets.compare_digest(old_hash,calc):
        return jerr(409,"IDEMPOTENCY_MISMATCH","Idempotency-Key đã được dùng cho một nội dung feedback khác.",
                    {"feedback_id":dup["feedback_id"],"stored_payload_sha256":old_hash,"received_payload_sha256":calc})
    archive_status=dup["archive_status"] if "archive_status" in dup.keys() else None
    body={"accepted":True,"feedback_id":dup["feedback_id"],"session_id":dup["session_id"],
          "revision":dup["revision"],"accepted_at":dup["received_at"],"duplicate":True,
          "trace_id":dup["trace_id"],"payload_sha256":old_hash,**api_meta()}
    if archive_status:body["archive_status"]=archive_status
    return jsonify(body),200

_v124_original_feedback_post=app.view_functions.get("feedback_post")
def _v124_feedback_post():
    payload=request.get_json(silent=True) or {}
    duplicate=_v124_idempotency_precheck(payload)
    if duplicate is not None:
        return duplicate
    err=_v124_validate_feedback(payload)
    if err:return jerr(err[0],err[1],err[2])
    rv=_v124_original_feedback_post();resp,status=(rv if isinstance(rv,tuple) else (rv,200))
    try:data=resp.get_json() or {}
    except Exception:data={}
    if status in (200,201) and data.get("accepted"):
        fid=str(data.get("feedback_id") or payload.get("feedback_id") or "")
        if fid and not data.get("duplicate"):
            c=db();c.execute("UPDATE feedback SET archive_status='pending',updated_at=? WHERE feedback_id=?",(now_iso(),fid));c.commit();c.close();V124_ARCHIVE_QUEUE.put(fid)
            data["archive_status"]="pending"
        elif fid and data.get("duplicate"):
            c=db();row=c.execute("SELECT archive_status FROM feedback WHERE feedback_id=?",(fid,)).fetchone();c.close()
            if row and row["archive_status"]:data["archive_status"]=row["archive_status"]
        resp=jsonify(data)
    return resp,status
if _v124_original_feedback_post:app.view_functions["feedback_post"]=_v124_feedback_post

# ---------------------------------------------------------------------------
# AI-ONLY ADMIN HELPERS - NOT PART OF THE IPC CLIENT CONTRACT.
# These routes are protected by retrain:admin + local-only policy in the AUTO
# security wrapper. IPC/NestJS must not call them during V1 pilot.
# IPC reads retrain state only through /human-feedback/{feedback_id}/trace.
# ---------------------------------------------------------------------------
def _v124_dataset_build_next():
    d=request.get_json(silent=True) or {};parent=str(d.get("parent_version") or "MFH_V1");version=str(d.get("dataset_version") or "").strip()
    if not version:return jerr(400,"DATASET_VERSION_REQUIRED","dataset_version là bắt buộc.")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}",version):return jerr(400,"INVALID_DATASET_VERSION","dataset_version chỉ dùng chữ, số, dấu chấm, gạch ngang/gạch dưới.")
    c=db()
    if c.execute("SELECT 1 FROM datasets WHERE dataset_version=?",(version,)).fetchone():c.close();return jerr(409,"DATASET_EXISTS","dataset_version đã tồn tại.")
    if not c.execute("SELECT 1 FROM datasets WHERE dataset_version=?",(parent,)).fetchone():c.close();return jerr(404,"PARENT_DATASET_NOT_FOUND","parent_version không tồn tại.")
    fbs=c.execute("""SELECT feedback_id,evidence_archive_id,archive_manifest_sha256,payload_sha256 FROM feedback
                     WHERE effective=1 AND training_use=1 AND dataset_status='pending' AND archive_status='ready'
                     ORDER BY received_at""").fetchall();c.close()
    if not fbs:return jerr(409,"DATASET_EMPTY","Chưa có feedback được duyệt training_use=true và archive sẵn sàng.")
    dst=V124_DATASET_ROOT/version;tmp=dst.with_name(dst.name+".tmp");shutil.rmtree(tmp,ignore_errors=True);tmp.mkdir(parents=True,exist_ok=True)
    items=[{"feedback_id":r["feedback_id"],"evidence_archive_id":r["evidence_archive_id"],"archive_manifest_sha256":r["archive_manifest_sha256"],"payload_sha256":r["payload_sha256"]} for r in fbs]
    manifest={"dataset_version":version,"parent_version":parent,"created_at":now_iso(),"sample_count":len(items),"samples":items,"artifact_type":"versioned-feedback-dataset-manifest"}
    text=canonical_payload_json(manifest);msha=hashlib.sha256(text.encode()).hexdigest();(tmp/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True),encoding="utf-8");dst.parent.mkdir(parents=True,exist_ok=True);os.replace(tmp,dst);artifact_id="dataset_"+msha[:24]
    c=db();ts=now_iso();c.execute("INSERT INTO datasets(dataset_version,name,source,status,locked,parent_version,sample_count,created_at,notes,artifact_id,artifact_sha256,artifact_status) VALUES(?,?,?,'frozen',1,?,?,?,?,?,?,?)",(version,str(d.get("name") or version),"approved KSNK feedback",parent,len(items),ts,str(d.get("notes") or ""),artifact_id,msha,"ready"))
    for r in fbs:c.execute("INSERT INTO dataset_feedback(dataset_version,feedback_id,added_at) VALUES(?,?,?)",(version,r["feedback_id"],ts));c.execute("UPDATE feedback SET dataset_status='included',dataset_version=?,updated_at=? WHERE feedback_id=?",(version,ts,r["feedback_id"]))
    c.commit();c.close();return jsonify({"dataset_version":version,"parent_version":parent,"feedback_count":len(items),"status":"frozen","artifact_id":artifact_id,"artifact_sha256":msha,"created_at":ts,**api_meta()}),201

_v124_original_feedback_trace=app.view_functions.get("feedback_trace")
def _v124_feedback_trace(fid):
    rv=_v124_original_feedback_trace(fid);resp,status=(rv if isinstance(rv,tuple) else (rv,200))
    if status!=200:return rv
    try:data=resp.get_json() or {}
    except Exception:data={}
    c=db();fb=c.execute("SELECT archive_status,evidence_archive_id,archive_manifest_sha256,dataset_version,training_job_id,updated_at FROM feedback WHERE feedback_id=?",(fid,)).fetchone();job=None;ds=None;model=None;arc=None
    if fb and fb["evidence_archive_id"]:arc=c.execute("SELECT * FROM evidence_archives_v124 WHERE feedback_id=?",(fid,)).fetchone()
    if fb and fb["dataset_version"]:ds=c.execute("SELECT * FROM datasets WHERE dataset_version=?",(fb["dataset_version"],)).fetchone()
    if fb and fb["training_job_id"]:job=c.execute("SELECT * FROM training_jobs WHERE training_job_id=?",(fb["training_job_id"],)).fetchone()
    if job and job["model_version"]:model=c.execute("SELECT * FROM models WHERE model_version=?",(job["model_version"],)).fetchone()
    c.close()
    data.setdefault("archive_status",fb["archive_status"] if fb else "not_started")
    data.setdefault("dataset_status","not_included")
    data.setdefault("training_status",job["status"] if job else "not_started")
    data.setdefault("evaluation_status",job["evaluation_status"] if job else "not_evaluated")
    data.setdefault("promotion_status",(model["promotion_status"] if model and "promotion_status" in model.keys() and model["promotion_status"] else ("promoted" if model and int(model["production"] or 0)==1 else "not_promoted")))
    if fb:data.update({"evidence_archive_id":fb["evidence_archive_id"],"evidence_archive_sha256":fb["archive_manifest_sha256"],"updated_at":fb["updated_at"]})
    if arc and arc["error"]:data.update({"reason":arc["error"],"retryable":True})
    else:data.update({"reason":None,"retryable":False})
    if ds:data.update({"dataset_status":ds["status"],"dataset_version":ds["dataset_version"],"dataset_artifact_id":ds["artifact_id"],"dataset_artifact_sha256":ds["artifact_sha256"],"dataset_artifact_status":ds["artifact_status"]})
    if job:data.update({"training_job_id":job["training_job_id"],"training_status":job["status"],"training_artifact_id":job["artifact_id"],"training_artifact_sha256":job["artifact_sha256"],"evaluation_status":job["evaluation_status"],"evaluation_sha256":job["evaluation_sha256"]})
    if model:data.update({"model_candidate":model["model_version"],"model_artifact_id":model["artifact_id"],"model_artifact_sha256":model["artifact_sha256"],"model_evaluation_sha256":model["evaluation_sha256"]})
    data["timestamp"]=data.get("updated_at") or now_iso()
    return jsonify(data),200
if _v124_original_feedback_trace:app.view_functions["feedback_trace"]=_v124_feedback_trace


def _v124_jobs_create():
    d=request.get_json(silent=True) or {};jid=str(d.get("training_job_id") or "").strip();dv=str(d.get("dataset_version") or "").strip()
    if not jid or not dv:return jerr(400,"INVALID_TRAINING_JOB","training_job_id và dataset_version là bắt buộc.")
    c=db();ds=c.execute("SELECT * FROM datasets WHERE dataset_version=?",(dv,)).fetchone()
    if not ds:c.close();return jerr(404,"DATASET_NOT_FOUND","dataset_version không tồn tại.")
    if str(ds["artifact_status"] or "")!="ready" or not ds["artifact_sha256"]:c.close();return jerr(409,"DATASET_ARTIFACT_NOT_READY","Dataset chưa có artifact thật được Adapter xác minh.")
    ts=now_iso()
    try:
        c.execute("INSERT INTO training_jobs(training_job_id,dataset_version,status,model_version,created_at,started_at,completed_at,notes,artifact_status,evaluation_status) VALUES(?,?,? ,NULL,?,NULL,NULL,?,'pending','not_evaluated')",
                  (jid,dv,"queued",ts,str(d.get("notes") or "")));c.commit()
    except sqlite3.IntegrityError:c.close();return jerr(409,"TRAINING_JOB_EXISTS","training_job_id đã tồn tại.")
    c.close();return jsonify({"training_job_id":jid,"dataset_version":dv,"status":"queued","proof_status":"job-record-created; training not yet completed",**api_meta()}),201

@app.post("/integration/v1/training-jobs/<jid>/start")
def v124_training_start(jid):
    c=db();r=c.execute("SELECT * FROM training_jobs WHERE training_job_id=?",(jid,)).fetchone()
    if not r:c.close();return jerr(404,"TRAINING_JOB_NOT_FOUND","Không tìm thấy training job.")
    if str(r["status"] or "") not in ("queued","planned"):c.close();return jerr(409,"TRAINING_JOB_STATE_INVALID","Training job không ở trạng thái có thể bắt đầu.")
    ts=now_iso();c.execute("UPDATE training_jobs SET status='running',started_at=? WHERE training_job_id=?",(ts,jid));c.commit();c.close();return jsonify({"training_job_id":jid,"status":"running","started_at":ts,**api_meta()})

@app.post("/integration/v1/training-jobs/<jid>/complete")
def v124_training_complete(jid):
    d=request.get_json(silent=True) or {};model_path=Path(str(d.get("model_artifact_path") or "")).expanduser();metrics_path=Path(str(d.get("metrics_path") or "")).expanduser();mv=str(d.get("model_version") or "").strip()
    if not mv or not model_path.is_file() or not metrics_path.is_file():return jerr(422,"TRAINING_ARTIFACT_REQUIRED","Cần model_version, model_artifact_path và metrics_path tồn tại thật trên máy AI.")
    c=db();job=c.execute("SELECT * FROM training_jobs WHERE training_job_id=?",(jid,)).fetchone()
    if not job:c.close();return jerr(404,"TRAINING_JOB_NOT_FOUND","Không tìm thấy training job.")
    msha=_v124_file_sha256(model_path);esha=_v124_file_sha256(metrics_path);artifact_id="model_"+msha[:24]
    try:metrics=json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:metrics={"metrics_file_sha256":esha}
    ts=now_iso();c.execute("UPDATE training_jobs SET status='completed',model_version=?,completed_at=?,artifact_status='ready',artifact_id=?,artifact_sha256=?,exit_code=0,metrics_json=?,evaluation_status='pending' WHERE training_job_id=?",
              (mv,ts,artifact_id,msha,canonical_payload_json(metrics),jid))
    c.execute("INSERT OR REPLACE INTO models(model_version,training_job_id,dataset_version,status,production,created_at,notes,artifact_id,artifact_sha256,evaluation_sha256) VALUES(?,?,?,'candidate',0,?,?,?, ?,NULL)",
              (mv,jid,job["dataset_version"],ts,str(d.get("notes") or ""),artifact_id,msha))
    c.execute("UPDATE feedback SET training_job_id=? WHERE dataset_version=?",(jid,job["dataset_version"]));c.commit();c.close()
    return jsonify({"training_job_id":jid,"status":"completed","model_version":mv,"model_artifact_id":artifact_id,"model_artifact_sha256":msha,"metrics_sha256":esha,"completed_at":ts,**api_meta()})

@app.post("/integration/v1/models/<mv>/evaluate")
def v124_model_evaluate(mv):
    d=request.get_json(silent=True) or {};ep=Path(str(d.get("evaluation_path") or "")).expanduser()
    if not ep.is_file():return jerr(422,"EVALUATION_ARTIFACT_REQUIRED","evaluation_path phải là file kết quả đánh giá thật trên máy AI.")
    sha=_v124_file_sha256(ep)
    try:ev=json.loads(ep.read_text(encoding="utf-8"))
    except Exception:ev={}
    passed=d.get("passed")
    if passed is None:passed=ev.get("passed") if isinstance(ev,dict) else None
    status="evaluated_pass" if passed is True else ("evaluated_fail" if passed is False else "evaluated")
    c=db();m=c.execute("SELECT * FROM models WHERE model_version=?",(mv,)).fetchone()
    if not m:c.close();return jerr(404,"MODEL_NOT_FOUND","Không tìm thấy model candidate.")
    c.execute("UPDATE models SET status=?,evaluation_sha256=? WHERE model_version=?",(status,sha,mv))
    if m["training_job_id"]:c.execute("UPDATE training_jobs SET evaluation_status=?,evaluation_sha256=? WHERE training_job_id=?",(status,sha,m["training_job_id"]))
    c.commit();c.close();return jsonify({"model_version":mv,"evaluation_status":status,"evaluation_sha256":sha,**api_meta()})

def _v124_models_create_disabled():
    return jerr(409,"MODEL_METADATA_ONLY_DISABLED","Adapter không cho tạo model chỉ bằng metadata. Hãy hoàn tất training job với artifact thật qua /training-jobs/{id}/complete.")

def start_v124_background_services(wait_initial=True,timeout=30):
    global V124_INDEX_THREAD,V124_ARCHIVE_THREAD,V124_METRICS_THREAD

    # R11 NON-BLOCK START:
    # Do NOT run a full synchronous reindex here. START_ADAPTER must be able to
    # bring :5003 and :5002 online immediately. The background index worker below
    # already calls _v124_refresh_index() on its own loop and will rebuild
    # surgical/routine/no_wash classifications asynchronously.
    print(
        "[ADAPTER][R11-CLASSIFICATION] background reindex scheduled; startup is non-blocking",
        flush=True,
    )

    if not V124_ARCHIVE_THREAD or not V124_ARCHIVE_THREAD.is_alive():
        V124_ARCHIVE_THREAD=threading.Thread(target=_v124_archive_worker,name="adapter-evidence-archive",daemon=True);V124_ARCHIVE_THREAD.start()
    if not V124_METRICS_THREAD or not V124_METRICS_THREAD.is_alive():
        V124_METRICS_THREAD=threading.Thread(target=_v124_metrics_worker,name="adapter-api-metrics",daemon=True);V124_METRICS_THREAD.start()
    if not V124_INDEX_THREAD or not V124_INDEX_THREAD.is_alive():
        V124_INDEX_STOP.clear();V124_INDEX_THREAD=threading.Thread(target=_v124_index_worker,name="adapter-session-index",daemon=True);V124_INDEX_THREAD.start()
    if wait_initial:V124_INDEX_READY.wait(max(1,int(timeout)))
    return V124_INDEX_READY.is_set()

# Runtime latency evidence for SLO measurement. No SLO is declared PASS until
# measured on the deployment network.
@app.after_request
def _v124_metrics(response):
    """Attach latency header and queue metrics without blocking the IPC response."""
    try:
        started=getattr(g,"request_started_v124",None)
        if started is not None and request.path.startswith("/integration/v1/"):
            ms=(time.perf_counter()-started)*1000.0
            response.headers["X-Response-Time-Ms"]=f"{ms:.3f}"
            err_code=None
            try:
                jd=response.get_json(silent=True) if response.is_json else None
                if isinstance(jd,dict) and isinstance(jd.get("error"),dict):
                    err_code=str(jd["error"].get("code") or "") or None
            except Exception:
                pass
            rec=(now_iso(),_request_id(),request.method,request.path,int(response.status_code),float(ms),
                 getattr(g,"snapshot_version_v124",None),getattr(g,"item_count_v124",None),
                 1 if getattr(g,"cache_hit_v124",False) else 0,err_code)
            try:
                V124_METRICS_QUEUE.put_nowait(rec)
            except queue.Full:
                # Metrics are diagnostic only. Dropping one sample is safer than
                # blocking /health, /sessions or /media behind an index writer.
                pass
    except Exception:
        pass
    return response

def _v124_metrics_worker():
    """Best-effort asynchronous metrics writer; never participates in request latency."""
    while not V124_INDEX_STOP.is_set():
        try:
            rec=V124_METRICS_QUEUE.get(timeout=0.5)
        except queue.Empty:
            continue
        c=None
        try:
            c=sqlite3.connect(str(DB_PATH),timeout=1.0)
            c.execute("PRAGMA busy_timeout=1000")
            c.execute("INSERT INTO api_metrics_v124(at,request_id,method,path,status_code,latency_ms,snapshot_version,item_count,cache_hit,error_code) VALUES(?,?,?,?,?,?,?,?,?,?)",rec)
            c.commit()
        except sqlite3.OperationalError:
            # Do not retry synchronously; a later request supplies fresh SLO evidence.
            pass
        except Exception:
            pass
        finally:
            if c is not None:
                try:c.close()
                except Exception:pass
            try:V124_METRICS_QUEUE.task_done()
            except Exception:pass


@app.before_request
def _v124_start_timer():
    if request.path.startswith("/integration/v1/"):g.request_started_v124=time.perf_counter()


if __name__=="__main__":
    raise SystemExit("Không chạy integration_adapter_core.py trực tiếp. Hãy dùng START_ADAPTER.py để bật AUTO TOKEN Multi-Client và scope.")

# IPC-original/1 receives durable ACK independently of AI Session registry.
# Existing 1.0 feedback handler remains untouched.
import ipc_feedback_bridge as _ipc_feedback_bridge
_ipc_feedback_bridge.install(app)

# IPC transport audit: non-blocking, best-effort HTTP response journal.
import ipc_transfer_monitor as _ipc_transfer_monitor
_ipc_transfer_monitor.install_adapter(app)
