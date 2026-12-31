# -*- coding: utf-8 -*-
"""
SMART KSNK AI Integration Adapter v1.2.0

Selected additions:
- IPC API CONTRACT
- FEEDBACK CONTRACT
- DATASET/RETRAIN TRACE
- SECURITY HANDOFF
- OPENAPI FINAL

AI core/app_run.py is NOT modified.
"""
import os,re,json,time,hashlib,sqlite3,secrets,threading,platform,subprocess,mimetypes,uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime
from urllib.parse import quote
import requests
from flask import Flask,jsonify,request,Response,send_file

VERSION="1.2.1-hotfix1"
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
 "snapshot_ttl_sec":60,
 "media_probe_timeout_sec":3,
 "retention_video_days":3,
 "retention_feedback_days":3650,
 "deployment_name":"SMART-KSNK-AI-ADAPTER"
}

def now_iso():
    return datetime.now().astimezone().isoformat()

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

LOCAL_SESSION_ROOT=BASE/"runs"/"video_output"/"sessions"

# ============================================================
# DB
# ============================================================
def db():
    c=sqlite3.connect(str(DB_PATH),timeout=30)
    c.row_factory=sqlite3.Row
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
    # V1.2.1 DB migration from earlier adapter schemas.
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

def jerr(status,code,msg,details=None):
    d={"ok":False,"error":{"code":code,"message":msg},"generated_at":now_iso()}
    if details is not None:
        d["error"]["details"]=details
    return jsonify(d),status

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
    cam=os.path.basename(str(cam or ""))
    video=os.path.basename(str(video or ""))
    if not cam or not video:
        return None
    d,_=_date_time_from_video(video)
    candidates=[]
    if d:
        dd=f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        for date_dir in (d,dd):
            candidates += [
                LOCAL_SESSION_ROOT/cam/date_dir/video,
                LOCAL_SESSION_ROOT/cam/date_dir/"session"/video,
                LOCAL_SESSION_ROOT/cam/date_dir/"Session"/video,
            ]
    candidates.append(LOCAL_SESSION_ROOT/cam/video)
    for p in candidates:
        try:
            if p.is_file():
                return str(p.resolve())
        except Exception:
            pass
    root=LOCAL_SESSION_ROOT/cam
    try:
        if root.is_dir():
            for dp,dns,fns in os.walk(str(root)):
                dns[:]=[x for x in dns if x.lower() not in ("thumbnails","__pycache__")]
                if video in fns:
                    return str(Path(dp,video).resolve())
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
        return datetime.strptime(d+t,"%Y%m%d%H%M%S").astimezone().isoformat()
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
    vals=[]
    if isinstance(compare,dict):
        vals += [compare.get(k) for k in ("ai_class","ai_classification","classification","bucket","ai_label")]
    if isinstance(summary,dict):
        final=summary.get("final_decision") if isinstance(summary.get("final_decision"),dict) else {}
        vals += [final.get(k) for k in ("class","code","label")]
        vals += [summary.get(k) for k in ("wash_type","classification","final_class","final_label","decision")]
    for v in vals:
        c=normalize_class(v)
        if c!="unclassified":
            return c
    return "unclassified"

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

# ============================================================
# Stable session registry
# ============================================================
def canonical_session_id(cam,video):
    """
    Stable adapter ID persisted in SQLite.

    V1.2.1 collision guard:
    historical/migrated files can share cam+date+SID+PID.
    If the human-readable candidate already belongs to another source_key,
    append a deterministic short hash instead of raising UNIQUE constraint.
    """
    cam=str(cam or "")
    video=os.path.basename(str(video or ""))
    key=f"{cam}|{video}"
    c=db()
    r=c.execute("SELECT session_id FROM session_registry WHERE source_key=?",(key,)).fetchone()
    if r:
        c.execute("UPDATE session_registry SET last_seen_at=? WHERE source_key=?",(now_iso(),key))
        c.commit()
        sid=r["session_id"]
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
        c.commit()
    except sqlite3.IntegrityError:
        # Another worker may have inserted concurrently.
        r=c.execute("SELECT session_id FROM session_registry WHERE source_key=?",(key,)).fetchone()
        if r:
            sid=r["session_id"]
        else:
            c.close()
            raise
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

def normalize_session(v,compare=None):
    cam=str(v.get("cam") or v.get("camera_id") or "")
    video=str(v.get("filename") or v.get("video") or v.get("file") or "")
    sid=canonical_session_id(cam,video)
    path=resolve_local_session_path(cam,video)
    summary=summary_sidecar_from_path(path)
    ev=extract_evidence(summary,sid)
    d=v.get("duration_seconds",v.get("duration_sec",v.get("duration")))
    try: d=float(d) if d is not None else None
    except Exception: d=None
    # Keep list API fast: do not ffprobe every media file here.
    # Duration may remain null and can be resolved lazily on detail/media paths.
    media_status="ready" if path and Path(path).is_file() else "missing"
    return {
      "session_id":sid,
      "camera_id":cam,
      "camera_name":str(v.get("cam_display") or v.get("camera_name") or cam),
      "observed_at":observed_iso(video,v.get("time") or v.get("observed_at")),
      "duration_seconds":d,
      "ai_classification":extract_ai_classification(summary,compare),
      "ai_status":"completed" if media_status=="ready" else "failed",
      "media_status":media_status,
      "video_url":f"/integration/v1/sessions/{sid}/media" if media_status=="ready" else None,
      "thumbnail_url":f"/integration/v1/sessions/{sid}/thumbnail" if media_status=="ready" else None,
      "evidence_available":bool(ev),
      "video_name":video,
      "_path":path,
      "_summary":summary,
      "_evidence":ev
    }

def snapshot(date,cam="all",force=False):
    key=f"{date}|{cam}"
    ttl=max(1,int(CFG.get("snapshot_ttl_sec",15)))
    with SNAP_LOCK:
        old=SNAP.get(key)
        if old and not force and time.time()-old["t"]<ttl:
            return old["v"]
    cut=ai_json("/summary/cut_videos",{"date":date,"cam":cam})
    comp=ai_json("/summary/compare_data",{"date":date,"cam":cam})
    crows,cidx=compare_index(comp)
    sessions=[]
    for v in cut.get("videos") or []:
        fn=os.path.basename(str(v.get("filename") or v.get("video") or ""))
        sessions.append(normalize_session(v,cidx.get(fn)))
    ai_total=None
    for k in ("ai_event_total","total_ai_events","total_events","legacy_camera_summary_equivalent","total_ai","total"):
        if k in comp:
            try: ai_total=int(comp[k]); break
            except Exception: pass
    if ai_total is None:
        ai_total=len(crows)
    kpi={
      "cut_session_total":len(sessions),
      "ai_event_total":ai_total,
      "comparison_row_total":len(crows),
      "media_available_total":sum(1 for x in sessions if x["media_status"]=="ready"),
      "media_missing_total":sum(1 for x in sessions if x["media_status"]=="missing"),
      "duration_available_total":sum(1 for x in sessions if x["duration_seconds"] is not None),
    }
    can=json.dumps({"date":date,"cam":cam,"ids":[x["session_id"] for x in sessions],"kpi":kpi},sort_keys=True)
    out={"date":date,"camera_id":cam,"generated_at":now_iso(),
         "snapshot_version":"snap-"+hashlib.sha256(can.encode()).hexdigest()[:20],
         "kpi":kpi,"sessions":sessions}
    with SNAP_LOCK:
        SNAP[key]={"t":time.time(),"v":out}
    return out

def public_session(s):
    return {k:v for k,v in s.items() if not k.startswith("_")}

def find_session(sid,date=None,cam="all"):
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
                    "port":CFG["listen_port"],"ai_backend":AI_BASE,"ai_core_modified":False})

@app.get("/integration/v1/health")
def health():
    out={"ok":True,"service":"ai-integration-adapter","service_version":VERSION,
         "deployment_name":CFG.get("deployment_name"),"generated_at":now_iso(),"checks":{}}
    try:
        c=db(); c.execute("SELECT 1"); c.close()
        out["checks"]["database"]={"ok":True}
    except Exception as e:
        out["ok"]=False; out["checks"]["database"]={"ok":False,"error":str(e)}
    try:
        ai_login(True)
        r=ai_req("GET","/summary/cut_videos",params={"date":datetime.now().strftime("%Y-%m-%d"),"cam":"all"})
        ok=r.status_code==200 and "application/json" in str(r.headers.get("Content-Type","")).lower()
        out["checks"]["ai_backend"]={"ok":ok,"authenticated":True,"http_status":r.status_code}
        if not ok: out["ok"]=False
    except Exception as e:
        out["ok"]=False; out["checks"]["ai_backend"]={"ok":False,"authenticated":False,"error":str(e)}
    return jsonify(out),(200 if out["ok"] else 502)

# ============================================================
# IPC API CONTRACT
# ============================================================
@app.get("/integration/v1/sessions")
def sessions_list():
    date=str(request.args.get("date") or datetime.now().strftime("%Y-%m-%d"))
    cam=str(request.args.get("camera_id") or request.args.get("cam") or "all")
    try: page=max(1,int(request.args.get("page") or 1))
    except Exception: page=1
    try: ps=min(200,max(1,int(request.args.get("page_size") or 50)))
    except Exception: ps=50
    force=str(request.args.get("refresh") or "").lower() in ("1","true","yes")
    try:
        s=snapshot(date,cam,force)
    except Exception as e:
        print(f"[ADAPTER][SESSIONS] snapshot failed date={date} cam={cam}: {type(e).__name__}: {e}")
        return jerr(502,"SNAPSHOT_BUILD_FAILED",str(e),{"exception_type":type(e).__name__})
    items=s["sessions"]; start=(page-1)*ps; total=len(items)
    return jsonify({
      "items":[public_session(x) for x in items[start:start+ps]],
      "page":page,"page_size":ps,"total":total,
      "has_more":start+ps<total,
      "generated_at":s["generated_at"],
      "snapshot_version":s["snapshot_version"],
      "kpi":s["kpi"]
    })

@app.get("/integration/v1/sessions/<sid>")
def session_detail(sid):
    s=find_session(sid,request.args.get("date"),str(request.args.get("camera_id") or "all"))
    if not s: return jerr(404,"SESSION_NOT_FOUND","Không tìm thấy session_id.")
    out=public_session(s)
    out["evidence_timeline"]=s.get("_evidence") or []
    out["ai_steps"]=extract_steps(s.get("_summary") or {})
    out["metrics_snapshot"]=metrics_snapshot(s.get("_summary") or {})
    return jsonify(out)

@app.get("/integration/v1/sessions/<sid>/media")
def session_media(sid):
    s=find_session(sid,request.args.get("date"),str(request.args.get("camera_id") or "all"))
    if not s or not s.get("_path") or not Path(s["_path"]).is_file():
        return jerr(404,"MEDIA_MISSING","Media không tồn tại hoặc đã hết thời gian lưu.")
    p=s["_path"]
    rv=send_file(p,mimetype=mimetypes.guess_type(p)[0] or "video/mp4",
                 conditional=True,etag=True,max_age=0)
    rv.headers["Accept-Ranges"]="bytes"
    rv.headers["Cache-Control"]="no-store"
    return rv

@app.get("/integration/v1/sessions/<sid>/thumbnail")
def session_thumbnail(sid):
    s=find_session(sid,request.args.get("date"),str(request.args.get("camera_id") or "all"))
    if not s: return jerr(404,"SESSION_NOT_FOUND","Không tìm thấy session.")
    r=ai_req("GET","/video_thumb",params={"cam":s["camera_id"],"file":s["video_name"]},stream=True)
    if r.status_code!=200:
        return jerr(r.status_code,"THUMBNAIL_UNAVAILABLE","Thumbnail chưa khả dụng.")
    return Response(r.content,status=200,headers={"Content-Type":r.headers.get("Content-Type","image/jpeg")})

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
    try: d["payload"]=json.loads(d.pop("payload_json"))
    except Exception: d["payload"]={}
    return d

@app.post("/integration/v1/human-feedback")
def feedback_post():
    d=request.get_json(silent=True) or {}
    fid=str(d.get("feedback_id") or "").strip()
    sid=str(d.get("session_id") or "").strip()
    idem=str(request.headers.get("Idempotency-Key") or d.get("idempotency_key") or fid).strip()
    if not fid or not sid or not idem:
        return jerr(400,"INVALID_FEEDBACK","feedback_id, session_id và Idempotency-Key là bắt buộc.")

    # Accept new IPC contract and legacy human_review contract.
    human_class=str(d.get("human_classification") or "").strip()
    if not human_class and isinstance(d.get("human_review"),dict):
        legacy=str(d["human_review"].get("classification") or "")
        human_class={"none":"no_wash","routine":"routine","surgical":"surgical"}.get(legacy,legacy)
    if human_class not in ("no_wash","routine","surgical"):
        return jerr(400,"INVALID_CLASSIFICATION","human_classification phải là no_wash|routine|surgical.")

    try:
        rev=int(d.get("revision") or ((d.get("human_review") or {}).get("revision") if isinstance(d.get("human_review"),dict) else 1) or 1)
    except Exception:
        rev=1
    sup=str(d.get("supersedes_feedback_id") or "").strip() or None
    training_use=bool(d.get("training_use",False))

    c=db()
    dup=c.execute("SELECT * FROM feedback WHERE idempotency_key=?",(idem,)).fetchone()
    if dup:
        c.close()
        return jsonify({
          "accepted":True,"feedback_id":dup["feedback_id"],"session_id":dup["session_id"],
          "revision":dup["revision"],"accepted_at":dup["received_at"],
          "duplicate":True,"trace_id":dup["trace_id"]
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

    # HOTFIX ONLY: support old v1.0 feedback table without deleting/migrating DB.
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
      "payload_json":json.dumps(d,ensure_ascii=False),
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
        return jerr(500,"FEEDBACK_DB_INSERT_FAILED",str(e),{
          "exception_type":type(e).__name__,
          "db_columns":sorted(cols)
        })

    if sup:
        c.execute("UPDATE feedback SET effective=0,updated_at=? WHERE feedback_id=?",(ts,sup))
    c.commit(); c.close()
    audit_log("feedback_accepted",fid,{"session_id":sid,"revision":rev,"supersedes":sup})

    return jsonify({"accepted":True,"feedback_id":fid,"session_id":sid,"revision":rev,
                    "accepted_at":ts,"duplicate":False,"trace_id":trace}),201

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
      "received_at":d["received_at"],
      "payload":d["payload"]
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
      "trace_id":d["trace_id"]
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
    d=request.get_json(silent=True) or {}
    parent=str(d.get("parent_version") or "MFH_V1")
    version=str(d.get("dataset_version") or "").strip()
    if not version:
        return jerr(400,"DATASET_VERSION_REQUIRED","dataset_version là bắt buộc.")
    c=db()
    if c.execute("SELECT 1 FROM datasets WHERE dataset_version=?",(version,)).fetchone():
        c.close(); return jerr(409,"DATASET_EXISTS","dataset_version đã tồn tại.")
    if not c.execute("SELECT 1 FROM datasets WHERE dataset_version=?",(parent,)).fetchone():
        c.close(); return jerr(404,"PARENT_DATASET_NOT_FOUND","parent_version không tồn tại.")
    fbs=c.execute("""SELECT feedback_id FROM feedback
                     WHERE effective=1 AND training_use=1 AND dataset_status='pending'
                     ORDER BY received_at""").fetchall()
    ts=now_iso()
    c.execute("""INSERT INTO datasets
      (dataset_version,name,source,status,locked,parent_version,sample_count,created_at,notes)
      VALUES(?,?,?,'frozen',1,?,?,?,?)""",
      (version,str(d.get("name") or version),"MFH + effective IPC feedback",parent,len(fbs),ts,str(d.get("notes") or "")))
    for r in fbs:
        c.execute("INSERT INTO dataset_feedback(dataset_version,feedback_id,added_at) VALUES(?,?,?)",(version,r["feedback_id"],ts))
        c.execute("UPDATE feedback SET dataset_status='included',dataset_version=?,updated_at=? WHERE feedback_id=?",
                  (version,ts,r["feedback_id"]))
    c.commit(); c.close()
    return jsonify({"dataset_version":version,"parent_version":parent,"feedback_count":len(fbs),
                    "status":"frozen","created_at":ts}),201

@app.get("/integration/v1/training-jobs")
def jobs_list():
    c=db(); rows=[dict(x) for x in c.execute("SELECT * FROM training_jobs ORDER BY created_at DESC").fetchall()]; c.close()
    return jsonify({"items":rows})

@app.post("/integration/v1/training-jobs")
def jobs_create():
    d=request.get_json(silent=True) or {}
    jid=str(d.get("training_job_id") or "").strip()
    dv=str(d.get("dataset_version") or "").strip()
    if not jid or not dv:
        return jerr(400,"INVALID_TRAINING_JOB","training_job_id và dataset_version là bắt buộc.")
    c=db()
    if not c.execute("SELECT 1 FROM datasets WHERE dataset_version=?",(dv,)).fetchone():
        c.close(); return jerr(404,"DATASET_NOT_FOUND","dataset_version không tồn tại.")
    ts=now_iso()
    try:
        c.execute("""INSERT INTO training_jobs
          (training_job_id,dataset_version,status,model_version,created_at,started_at,completed_at,notes)
          VALUES(?,?,?,NULL,?,NULL,NULL,?)""",(jid,dv,str(d.get("status") or "queued"),ts,str(d.get("notes") or "")))
        c.commit()
    except sqlite3.IntegrityError:
        c.close(); return jerr(409,"TRAINING_JOB_EXISTS","training_job_id đã tồn tại.")
    c.close()
    return jsonify({"training_job_id":jid,"dataset_version":dv,"status":str(d.get("status") or "queued"),
                    "created_at":ts}),201

@app.get("/integration/v1/models")
def models_list():
    c=db(); rows=[dict(x) for x in c.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()]; c.close()
    return jsonify({"items":rows})

@app.post("/integration/v1/models")
def models_create():
    d=request.get_json(silent=True) or {}
    mv=str(d.get("model_version") or "").strip()
    jid=str(d.get("training_job_id") or "").strip()
    if not mv or not jid:
        return jerr(400,"INVALID_MODEL","model_version và training_job_id là bắt buộc.")
    c=db(); job=c.execute("SELECT * FROM training_jobs WHERE training_job_id=?",(jid,)).fetchone()
    if not job:
        c.close(); return jerr(404,"TRAINING_JOB_NOT_FOUND","training_job_id không tồn tại.")
    ts=now_iso()
    try:
        c.execute("""INSERT INTO models(model_version,training_job_id,dataset_version,status,production,created_at,notes)
                     VALUES(?,?,?,?,?,?,?)""",
                  (mv,jid,job["dataset_version"],str(d.get("status") or "testing"),
                   1 if d.get("production") else 0,ts,str(d.get("notes") or "")))
        c.execute("UPDATE training_jobs SET model_version=?,status='completed',completed_at=? WHERE training_job_id=?",
                  (mv,ts,jid))
        c.execute("UPDATE feedback SET training_job_id=? WHERE dataset_version=?",(jid,job["dataset_version"]))
        if d.get("production"):
            c.execute("UPDATE models SET production=0 WHERE model_version<>?",(mv,))
            c.execute("UPDATE models SET production=1,status='production' WHERE model_version=?",(mv,))
        c.commit()
    except sqlite3.IntegrityError:
        c.close(); return jerr(409,"MODEL_EXISTS","model_version đã tồn tại.")
    c.close()
    return jsonify({"model_version":mv,"training_job_id":jid,"dataset_version":job["dataset_version"],
                    "created_at":ts}),201

if __name__=="__main__":
    app.run(host=CFG["listen_host"],port=int(CFG["listen_port"]),threaded=True,debug=False)
