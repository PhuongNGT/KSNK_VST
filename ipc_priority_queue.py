"""Safe IPC-driven priority selector. Uses operator-verified mapping only.
Queue JSON file is managed separately; raw IPC unverified time is never assumed to be server time.
"""
import json,os,datetime,re
from pathlib import Path
QUEUE=Path(__file__).resolve().parent/'ipc_verified_priority.json'
def priority_candidate(cam,root,parse_dt,segment_minutes,ready,repair,quarantined,deferred,done_suffix):
    if not QUEUE.is_file():return None
    try: entries=json.loads(QUEUE.read_text(encoding='utf-8'))
    except Exception:return None
    if not isinstance(entries,list):return None
    now=datetime.datetime.now()
    for job in entries:
        if not isinstance(job,dict) or job.get('verified_wall_clock') is not True or job.get('camera_ai_id')!=str(cam):continue
        try:
            a=datetime.datetime.fromisoformat(job['start_at']);b=datetime.datetime.fromisoformat(job['end_at'])
            if a.tzinfo is not None:a=a.astimezone().replace(tzinfo=None)
            if b.tzinfo is not None:b=b.astimezone().replace(tzinfo=None)
            assert a<=b
        except Exception:continue
        d=a.date()-datetime.timedelta(days=1)
        while d<=b.date():
            folder=Path(root)/str(cam)/d.strftime('%Y%m%d')
            if folder.is_dir():
                for p in sorted(folder.glob('*.mp4')):
                    if not re.search(r'_seg(?:15|30|60)\.mp4$',p.name,re.I):continue
                    start=parse_dt(str(p))
                    if start is None:continue
                    end=start+datetime.timedelta(minutes=segment_minutes(str(p)))
                    if start>=b or end<=a or end>now:continue
                    if (p.with_name(p.name+str(done_suffix))).exists() or quarantined(cam,str(p)) or deferred(str(p)):continue
                    if ready(str(p)) and repair(str(p)):return str(p)
            d+=datetime.timedelta(days=1)
    return None
