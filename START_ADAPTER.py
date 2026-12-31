from pathlib import Path
import importlib.util, subprocess, sys, os, socket, time, signal, shutil

BASE=Path(__file__).resolve().parent
os.chdir(BASE); sys.path.insert(0,str(BASE))
from adapter_token_admin import configure_security_first_run, start_local_admin_server
AI_FILE=BASE/"app_run.py"
REQ={"flask":"Flask>=3,<4","requests":"requests>=2.31,<3","waitress":"waitress>=3,<4"}


def ensure_packages():
    missing=[p for m,p in REQ.items() if importlib.util.find_spec(m) is None]
    if missing:
        subprocess.check_call([sys.executable,"-m","pip","install","--disable-pip-version-check",*missing])


def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1",port),timeout=0.8): return True
    except OSError: return False


def wait_port(port,seconds=180):
    end=time.time()+seconds
    while time.time()<end:
        if port_open(port): return True
        time.sleep(1)
    return False


def _windows_listening_pids(port):
    """Return PIDs that are LISTENING on TCP port (Windows netstat)."""
    pids=set()
    try:
        out=subprocess.check_output(["netstat","-ano","-p","tcp"], text=True, errors="ignore")
    except Exception:
        return []
    needle=f":{int(port)}"
    for raw in out.splitlines():
        line=raw.strip()
        if not line or "LISTENING" not in line.upper():
            continue
        parts=line.split()
        if len(parts) < 5:
            continue
        local=parts[1]
        if not local.endswith(needle):
            continue
        try:
            pids.add(int(parts[-1]))
        except Exception:
            pass
    return sorted(pids)


def kill_listening_port(port, wait_seconds=12):
    """Best-effort kill of any stale listener on the given port.

    This only terminates the process; it does NOT delete Adapter DB/token files.
    """
    if not port_open(port):
        return True
    print(f"[PORT] Port {port} đang LISTENING -> tự giải phóng port...")
    if os.name == "nt":
        pids=_windows_listening_pids(port)
        if not pids:
            print(f"[PORT] WARN: không xác định được PID đang giữ port {port}.")
            return False
        this_pid=os.getpid()
        for pid in pids:
            if pid == this_pid:
                continue
            try:
                print(f"[PORT] taskkill PID {pid} đang giữ :{port}")
                subprocess.run(["taskkill","/PID",str(pid),"/T","/F"],
                               check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="ignore")
            except Exception as e:
                print(f"[PORT] WARN: không kill được PID {pid}: {e}")
    else:
        # Linux/macOS fallback when available.
        for cmd in (["fuser","-k",f"{int(port)}/tcp"],):
            try:
                subprocess.run(cmd,check=False,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                break
            except Exception:
                pass

    end=time.time()+max(1,int(wait_seconds))
    while time.time()<end:
        if not port_open(port):
            print(f"[PORT] PASS: port {port} đã được giải phóng.")
            return True
        time.sleep(0.5)
    print(f"[PORT] FAIL: port {port} vẫn đang LISTENING sau khi kill.")
    return False


def start_ai():
    if port_open(5000):
        print("[AI] Port 5000 already listening.")
        print("[AI] LƯU Ý: app_run.py đang chạy sẽ KHÔNG tự nạp tab Token AI mới;")
        print("[AI] lần đầu áp dụng patch cần dừng app_run cũ rồi chạy lại launcher.")
        return None
    if not AI_FILE.exists(): raise FileNotFoundError("Không tìm thấy app_run.py")
    kw={"cwd":str(BASE)}
    if os.name=="nt": kw["creationflags"]=subprocess.CREATE_NEW_PROCESS_GROUP
    else: kw["start_new_session"]=True
    p=subprocess.Popen([sys.executable,str(AI_FILE)],**kw)
    if not wait_port(5000):
        p.terminate(); raise RuntimeError("AI chưa mở port 5000 sau 180 giây.")
    return p


def stop_child(p):
    if not p or p.poll() is not None: return
    try: p.terminate()
    except Exception: pass


def main():
    ensure_packages()
    # V10: one-click first setup. Bootstrap user defaults to admin and the
    # bootstrap password is requested once (hidden) then stored in a protected
    # local secret file. No more manual SET commands on every start.
    _security_info=configure_security_first_run(BASE)
    os.environ.setdefault("AI_ADAPTER_BACKEND_URL","http://127.0.0.1:5000")

    # V11: one-click recovery. If an old/stale Adapter still owns :5002,
    # terminate that listener first, then continue. This does NOT touch DB/token state.
    if port_open(5002):
        if not kill_listening_port(5002):
            raise RuntimeError(
                "Không thể tự giải phóng port 5002. Hãy chạy launcher bằng quyền Administrator "
                "hoặc kiểm tra process đang giữ port bằng: netstat -ano | findstr :5002"
            )

    # Local Token Admin bridge also uses a fixed localhost port. Clear a stale
    # listener so the new bridge cannot silently fail to bind.
    _admin_port=int(_security_info.get("local_admin_port") or 5003)
    if port_open(_admin_port):
        if not kill_listening_port(_admin_port):
            raise RuntimeError(
                f"Không thể tự giải phóng local Token Admin port {_admin_port}. "
                f"Kiểm tra: netstat -ano | findstr :{_admin_port}"
            )

    if not shutil.which("ffprobe"):
        print("[MEDIA] WARN: ffprobe chưa có; Adapter chỉ có thể dùng OpenCV fallback nếu cv2 đã cài.")
    if not shutil.which("ffmpeg"):
        print("[ARCHIVE] WARN: ffmpeg chưa có; evidence clip theo IN/OUT sẽ không thể archive thành công.")

    # Passwords are intentionally not embedded in source.
    # AI_ADAPTER_AI_PASSWORD may be supplied through ENV or .adapter_secrets.json.
    # AI_ADAPTER_BOOTSTRAP_PASSWORD must be supplied through ENV or
    # AI_ADAPTER_BOOTSTRAP_PASSWORD_FILE before a new IPC backend/deployment bootstraps.
    if not (os.environ.get("AI_ADAPTER_BOOTSTRAP_PASSWORD") or os.environ.get("AI_ADAPTER_BOOTSTRAP_PASSWORD_FILE")):
        print("[SECURITY] Chưa cấu hình AI_ADAPTER_BOOTSTRAP_PASSWORD hoặc *_FILE.")
        print("[SECURITY] Adapter vẫn có thể chạy cho client đã đăng ký; client mới sẽ không bootstrap được.")

    child=None
    local_admin_server=None
    try:
        child=start_ai()
        import integration_adapter_auto as a
        a.core.start_v124_background_services(wait_initial=False,timeout=30)
        try:
            _lap=int(_security_info.get("local_admin_port") or 5003)
            local_admin_server=start_local_admin_server(a, BASE, port=_lap)
            if wait_port(_lap, seconds=5):
                print(f"[TOKEN ADMIN] PASS: local bridge :{_lap} ONLINE")
            else:
                raise RuntimeError(f"local bridge :{_lap} không LISTEN sau 5 giây")
        except Exception as e:
            print("[TOKEN ADMIN] ERROR: không mở được local bridge:",e)
        from waitress import serve
        print("="*72)
        print(" KSNK CONNECT 1.2.4-r7 IPC SERVICE CLIENT")
        print(" AI       :",os.environ.get("AI_ADAPTER_BACKEND_URL"))
        print(" Adapter  : port",a.core.CFG.get("listen_port",5002))
        print(" Bootstrap user:",os.environ.get("AI_ADAPTER_BOOTSTRAP_USER","admin"))
        print(" Bootstrap secret:","CONFIGURED" if _security_info.get("bootstrap_configured") else "NOT CONFIGURED")
        print(" Token    : auto-generated + auto-sync every 7 days")
        print(" Token UI : app_run Admin -> 🔐 Token AI")
        print(" Scopes   : sessions:read, media:read, feedback:write")
        print(" Transport:",a.TRANSPORT_MODE)
        print(" Service  :",a.core.VERSION)
        print(" Build    :",a.core.ADAPTER_BUILD_ID)
        print(" Security :",a.SECURITY_LAYER_VERSION)
        print("="*72)
        serve(a.app,host=str(a.core.CFG.get("listen_host","0.0.0.0")),
              port=int(a.core.CFG.get("listen_port",5002)),threads=16)
    except KeyboardInterrupt:
        pass
    finally:
        if local_admin_server is not None:
            try: local_admin_server.shutdown()
            except Exception: pass
        stop_child(child)


if __name__=="__main__": main()
