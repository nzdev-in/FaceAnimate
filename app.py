"""
FaceMotion — turn any portrait photo into a realistic animation (LivePortrait).

The same app runs in two places:
  * on your PC   -> engine "local"  (CPU, free, offline, slower)
  * on Colab     -> engine "local"  there, with a free GPU (fast)
Your PC can also use engine "remote" = send jobs to the Colab copy via its public URL.

Server deployment (see DEPLOY.md):
  web app  : PUBLIC_MODE=1 REMOTE_WORKER=https://<worker> REMOTE_TOKEN=<secret>   (tiny, no AI installed)
  worker   : WORKER_TOKEN=<secret>   (Hugging Face Space / Colab / any box with LivePortrait)
"""
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import requests
from flask import Flask, abort, jsonify, make_response, render_template, request, send_from_directory

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
JOBS_DIR = DATA / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_FILE = DATA / "settings.json"

LP_DIR = Path(os.environ.get("LIVEPORTRAIT_DIR", BASE / "LivePortrait")).resolve()
LP_PYTHON = os.environ.get("LIVEPORTRAIT_PYTHON", sys.executable)
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "5000"))

ENV_ON = lambda k: os.environ.get(k, "").lower() in ("1", "true", "yes", "on")
PUBLIC_MODE = ENV_ON("PUBLIC_MODE")             # visitors can't change the engine
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")   # lets you change engine in public mode (?admin=TOKEN)
WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "")  # if set, this instance only accepts jobs carrying this token
KEEP_HOURS = float(os.environ.get("KEEP_HOURS", "24"))  # auto-delete finished jobs after N hours (0 = never)
MAX_QUEUE = int(os.environ.get("MAX_QUEUE", "20"))

IMG_EXT = {".jpg", ".jpeg", ".png"}
VID_EXT = {".mp4", ".webm", ".mov", ".mkv", ".avi"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024


# ----------------------------------------------------------------- settings
def load_settings():
    s = {"mode": "local", "remote_url": "", "remote_token": ""}
    try:
        s.update(json.loads(SETTINGS_FILE.read_text()))
    except Exception:
        pass
    if os.environ.get("REMOTE_WORKER"):  # environment always wins (server deployments)
        s.update(mode="remote", remote_url=os.environ["REMOTE_WORKER"].rstrip("/"))
    if os.environ.get("REMOTE_TOKEN"):
        s["remote_token"] = os.environ["REMOTE_TOKEN"]
    return s


def remote_headers(s=None):
    s = s or load_settings()
    return {"X-Worker-Token": s["remote_token"]} if s.get("remote_token") else {}


def save_settings(s):
    SETTINGS_FILE.write_text(json.dumps(s, indent=2))


# ------------------------------------------------------- LivePortrait probe
_probe = {"device": None, "help": None, "probing": False}
_probe_lock = threading.Lock()


def _run(cmd, timeout):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    return subprocess.run(cmd, cwd=LP_DIR, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout, env=env)


def probe():
    """Detect torch device and inference.py flags once (slow-ish, so cached)."""
    with _probe_lock:
        if _probe["device"] is not None or not (LP_DIR / "inference.py").exists():
            return _probe
        _probe["probing"] = True
    try:
        code = ("import torch;"
                "print('cuda' if torch.cuda.is_available() else "
                "('mps' if getattr(torch.backends,'mps',None) and torch.backends.mps.is_available() else 'cpu'))")
        r = _run([LP_PYTHON, "-c", code], 300)
        dev = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else "torch-missing"
        h = _run([LP_PYTHON, "inference.py", "-h"], 300)
        _probe["help"] = (h.stdout or "") + (h.stderr or "")
        # only cache when LivePortrait actually loads, so a fixed install is picked up without restart
        _probe["device"] = dev if h.returncode == 0 else None
        if h.returncode != 0 and dev != "torch-missing":
            _probe["broken"] = _probe["help"][-600:]
    except Exception as e:  # noqa
        _probe["device"] = "torch-missing"
        _probe["help"] = str(e)
    finally:
        _probe["probing"] = False
    return _probe


def lp_flag(name):
    """Return the CLI spelling of a flag supported by this LivePortrait version, or None."""
    h = _probe.get("help") or ""
    for cand in (f"--{name}", f"--{name.replace('_', '-')}"):
        if cand in h:
            return cand
    return None


def lp_status():
    found = (LP_DIR / "inference.py").exists()
    wdir = LP_DIR / "pretrained_weights" / "liveportrait"
    weights = wdir.exists() and any(wdir.rglob("*.pth"))
    return {
        "liveportrait_found": found,
        "weights_found": weights,
        "ffmpeg_found": shutil.which("ffmpeg") is not None,
        "device": _probe["device"] or ("checking" if found else None),
        "liveportrait_dir": str(LP_DIR),
    }


def local_drivings():
    d = LP_DIR / "assets" / "examples" / "driving"
    if not d.exists():
        return []
    files = sorted(d.iterdir(), key=lambda p: (len(p.stem), p.stem))
    mp4_stems = {f.stem for f in files if f.suffix.lower() == ".mp4"}
    out = []
    for f in files:
        ext = f.suffix.lower()
        if ext == ".mp4" or (ext == ".pkl" and f.stem not in mp4_stems):
            out.append({"name": f.name, "label": f"Motion {f.stem}",
                        "preview": f"/driving/{f.name}" if ext == ".mp4" else None})
    return out


# --------------------------------------------------------------------- jobs
JOBS = {}
Q = queue.Queue()
JOBS_LOCK = threading.Lock()


def job_dir(jid):
    return JOBS_DIR / jid


def save_job(job):
    (job_dir(job["id"]) / "job.json").write_text(json.dumps(job, indent=2))


def update(job, **kw):
    with JOBS_LOCK:
        job.update(kw)
        save_job(job)


def load_jobs():
    for d in JOBS_DIR.iterdir():
        try:
            j = json.loads((d / "job.json").read_text())
            if j["status"] in ("queued", "running"):
                j["status"], j["error"] = "error", "Interrupted because the app was restarted. Please try again."
                save_job(j)
            JOBS[j["id"]] = j
        except Exception:
            pass


def ffmpeg_to_mp4(src: Path, dst: Path):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed, so the recorded/uploaded motion video can't be converted.")
    r = subprocess.run(["ffmpeg", "-y", "-i", str(src), "-r", "25", "-an", "-pix_fmt", "yuv420p",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(dst)],
                       capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        raise RuntimeError("Could not convert motion video:\n" + r.stderr[-800:])


def run_local(job):
    jd = job_dir(job["id"])
    st = lp_status()
    if not st["liveportrait_found"]:
        raise RuntimeError(f"LivePortrait is not installed at {LP_DIR}. Run the setup script first.")
    if not st["weights_found"]:
        raise RuntimeError("LivePortrait model weights are missing. Run: python download_weights.py")
    probe()
    if _probe["device"] == "torch-missing":
        raise RuntimeError("PyTorch is not installed in this Python environment. Re-run the setup script.")

    src = jd / job["source"]
    if job.get("custom_driving"):
        drv = jd / job["custom_driving"]
        if drv.suffix.lower() != ".mp4":
            mp4 = jd / "driving_conv.mp4"
            ffmpeg_to_mp4(drv, mp4)
            drv = mp4
    else:
        drv = LP_DIR / "assets" / "examples" / "driving" / job["driving"]
        if not drv.exists():
            raise RuntimeError(f"Motion '{job['driving']}' not found.")

    out = jd / "out"
    out.mkdir(exist_ok=True)
    cmd = [LP_PYTHON, "inference.py", "-s", str(src), "-d", str(drv)]
    o = lp_flag("output_dir") or ("-o" if " -o " in (_probe["help"] or "") else None)
    scan = LP_DIR / "animations"
    if o:
        cmd += [o, str(out) + os.sep]
        scan = out
    if job.get("custom_driving") and lp_flag("flag_crop_driving_video"):
        cmd.append(lp_flag("flag_crop_driving_video"))
    if _probe["device"] == "cpu" and lp_flag("flag_force_cpu"):
        cmd.append(lp_flag("flag_force_cpu"))

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    start = time.time()
    log = ["$ " + " ".join(cmd[1:])]
    update(job, log="\n".join(log), device=_probe["device"])
    p = subprocess.Popen(cmd, cwd=LP_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", env=env)
    last = 0
    for line in p.stdout:
        line = line.rstrip()
        if line:
            log.append(line)
            log = log[-80:]
        if time.time() - last > 1:
            update(job, log="\n".join(log))
            last = time.time()
    rc = p.wait()
    update(job, log="\n".join(log))
    if rc != 0:
        text = "\n".join(log)
        miss = re.search(r"No module named '([^']+)'", text)
        if miss:
            raise RuntimeError(f"LivePortrait is missing the Python package '{miss.group(1).split('.')[0]}'. "
                               f"Re-run the install step (setup script / Colab install cell). Last log lines:\n"
                               + "\n".join(log[-8:]))
        hint = ("Most common cause: no clear face found in the photo." if re.search(r"face", text, re.I)
                else "See the log below.")
        raise RuntimeError(f"LivePortrait failed (exit code {rc}). {hint} Last log lines:\n" + "\n".join(log[-12:]))
    cands = [f for f in scan.glob("*.mp4") if f.stat().st_mtime >= start - 2]
    main = [f for f in cands if "_concat" not in f.stem] or cands
    if not main:
        raise RuntimeError("LivePortrait finished but no video was produced.\n" + "\n".join(log[-12:]))
    shutil.copy(max(main, key=lambda f: f.stat().st_mtime), jd / "result.mp4")
    concat = [f for f in cands if "_concat" in f.stem]
    if concat:
        shutil.copy(concat[0], jd / "compare.mp4")


# ------------------------------------------------- Gradio (Hugging Face) worker

_gr_clients = {}


def is_gradio(url):
    return bool(url) and ("hf.space" in url or "huggingface.co/spaces/" in url
                          or re.fullmatch(r"[\w.-]+/[\w.-]+", url) is not None)


def gr_client(url):
    """Cached gradio_client.Client for a Space URL or 'user/space' id."""
    if url not in _gr_clients:
        try:
            from gradio_client import Client
        except ImportError:
            raise RuntimeError("gradio_client is not installed. Run: pip install -r requirements-web.txt")
        src = url.split("huggingface.co/spaces/")[-1].strip("/") if "huggingface.co/spaces/" in url else url
        try:
            _gr_clients[url] = Client(src, hf_token=os.environ.get("HF_TOKEN") or None, verbose=False)
        except Exception as e:  # noqa
            raise RuntimeError(f"Could not connect to the Hugging Face worker ({e}). If the Space is sleeping "
                               f"it can take a minute to wake up. Try again.")
    return _gr_clients[url]


def gr_call(url, *args, api_name):
    try:
        return gr_client(url).predict(*args, api_name=api_name)
    except RuntimeError:
        raise
    except Exception as e:  # noqa
        _gr_clients.pop(url, None)
        raise RuntimeError(str(e) or e.__class__.__name__)


def gr_path(res):
    if isinstance(res, dict):
        res = res.get("video") or res.get("path") or res.get("value")
        if isinstance(res, dict):
            res = res.get("path")
    return res


def run_remote_gradio(job, url, token):
    from gradio_client import handle_file
    jd = job_dir(job["id"])
    img = handle_file(str(jd / job["source"]))
    vid = handle_file(str(jd / job["custom_driving"])) if job.get("custom_driving") else None
    update(job, log=f"Sending to Hugging Face worker: {url}")
    try:
        sub = gr_client(url).submit(img, job.get("driving") or "", vid, token, api_name="/animate")
        while not sub.done():
            time.sleep(2)
            try:
                st = sub.status()
                code = getattr(getattr(st, "code", None), "name", str(getattr(st, "code", "")))
                rank = getattr(st, "rank", None)
                update(job, log=f"[Hugging Face worker] {code}" + (f" (queue position {rank + 1})" if rank is not None and code == "IN_QUEUE" else ""))
            except Exception:  # noqa
                pass
        out = gr_path(sub.result())
    except RuntimeError:
        raise
    except Exception as e:  # noqa
        _gr_clients.pop(url, None)
        msg = str(e) or e.__class__.__name__
        if "token" in msg.lower():
            msg += " (REMOTE_TOKEN must equal the Space's WORKER_TOKEN)"
        raise RuntimeError("Hugging Face worker: " + msg)
    if not out or not Path(out).exists():
        raise RuntimeError("Hugging Face worker finished but returned no video.")
    shutil.copy(out, jd / "result.mp4")
    update(job, device="remote")


def run_remote(job):
    s = load_settings()
    url = s.get("remote_url", "").rstrip("/")
    if not url:
        raise RuntimeError("No worker URL set. Open Engine settings and paste the worker URL.")
    if is_gradio(url):
        return run_remote_gradio(job, url, s.get("remote_token", ""))
    jd = job_dir(job["id"])
    files = {"image": open(jd / job["source"], "rb")}
    if job.get("custom_driving"):
        files["driving_file"] = open(jd / job["custom_driving"], "rb")
    update(job, log=f"Sending to remote AI worker: {url}")
    unreachable = ("Could not reach the Colab worker. Is the notebook still running? "
                   "The URL changes every time you restart it.")
    try:
        r = requests.post(f"{url}/api/jobs", files=files, data={"driving": job.get("driving") or ""},
                          headers=remote_headers(), timeout=(20, 90))
    except requests.RequestException:
        raise RuntimeError(unreachable)
    finally:
        for f in files.values():
            f.close()
    try:
        rid = r.json()["id"]
    except Exception:
        try:
            msg = r.json().get("error")
        except Exception:
            msg = r.text[:300]
        if r.status_code == 401:
            msg = "wrong or missing worker token (REMOTE_TOKEN must equal the worker's WORKER_TOKEN)"
        raise RuntimeError(f"Worker refused the job ({r.status_code}): {msg}")
    # poll (async, so free tunnels' ~100 s request limit never matters)
    fails = 0
    while True:
        time.sleep(2)
        try:
            rj = requests.get(f"{url}/api/job/{rid}", headers=remote_headers(), timeout=20).json()
            fails = 0
        except Exception:
            fails += 1
            if fails > 15:
                raise RuntimeError(unreachable)
            continue
        update(job, log="[remote worker]\n" + (rj.get("log") or ""))
        if rj["status"] == "error":
            raise RuntimeError("Colab worker: " + (rj.get("error") or "failed"))
        if rj["status"] == "done":
            break
    for name, key in (("result.mp4", "result_url"), ("compare.mp4", "compare_url")):
        if rj.get(key):
            v = requests.get(url + rj[key], headers=remote_headers(), timeout=300)
            if v.ok:
                (jd / name).write_bytes(v.content)
    if not (jd / "result.mp4").exists():
        raise RuntimeError("Colab finished but the video could not be downloaded.")
    update(job, device="remote")


def worker_loop():
    while True:
        jid = Q.get()
        job = JOBS.get(jid)
        if not job:
            continue
        update(job, status="running", started=time.time())
        try:
            (run_remote if job["mode"] == "remote" else run_local)(job)
            update(job, status="done", finished=time.time())
        except Exception as e:  # noqa
            update(job, status="error", error=str(e), finished=time.time())


def create_job(image, driving_name, driving_file, mode, owner=None):
    if sum(1 for j in JOBS.values() if j["status"] in ("queued", "running")) >= MAX_QUEUE:
        raise ValueError("The server is busy right now. Please try again in a few minutes.")
    ext = Path(image.filename or "").suffix.lower()
    if ext not in IMG_EXT:
        raise ValueError("Please upload a JPG or PNG photo.")
    if not driving_file and not driving_name:
        raise ValueError("Please choose a motion.")
    jid = uuid.uuid4().hex[:12]
    jd = job_dir(jid)
    jd.mkdir(parents=True)
    image.save(jd / f"source{ext}")
    job = {"id": jid, "status": "queued", "created": time.time(), "mode": mode, "source": f"source{ext}",
           "driving": driving_name or None, "custom_driving": None, "error": None, "log": "", "device": None,
           "owner": owner}
    if driving_file:
        dext = Path(driving_file.filename or "rec.webm").suffix.lower() or ".webm"
        if dext not in VID_EXT:
            raise ValueError("Motion video must be MP4, WEBM or MOV.")
        driving_file.save(jd / f"driving{dext}")
        job["custom_driving"] = f"driving{dext}"
        job["driving"] = None
    JOBS[jid] = job
    save_job(job)
    Q.put(jid)
    return job


def cleanup_loop():
    while KEEP_HOURS > 0:
        cutoff = time.time() - KEEP_HOURS * 3600
        for jid, j in list(JOBS.items()):
            if j["status"] in ("done", "error") and (j.get("finished") or j["created"]) < cutoff:
                JOBS.pop(jid, None)
                shutil.rmtree(job_dir(jid), ignore_errors=True)
        time.sleep(1800)


def public_job(j):
    pos = 0
    if j["status"] == "queued":
        pos = sum(1 for x in JOBS.values() if x["status"] == "queued" and x["created"] < j["created"]) + 1
    now = time.time()
    return {**j, "queue_position": pos,
            "elapsed": round((j.get("finished") or now) - (j.get("started") or now), 1),
            "result_url": f"/files/{j['id']}/result.mp4" if j["status"] == "done" else None,
            "compare_url": f"/files/{j['id']}/compare.mp4" if (job_dir(j["id"]) / "compare.mp4").exists() else None,
            "source_url": f"/files/{j['id']}/{j['source']}"}


# ------------------------------------------------------------------- routes
OPEN_PATHS = ("/api/health", "/driving/")


@app.before_request
def worker_auth():
    """When WORKER_TOKEN is set, this instance is a private backend: only callers with the token may use it."""
    if not WORKER_TOKEN or request.path.startswith(OPEN_PATHS):
        return None
    tok = request.headers.get("X-Worker-Token") or request.args.get("token")
    if tok != WORKER_TOKEN:
        if request.path.startswith(("/api/", "/files/")):
            return jsonify({"error": "unauthorized"}), 401
        return ("<h2 style='font-family:sans-serif'>FaceMotion worker is running ✓</h2>"
                "<p style='font-family:sans-serif'>This is a private backend. Use it from your FaceMotion web app.</p>")


def client_id():
    return request.cookies.get("fm_uid") or ""


def is_admin():
    return bool(ADMIN_TOKEN) and (request.args.get("admin") == ADMIN_TOKEN or
                                  request.cookies.get("fm_admin") == ADMIN_TOKEN)


def can_configure():
    return not PUBLIC_MODE or is_admin()


@app.get("/")
def index():
    resp = make_response(render_template("index.html"))
    if not client_id():
        resp.set_cookie("fm_uid", uuid.uuid4().hex, max_age=3600 * 24 * 365, samesite="Lax")
    if ADMIN_TOKEN and request.args.get("admin") == ADMIN_TOKEN:
        resp.set_cookie("fm_admin", ADMIN_TOKEN, max_age=3600 * 24 * 30, samesite="Lax", httponly=True)
    return resp


@app.get("/job/<jid>")
def job_page(jid):
    if jid not in JOBS:
        abort(404)
    return render_template("job.html", jid=jid)


@app.get("/files/<jid>/<name>")
def files(jid, name):
    if jid not in JOBS:
        abort(404)
    return send_from_directory(job_dir(jid), name)


@app.get("/driving/<name>")
def driving_preview(name):
    return send_from_directory(LP_DIR / "assets" / "examples" / "driving", name)


@app.get("/rdriving/<name>")
def remote_driving_preview(name):
    s = load_settings()
    cache = DATA / "driving_cache"
    cache.mkdir(exist_ok=True)
    safe = Path(name).name
    if not (cache / safe).exists():
        if not is_gradio(s.get("remote_url", "")):
            abort(404)
        try:
            p = gr_path(gr_call(s["remote_url"], safe, s.get("remote_token", ""), api_name="/driving_file"))
            shutil.copy(p, cache / safe)
        except Exception:  # noqa
            abort(404)
    return send_from_directory(cache, safe)


@app.get("/api/health")
def api_health():
    threading.Thread(target=probe, daemon=True).start()
    s = load_settings()
    safe = {"mode": s["mode"], "remote_url": s["remote_url"] if can_configure() else ""}
    return jsonify({"ok": True, "app": "facemotion", "settings": safe, "can_configure": can_configure(),
                    **lp_status()})


@app.get("/api/drivings")
def api_drivings():
    s = load_settings()
    if s["mode"] == "remote" and request.args.get("local") != "1":
        url = s.get("remote_url", "").rstrip("/")
        if is_gradio(url):
            try:
                items = gr_call(url, s.get("remote_token", ""), api_name="/drivings")
                for it in items:
                    if it.get("preview"):
                        it["preview"] = f"/rdriving/{it['name']}"
                return jsonify({"items": items, "source": "remote"})
            except Exception as e:  # noqa
                return jsonify({"items": [], "source": "remote", "error": f"Can't reach the AI worker: {e}"})
        try:
            items = requests.get(f"{url}/api/drivings?local=1", headers=remote_headers(s), timeout=15).json()["items"]
            for it in items:
                if it.get("preview"):
                    it["preview"] = url + it["preview"]
            return jsonify({"items": items, "source": "remote"})
        except Exception as e:  # noqa
            return jsonify({"items": [], "source": "remote", "error": f"Can't reach Colab worker: {e}"})
    return jsonify({"items": local_drivings(), "source": "local"})


@app.post("/api/settings")
def api_settings():
    if not can_configure():
        return jsonify({"ok": False, "error": "Engine settings are locked on this server."}), 403
    if os.environ.get("REMOTE_WORKER"):
        return jsonify({"ok": False, "error": "Engine is fixed by the REMOTE_WORKER environment variable."}), 400
    s = load_settings()
    d = request.get_json(force=True)
    s["mode"] = "remote" if d.get("mode") == "remote" else "local"
    s["remote_url"] = (d.get("remote_url") or "").strip().rstrip("/")
    if "remote_token" in d:
        s["remote_token"] = (d.get("remote_token") or "").strip()
    save_settings(s)
    if s["mode"] == "remote" and is_gradio(s["remote_url"]):
        try:
            h = gr_call(s["remote_url"], api_name="/status")
            if h.get("error"):
                return jsonify({"ok": False, "error": "Worker setup failed: " + h["error"][-300:]})
            if not h.get("ready"):
                return jsonify({"ok": True, "remote": {"device": "starting: " + h.get("msg", "")}})
            return jsonify({"ok": True, "remote": h})
        except Exception as e:  # noqa
            return jsonify({"ok": False, "error": f"Saved, but couldn't reach that worker: {e}"})
    if s["mode"] == "remote":
        try:
            h = requests.get(f"{s['remote_url']}/api/health", headers=remote_headers(s), timeout=15).json()
            return jsonify({"ok": True, "remote": h})
        except Exception as e:  # noqa
            return jsonify({"ok": False, "error": f"Saved, but couldn't reach that URL: {e}"})
    return jsonify({"ok": True})


@app.post("/api/jobs")
def api_create():
    try:
        job = create_job(request.files.get("image"), request.form.get("driving"),
                         request.files.get("driving_file"), load_settings()["mode"], owner=client_id() or None)
    except (ValueError, AttributeError) as e:
        return jsonify({"error": str(e) or "Please upload a photo."}), 400
    return jsonify({"id": job["id"], "url": f"/job/{job['id']}"})


@app.get("/api/jobs")
def api_jobs():
    me = client_id()
    items = sorted((j for j in JOBS.values() if j.get("owner") and j.get("owner") == me),
                   key=lambda j: -j["created"])[:40]
    return jsonify({"items": [public_job(j) for j in items]})


@app.get("/api/job/<jid>")
def api_job(jid):
    j = JOBS.get(jid)
    if not j:
        abort(404)
    return jsonify(public_job(j))


@app.post("/api/job/<jid>/delete")
def api_delete(jid):
    j = JOBS.get(jid)
    if j and j["status"] not in ("running",) and (not PUBLIC_MODE or j.get("owner") == client_id()):
        JOBS.pop(jid, None)
        shutil.rmtree(job_dir(jid), ignore_errors=True)
    return jsonify({"ok": True})


@app.post("/api/animate")
def api_animate():
    """Synchronous endpoint used when another FaceMotion app sends work to this one (e.g. PC -> Colab)."""
    try:
        job = create_job(request.files.get("image"), request.form.get("driving"),
                         request.files.get("driving_file"), "local")
    except (ValueError, AttributeError) as e:
        return jsonify({"error": str(e)}), 400
    while job["status"] in ("queued", "running"):
        time.sleep(1)
    if job["status"] == "error":
        return jsonify({"error": job["error"]}), 500
    return send_from_directory(job_dir(job["id"]), "result.mp4", mimetype="video/mp4")


load_jobs()
threading.Thread(target=worker_loop, daemon=True).start()
threading.Thread(target=probe, daemon=True).start()
threading.Thread(target=cleanup_loop, daemon=True).start()

if __name__ == "__main__":
    print(f"\n  FaceMotion running at  http://{'127.0.0.1' if HOST in ('0.0.0.0', '127.0.0.1') else HOST}:{PORT}\n"
          f"  LivePortrait folder:   {LP_DIR}\n")
    app.run(host=HOST, port=PORT, threaded=True, debug=False)
