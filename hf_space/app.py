"""
FaceMotion worker for a FREE Hugging Face Gradio Space (CPU basic).

On first start it downloads LivePortrait + its packages (into a separate venv so Gradio is never
disturbed) and the model weights, then serves:
  * a simple UI on the Space page
  * API endpoints used by the FaceMotion web app:  /animate  /drivings  /driving_file  /status
"""
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

BASE = Path(__file__).resolve().parent
LP = BASE / "LivePortrait"
VENV = BASE / "lpenv"
VPY = VENV / "bin" / "python"
os.environ["LIVEPORTRAIT_DIR"] = str(LP)
os.environ["LIVEPORTRAIT_PYTHON"] = str(VPY)
os.environ.setdefault("KEEP_HOURS", "2")

import gradio as gr  # noqa: E402
import facemotion_app as fm  # noqa: E402  (reuses the exact same LivePortrait runner as the web app)

TOKEN = os.environ.get("WORKER_TOKEN", "")
STATE = {"ready": False, "msg": "Starting…", "error": None, "started": time.time()}
SKIP = re.compile(r"^\s*(torch|torchvision|torchaudio|gradio|onnxruntime-gpu|onnxruntime)\b", re.I)


def sh(cmd, env=None):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")


def read_reqs(path: Path, seen=None):
    seen = seen or set()
    if path in seen or not path.exists():
        return []
    seen.add(path)
    out = []
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("-r"):
            out += read_reqs(path.parent / line[2:].strip(), seen)
        elif not line.startswith("-") and not SKIP.match(line):
            out.append(line)
    return out


def setup():
    try:
        if not (LP / "inference.py").exists():
            STATE["msg"] = "Downloading LivePortrait code…"
            sh(["git", "clone", "--depth", "1", "https://github.com/KwaiVGI/LivePortrait", LP])
        if not VPY.exists() or not (VENV / ".ok").exists():
            STATE["msg"] = "Installing LivePortrait packages (first start only, ~3-5 min)…"
            sh([sys.executable, "-m", "venv", "--system-site-packages", VENV])
            req = LP / "requirements_base.txt"
            if not req.exists():
                req = LP / "requirements.txt"
            reqs = read_reqs(req)
            (BASE / "lp_reqs.txt").write_text("\n".join(reqs))
            sh([VPY, "-m", "pip", "install", "-q", "--no-cache-dir", "-r", BASE / "lp_reqs.txt", "onnxruntime"])
            (VENV / ".ok").write_text("ok")
        wdir = LP / "pretrained_weights" / "liveportrait"
        if not (wdir.exists() and any(wdir.rglob("*.pth"))):
            STATE["msg"] = "Downloading model weights (~0.5 GB)…"
            sh([sys.executable, BASE / "download_weights.py"], env={**os.environ, "LIVEPORTRAIT_DIR": str(LP)})
        STATE["msg"] = "Checking engine…"
        fm.probe()
        STATE.update(ready=True, msg=f"Ready ({fm._probe['device']})")
    except Exception as e:  # noqa
        STATE.update(error=str(e), msg="Setup failed")


threading.Thread(target=setup, daemon=True).start()
RUN_LOCK = threading.Lock()


def check(token):
    if TOKEN and (token or "") != TOKEN:
        raise gr.Error("Invalid worker token.")


def wait_ready():
    if STATE["error"]:
        raise gr.Error("Worker setup failed: " + STATE["error"][-600:])
    if not STATE["ready"]:
        raise gr.Error("Worker is still starting: " + STATE["msg"] + " Please try again in a minute.")


def _path(f):
    """Gradio may hand us a str path or a file-like / dict depending on version."""
    if f is None or f == "":
        return None
    if isinstance(f, dict):
        return f.get("path") or f.get("name")
    return getattr(f, "name", f)


def animate(image, driving, driving_video, token):
    check(token)
    wait_ready()
    img = _path(image)
    vid = _path(driving_video)
    if not img:
        raise gr.Error("Please upload a photo.")
    if not vid and not driving:
        raise gr.Error("Please choose a motion.")
    jid = uuid.uuid4().hex[:12]
    jd = fm.job_dir(jid)
    jd.mkdir(parents=True)
    ext = Path(img).suffix.lower()
    if ext in (".jpg", ".jpeg", ".png"):
        shutil.copy(img, jd / f"source{ext}")
    else:  # webp, etc. -> png
        from PIL import Image
        ext = ".png"
        Image.open(img).convert("RGB").save(jd / "source.png")
    job = {"id": jid, "status": "running", "created": time.time(), "started": time.time(), "mode": "local",
           "source": f"source{ext}", "driving": None, "custom_driving": None, "error": None, "log": "",
           "device": None, "owner": None}
    if vid:
        dext = Path(vid).suffix.lower() or ".mp4"
        shutil.copy(vid, jd / f"driving{dext}")
        job["custom_driving"] = f"driving{dext}"
    else:
        if driving not in {d["name"] for d in fm.local_drivings()}:
            raise gr.Error(f"Unknown motion '{driving}'.")
        job["driving"] = driving
    fm.JOBS[jid] = job
    fm.save_job(job)
    try:
        with RUN_LOCK:  # one animation at a time on the free CPU
            fm.run_local(job)
    except Exception as e:  # noqa
        fm.update(job, status="error", error=str(e), finished=time.time())
        m = str(e)
        raise gr.Error(m if len(m) < 900 else m[:350] + "\n…\n" + m[-500:])
    fm.update(job, status="done", finished=time.time())
    return str(jd / "result.mp4")


def drivings(token):
    check(token)
    wait_ready()
    return fm.local_drivings()


def driving_file(name, token):
    check(token)
    wait_ready()
    if name not in {d["name"] for d in fm.local_drivings()}:
        raise gr.Error("Unknown motion.")
    return str(LP / "assets" / "examples" / "driving" / name)


def status():
    return {"app": "facemotion-gradio", "ready": STATE["ready"], "msg": STATE["msg"], "error": STATE["error"],
            "device": fm._probe.get("device"), "token_required": bool(TOKEN)}


def ui_choices():
    try:
        names = [d["name"] for d in fm.local_drivings()]
    except Exception:  # noqa
        names = []
    return gr.update(choices=names, value=names[0] if names else None)


with gr.Blocks(title="FaceMotion Worker") as demo:
    gr.Markdown("# 🎭 FaceMotion worker\nUpload a portrait, pick a motion, get an animated video (LivePortrait, CPU).")
    stat = gr.Markdown()
    with gr.Row():
        with gr.Column():
            u_img = gr.Image(type="filepath", label="Photo", format="png")
            u_drv = gr.Dropdown(label="Motion", choices=[], allow_custom_value=True)
            u_refresh = gr.Button("↻ Refresh motions", size="sm")
            u_vid = gr.Video(label="…or your own motion video (optional)")
            u_tok = gr.Textbox(label="Worker token", type="password", visible=bool(TOKEN))
            u_go = gr.Button("Animate", variant="primary")
        with gr.Column():
            u_out = gr.Video(label="Result")
    u_go.click(animate, [u_img, u_drv, u_vid, u_tok], u_out, api_name=False)
    u_refresh.click(ui_choices, None, u_drv, api_name=False)

    # ---- API endpoints for the FaceMotion web app (hidden, raw files, no conversions)
    with gr.Row(visible=False):
        a_img, a_vid = gr.File(), gr.File()
        a_drv, a_tok, a_name = gr.Textbox(), gr.Textbox(), gr.Textbox()
        a_out, a_file, a_json, a_stat = gr.File(), gr.File(), gr.JSON(), gr.JSON()
        b1, b2, b3, b4 = gr.Button(), gr.Button(), gr.Button(), gr.Button()
    b1.click(animate, [a_img, a_drv, a_vid, a_tok], a_out, api_name="animate")
    b2.click(drivings, [a_tok], a_json, api_name="drivings")
    b3.click(driving_file, [a_name, a_tok], a_file, api_name="driving_file")
    b4.click(status, None, a_stat, api_name="status")

    def on_load():
        s = status()
        txt = f"**Status:** {s['msg']}" + (f"\n\n```\n{s['error'][-800:]}\n```" if s["error"] else "")
        return txt, ui_choices()
    demo.load(on_load, None, [stat, u_drv], api_name=False)

demo.queue(default_concurrency_limit=1, max_size=20)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", allowed_paths=[str(BASE)])
