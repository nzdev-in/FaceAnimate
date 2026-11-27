# Deploy FaceMotion on a server (free, no 3 GB on your server)

```
 visitors ──► WEB APP (your server, ~50 MB)  ──token──►  AI WORKER (free Hugging Face Space, holds the 3 GB)
              Flask + gunicorn, no AI                      LivePortrait on CPU
```
Your server only runs the small website. The heavy AI runs on Hugging Face's free hardware.

---

## Step 1: Create the AI worker on Hugging Face (free, about 20 min, mostly build time)

1. Sign up at https://huggingface.co.
2. Go to **New → Space**. Name it `facemotion-worker`, choose **Docker → Blank** and the **CPU basic (free)** hardware. Set it to **Public**; the token keeps it private.
3. Upload **everything inside the `hf_space/` folder** (Dockerfile, README.md, app.py, download_weights.py, templates/) using **Files → Add file → Upload files**.
4. Go to **Settings → Variables and secrets → New secret**: name `WORKER_TOKEN`, value = a long random password. Write it down.
5. Wait for the build (about 10 to 20 min). When the Space shows "FaceMotion worker is running ✓", it's ready.
   Your worker URL is `https://<your-username>-facemotion-worker.hf.space`.

> Free CPU speed: roughly a few minutes per clip. A free Space sleeps after about 48 h without use and wakes on the next request (the first request after sleeping is slow).
> Need speed for a demo? Run the Colab notebook and point `REMOTE_WORKER` at its URL instead. You can switch back any time.

## Step 2: Deploy the web app on any server

The web app needs only 3 small packages: `flask`, `requests`, `gunicorn` (see `requirements-web.txt`).

### Option A: any Linux server / VPS
```bash
git clone <your repo> facemotion && cd facemotion     # or upload the folder
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-web.txt

export PUBLIC_MODE=1
export REMOTE_WORKER=https://<your-username>-facemotion-worker.hf.space
export REMOTE_TOKEN=<the same WORKER_TOKEN>
gunicorn -w 1 --threads 16 --timeout 300 -b 0.0.0.0:8000 app:app
```
Put Nginx (or Caddy) in front for HTTPS. HTTPS is needed so "Record my face" can use the camera.

### Option B: Docker (any host)
```bash
docker build -f deploy/Dockerfile.web -t facemotion-web .
docker run -d -p 8000:8000 \
  -e REMOTE_WORKER=https://<your-username>-facemotion-worker.hf.space \
  -e REMOTE_TOKEN=<token> facemotion-web
```

### Option C: Render / Railway (free/cheap, HTTPS included)
- New **Web Service** from your repo
- Build command: `pip install -r requirements-web.txt`
- Start command: `gunicorn -w 1 --threads 16 --timeout 300 -b 0.0.0.0:$PORT app:app`
- Environment: `PUBLIC_MODE=1`, `REMOTE_WORKER=…`, `REMOTE_TOKEN=…`

**Keep `-w 1`** (one gunicorn worker). Jobs are tracked in memory; use threads, not processes.

---

## Settings (environment variables)

| Variable | Where | What |
|---|---|---|
| `PUBLIC_MODE=1` | web | Visitors can't open engine settings |
| `REMOTE_WORKER` | web | Worker URL (fixes the engine) |
| `REMOTE_TOKEN` | web | Must equal the worker's `WORKER_TOKEN` |
| `WORKER_TOKEN` | worker | Only callers with this token can use the worker |
| `KEEP_HOURS` | both | Auto-delete finished animations after N hours (default 24, 0 = never) |
| `MAX_QUEUE` | both | Max waiting jobs before "server busy" (default 20) |
| `ADMIN_TOKEN` | web | Open `/?admin=<token>` to unlock settings in public mode (only when `REMOTE_WORKER` isn't set) |

Each visitor sees only their own animations (browser cookie). Videos are deleted automatically after `KEEP_HOURS`.

## Check it works
1. Open the worker URL. It should show "FaceMotion worker is running ✓".
2. Open your web app. The top-right should say **AI engine online**, and the motions should load.
3. Animate a photo. If it fails, the job page shows the reason; "wrong or missing worker token" means `REMOTE_TOKEN` ≠ `WORKER_TOKEN`.
