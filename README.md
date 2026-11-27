# FaceMotion: turn any photo into a realistic animation (free)

Upload a portrait and pick a motion (or record your own face with the webcam). You get back an MP4 of **the real face in the photo** moving: talking, smiling, blinking, nodding.
It's powered by [LivePortrait](https://github.com/KwaiVGI/LivePortrait) (open source), and everything is **100% free**.

Two ways to run it. The app is the same in both:

| | Speed | Needs |
|---|---|---|
| **A. Your PC (CPU)** | a few minutes per clip | nothing extra, works offline after setup |
| **B. Google Colab (free GPU)** | seconds per clip | a Google account; restart the notebook each session |

You can use both: run the app on your PC and switch **Engine ⚙** to Colab whenever you want speed.

**Deploying as a public website?** See **[DEPLOY.md](DEPLOY.md)**. Your server stays tiny (~50 MB) and the AI runs on a free Hugging Face Space.

---

## A. Run on your PC (CPU)

**Install once:** [Python 3.10](https://www.python.org/downloads/release/python-31011/), [Git](https://git-scm.com), and ffmpeg (`winget install Gyan.FFmpeg` on Windows, `brew install ffmpeg` on Mac).

**Windows**
```
setup_windows.bat      (one time, ~10 min, downloads ~3 GB)
run_windows.bat        (every time; opens http://127.0.0.1:5000)
```
**Mac / Linux**
```
./setup.sh
./run.sh
```

## B. Run on Google Colab (free GPU)
1. Go to https://colab.research.google.com, then **File → Upload notebook** and pick `colab/FaceMotion_Colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all** (~5 min the first time).
3. The last cell prints a URL like `https://xxxx.trycloudflare.com`. Either:
   - open it in your browser and use the app directly on the GPU, **or**
   - in your local app, click **Engine ⚙ → Google Colab**, paste the URL, then **Save & test**.

Keep the Colab tab open. Free sessions stop after a while, and the URL changes on every restart.

---

## Using it
1. **Photo:** a clear, front-facing face works best (JPG/PNG).
2. **Motion:** pick one of the built-in LivePortrait motion clips, **record your own face for 5 s**, or upload any video of a face.
3. **Animate:** watch progress, then **Download MP4**. There is also a side-by-side version.

## Troubleshooting
- **"Engine: not installed"**: run the setup script.
- **"weights missing"**: run `venv\Scripts\python download_weights.py` (Windows) or `venv/bin/python download_weights.py`.
- **"LivePortrait failed … no clear face"**: use a sharper, front-facing photo.
- Open **Technical log** on the job page to see LivePortrait's output.

## Files
```
app.py                  the app (website + LivePortrait runner + Colab connector)
templates/              UI pages
download_weights.py     downloads the free model weights
setup_*.bat / setup.sh  one-time install      run_*.bat / run.sh  start the app
colab/FaceMotion_Colab.ipynb   free-GPU version
hf_space/               free Hugging Face worker (upload this folder to a Space)
deploy/Dockerfile.web   tiny web-app image      requirements-web.txt  web-only deps
DEPLOY.md               server deployment guide
```
