"""Download LivePortrait's pretrained model weights (free, from Hugging Face) into LivePortrait/pretrained_weights."""
import os
import sys
from pathlib import Path

LP_DIR = Path(os.environ.get("LIVEPORTRAIT_DIR", Path(__file__).resolve().parent / "LivePortrait"))
target = LP_DIR / "pretrained_weights"

if not LP_DIR.exists():
    sys.exit(f"LivePortrait folder not found at {LP_DIR}. Run the setup script first.")

try:
    from huggingface_hub import snapshot_download
except ImportError:
    sys.exit("huggingface_hub is missing. Run:  pip install huggingface_hub")

print(f"Downloading LivePortrait weights to {target} (about 0.5 GB, one time only)...")
snapshot_download(
    repo_id="KwaiVGI/LivePortrait",
    local_dir=str(target),
    ignore_patterns=["*.git*", "README.md", "docs/*", "liveportrait_animals/*"],
)
ok = any((target / "liveportrait").rglob("*.pth"))
print("Weights ready." if ok else "Download finished but weights were not found - check the folder above.")
