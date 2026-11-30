"""Download everything that is not in the repo: CAVE data, MST++ code, pretrained weights.

    python scripts/setup_assets.py
"""
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAVE_URL = "https://www.cs.columbia.edu/CAVE/databases/multispectral/zip/complete_ms_data.zip"
MST_REPO = "https://github.com/caiyuanhao1998/MST-plus-plus.git"
HF = "https://huggingface.co/CaiYuanhao/MST_pp/resolve/main/{}.pth"


def fetch(url, dst: Path):
    if dst.exists():
        print("exists:", dst)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", url)
    urllib.request.urlretrieve(url, dst)


zip_path = ROOT / "data" / "raw" / "complete_ms_data.zip"
fetch(CAVE_URL, zip_path)
cave = ROOT / "data" / "raw" / "cave"
if not cave.exists():
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(cave)

mst = ROOT / "third_party" / "MST-plus-plus"
if not mst.exists():
    subprocess.run(["git", "clone", "--depth", "1", MST_REPO, str(mst)], check=True)

fetch(HF.format("mst_plus_plus"), ROOT / "models" / "pretrained" / "mst_plus_plus.pth")
print("done. next: python scripts/prepare_cave.py")
