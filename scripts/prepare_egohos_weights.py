"""Reuse a trusted Kaggle NB1 output or official archive before requesting Drive."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from real2sim_ego.stages.stage1_egohos import EgoHOSAdapter


URL = "https://drive.google.com/file/d/1DEJBeQ3cR1q7cjjzwDUIQVSoptT-y9U7/view?usp=drive_link"


def complete(folder):
    try:
        return all(p.stat().st_size > 0 for pair in EgoHOSAdapter.checkpoints(folder)
                   if pair for p in pair)
    except FileNotFoundError:
        return False


def locate(root):
    if complete(root):
        return root
    hits = [p for p in root.rglob("work_dirs") if p.is_dir() and complete(p)]
    if len(hits) != 1:
        raise ValueError(f"Expected one complete work_dirs in {root}, found {hits}. Set EGOHOS_CACHE.")
    return hits[0]


def prepare(mmseg, cache="", inputs=Path("/kaggle/input")):
    target = mmseg/"work_dirs"
    marker = mmseg/".nb1_checkpoint_source"
    if complete(target) and (not cache or (marker.is_file() and marker.read_text() == cache)):
        print("[NB1] Reusing", target)
        return
    if not cache:
        # Limit discovery to the previous NB1 output layout, not arbitrary .pth files.
        hits = [p for p in inputs.rglob("Real2Sim_Egocentric/third_party/EgoHOS/mmsegmentation/work_dirs")
                if complete(p)]
        if len(hits) > 1:
            raise ValueError(f"Multiple NB1 caches: {hits}. Set EGOHOS_CACHE.")
        if hits:
            cache = str(hits[0])
    with tempfile.TemporaryDirectory(dir=str(mmseg)) as tmp:
        tmp = Path(tmp)
        if cache:
            src = Path(cache)
            if not src.exists():
                raise FileNotFoundError(src)
        else:
            src = tmp/"work_dirs.zip"
            print("[NB1] No cache found. Downloading official EgoHOS weights...", flush=True)
            result = subprocess.run([str(Path(sys.executable).with_name("gdown")), "--fuzzy",
                                     URL, "-O", str(src)])
            if result.returncode:
                raise RuntimeError("Drive unavailable. Attach a trusted previous NB1 output containing "
                                   "work_dirs or set EGOHOS_CACHE to an official work_dirs.zip.")
        print("[NB1] Checkpoint source:", src)
        if src.is_file():
            with ZipFile(src) as archive:
                archive.extractall(tmp/"unpacked")
            ready = locate(tmp/"unpacked")
        else:
            folder = locate(src)
            if folder.resolve() == target.resolve():
                return
            ready = tmp/"ready"
            shutil.copytree(folder, ready)
        if not complete(ready):
            raise ValueError("Incomplete EgoHOS weights")
        if target.exists():
            backup = Path(tempfile.mkdtemp(prefix="previous-weights-", dir=str(mmseg)))/"work_dirs"
            target.rename(backup)
            print("[NB1] Preserved previous files at", backup)
        ready.rename(target)
        marker.write_text(cache)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), os.environ.get("EGOHOS_CACHE", "").strip())
