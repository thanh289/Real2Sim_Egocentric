"""Run Stage 3 over the Kaggle input mounts, one worker on each T4."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from real2sim_ego.batch import merge
from real2sim_ego.utils.video import list_videos


def resolve_inputs(root, video_dir=None, stage2_dir=None):
    def candidates(value, name):
        if value:
            return [Path(value)]
        return sorted(p for p in root.rglob(name) if p.is_dir())

    pairs = []
    for folder in candidates(video_dir, "target_clips"):
        videos = list_videos(folder)
        names = {p.stem for p in videos}
        if len(names) != len(videos):
            raise ValueError(f"Duplicate clip names under {folder}")
        for stage2 in candidates(stage2_dir, "stage2"):
            matches = names.intersection(p.stem for p in stage2.glob("*.npz"))
            if matches:
                pairs.append((folder, stage2, videos, len(matches)))
    if len(pairs) != 1:
        options = [(str(v), str(s), count) for v,s,_,count in pairs]
        raise ValueError("Expected one matching target_clips / stage2 pair. "
                         f"Found {options}. Set --video_dir and --stage2_dir explicitly.")
    return pairs[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--video_dir", type=Path)
    parser.add_argument("--stage2_dir", type=Path)
    parser.add_argument("--out_dir", type=Path, default=Path("/kaggle/working/stage3"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    folder, stage2, videos, matched = resolve_inputs(args.input_root, args.video_dir, args.stage2_dir)
    print(f"[NB3] {folder} ({len(videos)} clips) | {stage2} ({matched} matching NPZ)", flush=True)
    base = [sys.executable, "-u", "-m", "real2sim_ego.stages.stage3_hand_4d",
            "--video_dir", str(folder), "--stage2_dir", str(stage2),
            "--out_dir", str(args.out_dir), "--backend", "hawor",
            "--device", "cuda:0", "--num_shards", "2"]
    if args.overwrite:
        base.append("--overwrite")
    workers = []
    try:
        for gpu in ("0", "1"):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            workers.append(subprocess.Popen(base+["--shard_id", gpu], env=env))
        codes = [p.wait() for p in workers]
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
                p.wait()
    if any(codes):
        print(f"[NB3] Shard exit codes {codes}. See individual shard reports.", flush=True)
    merge(args.out_dir, 3, 2)
    report = json.loads((args.out_dir/"stage3_report.json").read_text(encoding="utf8"))
    if any(codes) or [r["video"] for r in report["clips"]] != sorted(v.name for v in videos):
        raise RuntimeError("Incomplete Stage 3 batch. Inspect shard logs before proceeding.")
    if not any(r["status"] in ("OK","RESUMED") for r in report["clips"]):
        raise RuntimeError("No usable hand tracks. Inspect stage3_report.json.")


if __name__ == "__main__":
    main()
