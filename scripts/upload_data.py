#!/usr/bin/env python
"""Pack the PLUME dataset into per-year shards and push them to the Hub.

This is the producer side of ``download_data.py`` and is kept in the repo so the
archive on the Hub is reproducible from the raw trees.

One shard per (tree, year) is built with ``tar --zstd``, uploaded, and then
deleted, so peak extra disk use is one shard (~14 GB) rather than the whole
compressed archive. Anything already present on the Hub is skipped, which makes
the whole run resumable: re-invoke after an interruption and it continues.

    export HF_TOKEN=...
    python scripts/upload_data.py --repo-id 2na-97/PLUME --src /path/to/data
    python scripts/upload_data.py --years 2023 2024          # a subset
    python scripts/upload_data.py --checkpoints-from runs/checkpoints
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ALL_YEARS = [str(y) for y in range(2016, 2025)]
TREES = {"cmaq": "cmaq_asia_1h_0p25", "obs": "obs_asia_1h_0p25"}


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def build_shard(src_root: Path, subdir: str, year: str, out: Path, threads: int, level: int) -> Path:
    """tar + zstd one year of one tree. Paths inside the archive are YYYY/MM/DD/..."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"  [shard] reusing {out.name} ({human(out.stat().st_size)})")
        return out
    year_dir = src_root / subdir / year
    if not year_dir.is_dir():
        raise FileNotFoundError(year_dir)
    t0 = time.time()
    subprocess.run(
        ["tar", f"--use-compress-program=zstd -{level} -T{threads}",
         "-cf", str(out), "-C", str(src_root / subdir), year],
        check=True,
    )
    dt = time.time() - t0
    print(f"  [shard] {out.name}  {human(out.stat().st_size)}  in {dt/60:.1f} min")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default="2na-97/PLUME")
    ap.add_argument("--src", default="data", help="root holding the two trees")
    ap.add_argument("--staging", default=".upload_staging", help="where shards are built")
    ap.add_argument("--years", nargs="+", default=ALL_YEARS)
    ap.add_argument("--tree", choices=["cmaq", "obs", "both"], default="both")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--level", type=int, default=3,
                    help="zstd level; the data is dense float32 so >3 buys almost nothing")
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--checkpoints-from", default=None,
                    help="upload best_composite.pth from the run dirs under this path")
    ap.add_argument("--checkpoint-glob", default="*_fcV1_denseunc0.1_bs12_s2026070[2-5]",
                    help="which run dirs to publish; the default is the deployed PLUME "
                         "configuration at the four seeds the paper reports. A research "
                         "tree holds many ablation runs, so do not widen this to '*' "
                         "unless you intend to publish all of them.")
    ap.add_argument("--checkpoint-name", default="plume_s{seed}",
                    help="remote directory name; {seed} is the trailing sNNNNNNNN token")
    a = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("set HF_TOKEN")
    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("pip install huggingface_hub")
    if not shutil.which("zstd"):
        sys.exit("need the zstd CLI")

    api = HfApi(token=token)
    api.create_repo(repo_id=a.repo_id, repo_type="dataset", private=False, exist_ok=True)
    existing = set(api.list_repo_files(repo_id=a.repo_id, repo_type="dataset"))
    print(f"repo {a.repo_id}: {len(existing)} files already present\n")

    src_root = Path(a.src).resolve()
    staging = Path(a.staging).resolve()
    trees = ["cmaq", "obs"] if a.tree == "both" else [a.tree]

    if a.checkpoints_from:
        runs = sorted(Path(a.checkpoints_from).glob(f"{a.checkpoint_glob}/best_composite.pth"))
        if not runs:
            sys.exit(f"no run matched {a.checkpoint_glob}/best_composite.pth "
                     f"under {a.checkpoints_from}")
        total = sum(r.stat().st_size for r in runs)
        print(f"publishing {len(runs)} checkpoint(s), {human(total)} "
              f"(pattern {a.checkpoint_glob!r})")
        for run in runs:
            seed = run.parent.name.rsplit("_s", 1)[-1]
            remote = f"checkpoints/{a.checkpoint_name.format(seed=seed)}/best_composite.pth"
            if remote in existing:
                print(f"[skip] {remote}")
                continue
            print(f"[put]  {remote} ({human(run.stat().st_size)})  <- {run.parent.name}")
            api.upload_file(path_or_fileobj=str(run), path_in_repo=remote,
                            repo_id=a.repo_id, repo_type="dataset")
        return

    for tree in trees:
        subdir = TREES[tree]
        for year in a.years:
            remote = f"{subdir}/{year}.tar.zst"
            if remote in existing:
                print(f"[skip] {remote} already on the Hub")
                continue
            print(f"[pack] {subdir}/{year}")
            shard = build_shard(src_root, subdir, year,
                                staging / f"{subdir}_{year}.tar.zst", a.threads, a.level)
            print(f"[put]  {remote} ({human(shard.stat().st_size)})")
            t0 = time.time()
            api.upload_file(path_or_fileobj=str(shard), path_in_repo=remote,
                            repo_id=a.repo_id, repo_type="dataset",
                            commit_message=f"Add {remote}")
            dt = time.time() - t0
            rate = shard.stat().st_size / max(dt, 1e-6)
            print(f"[done] {remote} in {dt/60:.1f} min ({human(rate)}/s)")
            if not a.keep_shards:
                shard.unlink(missing_ok=True)

    print("\nAll requested shards are on the Hub.")


if __name__ == "__main__":
    main()
