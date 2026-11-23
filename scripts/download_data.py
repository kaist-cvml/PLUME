#!/usr/bin/env python
"""Fetch the PLUME dataset from the HuggingFace Hub.

The full 2016-2024 record is ~88 GB to download and ~196 GB once extracted, so
the default is to pull
only what you asked for. Everything is addressed by year, and the two trees
(CMAQ reanalysis, station observations) can be fetched independently.

Examples
--------
    # Everything the paper trains and evaluates on (2016-2024, 88 GB down / 196 GB on disk)
    python scripts/download_data.py --all

    # Just the evaluation years -- enough to reproduce every reported number
    python scripts/download_data.py --years 2023 2024

    # Only the observations for one year (0.4 GB download, 5 GB on disk)
    python scripts/download_data.py --years 2023 --tree obs

    # The trained checkpoints (158 MB) rather than the data
    python scripts/download_data.py --checkpoints

Each year arrives as one ``.tar.zst`` shard per tree and is extracted in place
into the layout the training code expects::

    data/cmaq_asia_1h_0p25/YYYY/MM/DD/NIER_27_01/...
    data/obs_asia_1h_0p25/YYYY/MM/DD/NIER_27_01/...

Re-running is safe: a year whose extracted directory already exists is skipped
unless ``--force`` is given, and the Hub download itself resumes.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ID = "2na-97/PLUME"
CKPT_REPO_ID = "2na-97/PLUME"
ALL_YEARS = [str(y) for y in range(2016, 2025)]
TREES = {
    "cmaq": ("cmaq_asia_1h_0p25", "CMAQ reanalysis (9.3 GB down, 17 GB on disk, per year)"),
    "obs": ("obs_asia_1h_0p25", "station observations (0.4 GB down, 5 GB on disk, per year)"),
}


def _have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def extract(shard: Path, dest: Path) -> None:
    """Extract a .tar.zst shard into dest, preferring the fast native path."""
    dest.mkdir(parents=True, exist_ok=True)
    if _have("zstd") and _have("tar"):
        subprocess.run(
            ["tar", "--use-compress-program=unzstd", "-xf", str(shard), "-C", str(dest)],
            check=True,
        )
        return
    try:
        import zstandard  # noqa: F401
    except ImportError:
        sys.exit(
            "Need either the `zstd` CLI (apt install zstd / conda install zstd) or "
            "`pip install zstandard` to unpack the shards."
        )
    import tarfile

    import zstandard as zstd

    with open(shard, "rb") as fh:
        with zstd.ZstdDecompressor().stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as tar:
                tar.extractall(dest)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Download the PLUME dataset from the HuggingFace Hub.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--years", nargs="+", default=None,
                    help=f"years to fetch (default 2023 2024); any of {' '.join(ALL_YEARS)}")
    ap.add_argument("--all", action="store_true", help="fetch every year, 2016-2024 (88 GB download, 196 GB on disk)")
    ap.add_argument("--tree", choices=["cmaq", "obs", "both"], default="both",
                    help="which tree to fetch (default both)")
    ap.add_argument("--checkpoints", action="store_true",
                    help="fetch the released checkpoints instead of the data")
    ap.add_argument("--dest", default="data", help="destination root (default data/)")
    ap.add_argument("--cache-dir", default=None, help="HuggingFace cache dir")
    ap.add_argument("--keep-archives", action="store_true",
                    help="keep the .tar.zst shards after extraction")
    ap.add_argument("--force", action="store_true", help="re-extract years already present")
    a = ap.parse_args()

    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError:
        sys.exit("pip install huggingface_hub")

    dest_root = Path(a.dest)

    if a.checkpoints:
        out = snapshot_download(repo_id=CKPT_REPO_ID, repo_type="dataset",
                                allow_patterns=["checkpoints/*"],
                                cache_dir=a.cache_dir, local_dir="checkpoints_hf")
        print(f"\ncheckpoints -> {out}/checkpoints")
        return

    years = ALL_YEARS if a.all else (a.years or ["2023", "2024"])
    bad = [y for y in years if y not in ALL_YEARS]
    if bad:
        sys.exit(f"unknown year(s) {bad}; available: {' '.join(ALL_YEARS)}")
    trees = ["cmaq", "obs"] if a.tree == "both" else [a.tree]

    print(f"repo   : {REPO_ID}")
    print(f"years  : {' '.join(years)}")
    print(f"trees  : {' '.join(trees)}")
    print(f"dest   : {dest_root.resolve()}\n")

    for tree in trees:
        subdir, desc = TREES[tree]
        for year in years:
            target = dest_root / subdir / year
            if target.exists() and not a.force:
                print(f"[skip]  {subdir}/{year} already extracted")
                continue
            remote = f"{subdir}/{year}.tar.zst"
            print(f"[get]   {remote}  ({desc})")
            shard = Path(hf_hub_download(repo_id=REPO_ID, repo_type="dataset",
                                         filename=remote, cache_dir=a.cache_dir))
            print(f"[unpack] -> {dest_root / subdir}")
            extract(shard, dest_root / subdir)
            if not a.keep_archives:
                # hf_hub_download returns a path in the cache's snapshots/ folder that is
                # usually a symlink (one or more hops) to the real file under blobs/;
                # unlinking only the first link would leave the archive on disk.
                chain = [shard]
                while chain[-1].is_symlink():
                    chain.append(chain[-1].parent / os.readlink(chain[-1]))
                for path in chain:
                    try:
                        path.unlink()
                    except OSError:
                        pass

    print("\nDone. Point training at it with:")
    print(f"  DATA_ROOT={dest_root} bash configs/train_plume.sh")


if __name__ == "__main__":
    main()
