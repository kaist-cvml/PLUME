"""Grid, path and time helpers for the PLUME dataset layout.

The preprocessed archive is a date hierarchy::

    <root>/YYYY/MM/DD/NIER_27_01/<files>

with CMAQ and observation trees kept separate. Extracted from the research
tree so the public release stands alone.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np

# The OBS channel order is fixed by the preprocessing script.
OBS_SHORT_NAMES = ("pm2p5", "pm10", "so2", "no2", "o3", "co")
OBS_CHANNEL_INDEX = {name: idx for idx, name in enumerate(OBS_SHORT_NAMES)}

# south, west, north, east
DEFAULT_EAST_ASIA_BOX = (19.6, 104.8, 48.0, 159.6)
DEFAULT_GRID_NAME = "NIER_27_01"

# Stable Korean 19-region IDs; Chinese/other region names are appended at runtime.
KOREA_19_REGION_ORDER = [
    "KR_SEOUL", "KR_INCHEON", "KR_GYEONGGI_NORTH", "KR_GYEONGGI_SOUTH",
    "KR_GANGWON_YEONGSEO", "KR_GANGWON_YEONGDONG", "KR_DAEJEON", "KR_SEJONG",
    "KR_CHUNGNAM", "KR_CHUNGBUK", "KR_GWANGJU", "KR_JEONBUK", "KR_JEONNAM",
    "KR_BUSAN", "KR_DAEGU", "KR_ULSAN", "KR_GYEONGBUK", "KR_GYEONGNAM", "KR_JEJU",
]


def parse_datetime(value: str, *, end_of_day: bool = False) -> datetime:
    """Parse YYYY-MM-DD, YYYYMMDD, YYYY-MM-DDTHH, or YYYYMMDDHH."""
    text = str(value).strip()
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        base = datetime.strptime(text, "%Y-%m-%d")
        return base.replace(hour=23 if end_of_day else 0)
    if len(text) == 8 and text.isdigit():
        base = datetime.strptime(text, "%Y%m%d")
        return base.replace(hour=23 if end_of_day else 0)
    if len(text) == 13 and text[4] == "-" and text[7] == "-":
        return datetime.strptime(text, "%Y-%m-%dT%H")
    if len(text) == 10 and text.isdigit():
        return datetime.strptime(text, "%Y%m%d%H")
    if len(text) == 16 and text[4] == "-" and text[7] == "-":
        return datetime.strptime(text, "%Y-%m-%d %H:%M")
    raise ValueError(f"Cannot parse date/time: {value!r}")


def iter_hours(start: datetime, end: datetime, step_hours: int = 1) -> Iterable[datetime]:
    cur = start
    step = timedelta(hours=int(step_hours))
    while cur <= end:
        yield cur
        cur += step


def date8(ts: datetime) -> str:
    return ts.strftime("%Y%m%d")


def daily_dir(root: str | Path, ts: datetime, grid_name: str = DEFAULT_GRID_NAME) -> Path:
    d = date8(ts)
    return Path(root) / d[:4] / d[4:6] / d[6:8] / grid_name


def cmaq_daily_paths(root: str | Path, ts: datetime, grid_name: str = DEFAULT_GRID_NAME) -> Dict[str, Path]:
    d = date8(ts)
    base = daily_dir(root, ts, grid_name)
    return {
        "npz": base / f"{d}_x_cmaq_cams.npz",
        "aurora_surf_npy": base / f"{d}_x_aurora_surf.npy",
        "phys_npy": base / f"{d}_x_phys.npy",
        "meta": base / f"{d}_meta.json",
        "lat": base / "cams_lat.npy",
        "lon": base / "cams_lon.npy",
    }


def obs_daily_paths(root: str | Path, ts: datetime, grid_name: str = DEFAULT_GRID_NAME) -> Dict[str, Path]:
    d = date8(ts)
    base = daily_dir(root, ts, grid_name)
    return {
        "npz": base / f"{d}_y_obs_cams.npz",
        "meta": base / f"{d}_obs_meta.json",
        "station_csv": base / f"{d}_station_map.csv",
        "lat": base / "cams_lat.npy",
        "lon": base / "cams_lon.npy",
    }


def hour_index(ts: datetime) -> int:
    """Index into the daily T=25 arrays. We use each date's own 00-23 slots."""
    return int(ts.strftime("%H"))


def lon_box_mask(lat: np.ndarray, lon: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Return a boolean HxW mask for a [south, west, north, east] box."""
    south, west, north, east = [float(x) for x in box]
    lat1d = np.asarray(lat, dtype=np.float64)
    lon1d = np.asarray(lon, dtype=np.float64) % 360.0
    west = west % 360.0
    east = east % 360.0

    lat_ok = (lat1d >= south) & (lat1d <= north)
    if lat1d[0] > lat1d[-1]:
        # The expression above still works, but this comment documents that the
        # expected CAMS order is north-to-south.
        pass
    if west <= east:
        lon_ok = (lon1d >= west) & (lon1d <= east)
    else:
        lon_ok = (lon1d >= west) | (lon1d <= east)
    return np.outer(lat_ok, lon_ok)


