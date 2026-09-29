"""CMAQ speciated-concentration channel order.

The preprocessed CMAQ archive stores a [T, 24, H, W] concentration stack whose
channel order is fixed by the preprocessing script. PLUME reads 12 of these as
the speciated aerosol/gas conditioning input (see ``data/dataset.py``).
"""
from __future__ import annotations

CMAQ_CONC_ORDER = [
    "SO4_25", "NH4_25", "NO3_25", "ORG_25", "EC_25", "MISC_25",
    "PM2P5", "tcso2", "tcco", "tcno2", "O3", "NO", "NOx",
    "SO4_10", "NH4_10", "NO3_10", "ORG_10", "EC_10", "MISC_10",
    "PM10", "ISOPRENE", "OLES", "AROS", "ALKS",
]
CONC_INDEX = {name: i for i, name in enumerate(CMAQ_CONC_ORDER)}

# Public-guidance exceedance boundaries (ug/m3).
PM_THRESHOLDS = {"pm2p5": 35.0, "pm10": 80.0}
