"""Coastal zones of the Char Sharat-Patenga corridor (manuscript Section 3.7, Table S5, Fig. S3).

Zone boundaries follow administrative coastal-management units and the dominant coastal land use:
  * Mirsharai | Sitakunda upazila boundary between T272 and T276 (OpenStreetMap administrative
    polygons, located 1.5 km landward of each transect)                       -> break after T274.
  * Northern | southern Sitakunda: northernmost ship-breaking yard on the 2025 shoreline at Kumira
    (T749); yards extend south to Salimpur (T1031) (OpenStreetMap features)    -> break after T750.
  * Sitakunda | Chattogram City Corporation boundary between T1055 and T1070  -> break after T1062.
Transect spacing is 50 m, so each break is uncertain by about +/-0.2 km.
"""
import numpy as np
import pandas as pd

BREAKS = [274, 750, 1062]                     # last transect of zones 1-3
NAMES = ["Zone 1: Mirsharai (T1–274)",
         "Zone 2: Northern Sitakunda (T275–750)",
         "Zone 3: Southern Sitakunda ship-breaking belt (T751–1062)",
         "Zone 4: Chattogram City–Patenga (T1063–1464)"]
SHORT = ["Zone 1 Mirsharai", "Zone 2 N Sitakunda", "Zone 3 S Sitakunda", "Zone 4 Chattogram–Patenga"]
PLOT_BREAKS = [b + 0.5 for b in BREAKS]
EVIDENCE = [
    ("Zone 1", "T1–274", "Mirsharai Upazila", "Feni estuary and Sandwip Channel intertidal mudflats"),
    ("Zone 2", "T275–750", "Sitakunda Upazila (north)", "Open intertidal mudflats from Boga Chotor to Kumira"),
    ("Zone 3", "T751–1062", "Sitakunda Upazila (south)", "Ship-breaking yards from Kumira (T749) to Salimpur (T1031)"),
    ("Zone 4", "T1063–1464", "Chattogram City Corporation",
     "Urban, port and embanked shoreline from Halishahar to Patenga and the Karnaphuli mouth"),
]


def assign(transorder):
    """Zone name of each transect number."""
    t = np.asarray(transorder)
    idx = np.searchsorted(BREAKS, t, side="left")
    return pd.Categorical([NAMES[i] for i in idx], categories=NAMES, ordered=True)
