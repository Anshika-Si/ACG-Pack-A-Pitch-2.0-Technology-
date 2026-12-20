"""Generate the simulated monthly series used in the competition prototype."""
from pathlib import Path
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

# 90 monthly periods: Jan 2019 -> Jun 2026
DATES = pd.date_range("2019-01-01", "2026-06-01", freq="MS")
N = len(DATES)


def _anchor(series_points):
    """Linearly interpolate a set of (index, value) anchor points across N months."""
    idx = np.array([p[0] for p in series_points], dtype=float)
    val = np.array([p[1] for p in series_points], dtype=float)
    return np.interp(np.arange(N), idx, val)


# ---------------------------------------------------------------------------
# 1) EXTERNAL DRIVERS  (illustrative anchors with simulated noise)
# ---------------------------------------------------------------------------

# Brent crude ($/bbl): 2019 ~64 -> COVID trough ~30 (Apr'20) -> 2022 war spike ~120
# -> ~80 (2023-24) -> ~72 (2025) -> Iran/Hormuz spike ~90 (mid-2026)
brent = _anchor([(0, 60), (11, 66), (15, 30), (17, 43), (23, 50),
                 (30, 73), (38, 118), (41, 95), (47, 82), (59, 80),
                 (66, 74), (71, 72), (77, 70), (82, 90), (89, 78)])
brent += RNG.normal(0, 2.2, N)

# European natural gas / energy index (rebased ~100 = 2019 avg). 2021-22 crisis spike.
gas = _anchor([(0, 95), (11, 70), (17, 55), (23, 110), (30, 210),
               (34, 340), (44, 150), (47, 120), (59, 105), (71, 100),
               (77, 108), (82, 150), (89, 120)])
gas += RNG.normal(0, 8, N)

# USD/INR: steady structural depreciation 71 -> ~88
usdinr = _anchor([(0, 70.5), (17, 76.5), (35, 79.0), (47, 82.5),
                  (59, 83.5), (71, 85.5), (83, 87.5), (89, 88.2)])
usdinr += RNG.normal(0, 0.25, N)

# Ethylene (Asia CFR, $/t): feedstock proxy for PVC; 2021-22 firm, then soft
ethylene = _anchor([(0, 900), (11, 780), (17, 700), (23, 1050),
                    (30, 1250), (38, 1180), (44, 900), (47, 850),
                    (59, 820), (71, 830), (82, 900), (89, 860)])
ethylene += RNG.normal(0, 28, N)

# Baltic/ocean freight index (rebased ~100 = 2019). COVID container crunch 2021-22.
freight = _anchor([(0, 100), (11, 95), (23, 190), (30, 320),
                   (36, 260), (44, 130), (47, 115), (59, 110),
                   (77, 118), (82, 165), (89, 135)])
freight += RNG.normal(0, 9, N)

# China Manufacturing PMI (demand proxy): oscillates ~48-53
pmi = 50 + 1.6 * np.sin(np.arange(N) / 6.0) + _anchor(
    [(0, 0.4), (15, -2.5), (30, 0.8), (47, -0.6), (71, -0.3), (89, 0.5)])
pmi += RNG.normal(0, 0.5, N)

# Alumina price index (aluminium feedstock, rebased ~100=2019). 2024-25 spike.
alumina = _anchor([(0, 100), (17, 92), (30, 118), (44, 105), (55, 112),
                   (66, 165), (71, 150), (82, 135), (89, 128)])
alumina += RNG.normal(0, 5, N)

# US Midwest / tariff premium flag ($/t) affecting global sentiment 2025-26
tariff_prem = _anchor([(0, 250), (60, 300), (74, 900), (77, 1400),
                       (82, 1900), (89, 1750)])
tariff_prem += RNG.normal(0, 40, N)

def simulate(anchor, driver_terms, revert=0.55, noise_sd=18.0, seed=1):
    """level[t] = level[t-1] + driver_signal[t] + revert*(anchor[t]-level[t-1]) + noise.
    driver_terms: list of (array, coef, lead) using the *change* of a lagged driver,
    which gives a model that sees those drivers a real edge over naive carry-forward.
    Mean-reversion to `anchor` keeps the path pinned to realistic reported levels."""
    rng = np.random.default_rng(seed)
    lvl = np.empty(N); lvl[0] = anchor[0]
    for t in range(1, N):
        sig = 0.0
        for arr, coef, lead in driver_terms:
            a1 = arr[t - lead] if t - lead >= 0 else arr[0]
            a2 = arr[t - lead - 1] if t - lead - 1 >= 0 else arr[0]
            sig += coef * (a1 - a2)                    # lagged driver *change*
        lvl[t] = lvl[t - 1] + sig + revert * (anchor[t] - lvl[t - 1]) + rng.normal(0, noise_sd)
    return lvl


# ---- Aluminium LME cash ($/t) ----
alu_anchor = _anchor([
    (0, 1860), (6, 1800), (11, 1760),          # 2019
    (15, 1480), (17, 1520), (23, 1980),        # 2020 COVID dip + recovery
    (30, 2600), (33, 2960), (35, 2800),        # 2021 energy-crisis rally
    (38, 3500), (41, 2900), (47, 2380),        # 2022 war peak -> decline
    (50, 2280), (55, 2150), (59, 2250),        # 2023
    (63, 2300), (66, 2500), (71, 2560),        # 2024
    (72, 2520), (74, 2410), (82, 2820), (83, 2880),  # 2025 tariff dip -> rally
    (85, 3050), (88, 3600), (89, 3200),
])
# Aluminium: energy + alumina cost + tariff sentiment lead price changes
alu = simulate(alu_anchor, [
    (brent, 7.0, 1),        # Brent change 1m ago
    (alumina, 3.4, 2),      # alumina change 2m ago
    (tariff_prem, 0.5, 1),  # tariff premium change 1m ago
    (gas, 0.8, 1),          # energy change 1m ago
], revert=0.42, noise_sd=40.0, seed=11)

# ---- PVC resin, India CFR ($/t) ----
pvc_anchor = _anchor([
    (0, 900), (8, 840), (11, 820),             # 2019
    (15, 700), (17, 720), (23, 1180),          # 2020
    (28, 1500), (31, 1650), (35, 1350),        # 2021 spike
    (38, 1450), (42, 1050), (47, 860),         # 2022 unwind
    (52, 780), (59, 800),                      # 2023 soft
    (63, 810), (71, 825),                      # 2024
    (77, 835), (82, 855), (86, 860), (89, 840),# 2025-26
])
# PVC: ethylene/VCM feedstock + crude + freight lead price changes
pvc = simulate(pvc_anchor, [
    (ethylene, 0.55, 1),    # ethylene change 1m ago (key feedstock)
    (brent, 1.5, 2),        # crude change 2m ago
    (freight, 0.45, 1),     # freight change 1m ago
    (pmi, 11.0, 1),         # demand momentum
], revert=0.28, noise_sd=19.0, seed=23)

df = pd.DataFrame({
    "date": DATES,
    "alu_lme_usd_t": alu.round(1),
    "pvc_cfr_india_usd_t": pvc.round(1),
    "brent_usd_bbl": brent.round(2),
    "gas_energy_idx": gas.round(1),
    "usd_inr": usdinr.round(3),
    "ethylene_usd_t": ethylene.round(1),
    "freight_idx": freight.round(1),
    "china_pmi": pmi.round(2),
    "alumina_idx": alumina.round(1),
    "us_tariff_prem_usd_t": tariff_prem.round(1),
})

df.to_csv(Path(__file__).with_name("dataset_monthly.csv"), index=False)
print(f"Built {N} monthly rows: {DATES[0].date()} .. {DATES[-1].date()}")
print(df.tail(6).to_string(index=False))
