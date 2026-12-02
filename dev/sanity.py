"""Quick sanity checks on dev/analysis.py (development only). Run from the project folder.
1. No look-ahead: replace every return from position t0 on and check forecasts up to t0 are unchanged.
2. Violation indicators sum to the reported counts; forecast days = T - W_E.
3. Portfolio built from simple returns, not log returns.
4. Cost and effect of re-estimating GARCH every day instead of every 20 days.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as a  # noqa: E402

prices, y, R, R_pi = a.load_returns()
r = R_pi.to_numpy()
dates = R_pi.index
T = len(r)
fails = 0


def check(name, ok):
    global fails
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


# 1. No look-ahead
base, _ = a.all_forecasts(r, a.W_E)
rng = np.random.default_rng(0)
for t0 in (1500, 3200, 4500):
    r_mod = r.copy()
    r_mod[t0:] = rng.normal(0, 0.2, T - t0)          # wild returns from t0 onwards
    mod, _ = a.all_forecasts(r_mod, a.W_E)
    same = all(np.allclose(base[k][:t0 + 1], mod[k][:t0 + 1], equal_nan=True, rtol=0, atol=0) for k in base)
    changed = all(not np.allclose(base[k][t0 + 2:], mod[k][t0 + 2:], equal_nan=True) for k in base)
    check(f"no look-ahead at t0 = {t0} ({a.fmt_date(dates[t0])}): forecasts up to t0 identical, later ones change", same and changed)

# 2. Counts
tab = a.episode_table(r, base, dates, ["HS", "EWMA", "GARCH"])
full = tab[tab.episode == "Full"]
check(f"forecast days = T - W_E = {T - a.W_E}", (full.W_T == T - a.W_E).all())
ok = True
for _, row in full.iterrows():
    var = base[(row.method, row.p)]
    keep = ~np.isnan(var)
    ok &= int((r[keep] < -var[keep]).sum()) == row.upsilon
check("violation indicators sum to the reported counts", ok)
masks = a.period_masks(dates)
ok = all(int(masks[(e, "during")].sum()) == int(((dates >= s) & (dates <= f)).sum()) for e, (s, f, _) in a.EPISODES.items())
check("'during' masks match the calendar windows", ok)

# 3. Simple returns
R_pi_log = y @ np.array([a.WEIGHTS[c] for c in y.columns])
check("portfolio = w'R_t from simple returns", np.allclose(R_pi, R @ np.array([a.WEIGHTS[c] for c in R.columns])))
print(f"      max |w'R - w'y| = {np.max(np.abs(R_pi - R_pi_log)):.5f} (log-return shortcut would differ by this much)")

# 4. GARCH re-estimation frequency
t1 = time.time()
s2_daily, nf = a.garch_variance(r, a.W_E, refit=1)
secs = time.time() - t1
s2_20, _ = a.garch_variance(r, a.W_E, refit=a.GARCH_REFIT_SENS)
ratio = np.sqrt(s2_20[a.W_E:] / s2_daily[a.W_E:])
print(f"      daily GARCH re-estimation: {secs:.1f} s, non-converged: {nf}; "
      f"sigma ratio (every 20 days / daily): median {np.median(ratio):.4f}, 1st-99th pct {np.percentile(ratio, 1):.4f}-{np.percentile(ratio, 99):.4f}")
for p in a.P_LEVELS:
    v_d = a.normal_var(s2_daily, p)
    v_20 = a.normal_var(s2_20, p); v_20[:a.W_E] = np.nan
    keep = ~np.isnan(v_20)
    print(f"      p = {p}: violations every-20-days {int((r[keep] < -v_20[keep]).sum())}, daily {int((r[keep] < -v_d[keep]).sum())}")

print(f"\n{fails} failure(s)")
