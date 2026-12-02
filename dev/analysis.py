"""FM442 A2 prototype: VaR backtests of the 10/90 DAL/XOM portfolio around four stress episodes.

Development version of the code that will go into the .qmd. It uses only seminar libraries
(numpy, pandas, matplotlib, scipy.stats, arch, eodhd); everything here is meant to be pasted
into the .qmd chunks unchanged. Run from the project folder:  python dev/analysis.py
Notation follows the Chapter 8 slides: W_E estimation window, W_T testing window, eta_t violation
indicator, upsilon violation count, p probability level, VR violation ratio.
"""
import numpy as np
import pandas as pd
from scipy import stats
from arch import arch_model
from eodhd import APIClient

# ---- Settings (all fixed before any backtest result was seen) -----------------
ASSETS = {"DAL": "DAL.US", "XOM": "XOM.US"}   # name -> EODHD symbol, as in A1
END_DATE = "2026-11-30"                        # A1 ended on 30 Sep 2026; extended to give the Iran war an "after" period
CSV_FILE = "data.csv"
TOKEN = "YOUR_TOKEN"                           # EODHD access key, needed only to rebuild data.csv (A1 convention)
WEIGHTS = {"DAL": 0.10, "XOM": 0.90}           # the 10/90 portfolio recommended in A1
P_LEVELS = (0.01, 0.05)                        # VaR probability levels p
W_E = 500                                      # main estimation window (Ch. 8 slides: GARCH needs 500 or more)
W_E_HS_SENS = (300, 1000)                      # HS sensitivity windows suggested in the Ch. 8 slides
W_E_GFC = 300                                  # GFC side test: the slides' minimum for HS at 1%, HS and EWMA only
LAMBDA = 0.94                                  # EWMA decay (RiskMetrics, Seminar 10)
EWMA_INIT = 30                                 # EWMA starts from the mean squared return of the first 30 days
GARCH_REFIT = 1                                # GARCH re-estimated before every forecast on the last W_E returns
GARCH_REFIT_SENS = 20                          # sensitivity: re-estimated every 20 days (Seminar 10, ex. 6)
PERIOD_DAYS = 250                              # length of the "before" and "after" periods (trading days)
ONSET_DAYS = 10                                # the first 10 trading days of an episode are its onset
MIN_EXPECTED = 2                               # below 2 expected violations a window is "insufficient evidence"
SIG_LEVEL = 0.05                               # test size

EPISODES = {                                   # A1 stress windows (start, end, type)
    "GFC": ("2008-09-15", "2009-03-31", "market-wide"),
    "Covid-19": ("2020-02-19", "2020-04-30", "market-wide"),
    "Ukraine": ("2022-02-24", "2022-06-30", "oil-specific"),
    "Iran war": ("2026-02-28", "2026-06-30", "oil-specific"),
}
PERIODS = ("before", "during", "after")


# ---- Data ---------------------------------------------------------------------
def download_prices():
    """Adjusted closes of both stocks on the union of their dates (as in A1)."""
    if TOKEN == "YOUR_TOKEN":
        raise RuntimeError("data.csv is missing: put your EODHD token in TOKEN to download it.")
    api = APIClient(TOKEN)
    columns = {}
    for name, symbol in ASSETS.items():
        raw = api.get_eod_historical_stock_market_data(symbol=symbol, period="d", to_date=END_DATE, order="a")
        if not raw:
            raise RuntimeError(f"EODHD returned no data for {symbol}; check token, symbol and network.")
        frame = pd.DataFrame(raw)
        frame["date"] = pd.to_datetime(frame["date"])
        columns[name] = frame.set_index("date")["adjusted_close"]
    return pd.concat(columns, axis=1).sort_index()


def load_returns(csv_file=CSV_FILE):
    """Log returns y_t of each stock, simple returns R_t, and the 10/90 portfolio return R_{t,pi} = w'R_t."""
    try:
        merged = pd.read_csv(csv_file, parse_dates=["date"], index_col="date")
    except FileNotFoundError:
        merged = download_prices()
        merged.to_csv(csv_file, index_label="date")
    prices = merged.loc[:END_DATE, list(ASSETS)].dropna()      # common trading dates
    y = np.log(prices).diff().iloc[1:]
    R = np.exp(y) - 1
    w = pd.Series(WEIGHTS)[list(ASSETS)]
    R_pi = R @ w
    return prices, y, R, R_pi.rename("10/90")


# ---- VaR forecasts: the forecast for day t uses returns up to t - 1 only -------
def hs_var(r, p, w_e):
    """Historical simulation: minus the lower p-quantile of the previous w_e returns."""
    r = np.asarray(r)
    var = np.full(len(r), np.nan)
    for t in range(w_e, len(r)):
        var[t] = -np.quantile(r[t - w_e:t], p, method="lower")
    return var


def ewma_variance(r, lam=LAMBDA, init=EWMA_INIT):
    """sigma^2_t = lam sigma^2_{t-1} + (1 - lam) r^2_{t-1}, started at day init (Seminar 10)."""
    r = np.asarray(r)
    sigma2 = np.full(len(r), np.nan)
    sigma2[init] = np.mean(r[:init] ** 2)
    for t in range(init + 1, len(r)):
        sigma2[t] = lam * sigma2[t - 1] + (1 - lam) * r[t - 1] ** 2
    return sigma2


def garch_fit(window):
    """Normal GARCH(1,1), zero mean, fitted on percentage returns; returns decimal parameters."""
    model = arch_model(100 * window, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
    res = model.fit(disp="off")
    params = (res.params["omega"] / 100**2, res.params["alpha[1]"], res.params["beta[1]"])
    next_var = res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0] / 100**2
    return params, next_var, res.convergence_flag == 0


def garch_variance(r, w_e=W_E, refit=GARCH_REFIT):
    """Rolling GARCH(1,1): re-estimated every `refit` days on the last w_e returns, recursion in between.
    If a fit fails to converge, the previous parameters are kept and the failure is counted."""
    r = np.asarray(r)
    sigma2 = np.full(len(r), np.nan)
    params, n_fail = None, 0
    for t in range(w_e, len(r)):
        if (t - w_e) % refit == 0:
            new_params, next_var, ok = garch_fit(r[t - w_e:t])
            if ok or params is None:
                params = new_params
                sigma2[t] = next_var
                n_fail += 0 if ok else 1
                continue
            n_fail += 1
        omega, alpha, beta = params
        sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2, n_fail


def normal_var(sigma2, p):
    """VaR of a zero-mean normal return with variance sigma2, as a positive loss on a position of 1."""
    return -stats.norm.ppf(p) * np.sqrt(sigma2)


def all_forecasts(r, w_e=W_E, with_garch=True):
    """VaR forecasts by method and p, each masked to the same testing days t >= w_e."""
    r = np.asarray(r)
    variances = {"EWMA": ewma_variance(r)}
    n_fail = None
    if with_garch:
        variances["GARCH"], n_fail = garch_variance(r, w_e)
    out = {}
    for p in P_LEVELS:
        out[("HS", p)] = hs_var(r, p, w_e)
        for name, s2 in variances.items():
            v = normal_var(s2, p)
            v[:w_e] = np.nan
            out[(name, p)] = v
    return out, n_fail


# ---- Backtests ----------------------------------------------------------------
def xlogy(x, y):
    """x log y with 0 log 0 = 0."""
    return 0.0 if x == 0 else x * np.log(y)


def kupiec(eta, p):
    """Unconditional coverage LR test (Ch. 8 slides), chi2(1)."""
    n, v = len(eta), int(eta.sum())
    p_hat = v / n
    lr = 2 * (xlogy(n - v, 1 - p_hat) + xlogy(v, p_hat) - xlogy(n - v, 1 - p) - xlogy(v, p))
    return lr, stats.chi2.sf(lr, 1)


def binom_tail(v, n, p):
    """Exact binomial probability of a count at least as far from p*n as v, in the direction observed
    (P(X >= v) if v >= p*n, else P(X <= v)); valid in short windows where the chi2 approximation is poor."""
    return stats.binom.sf(v - 1, n, p) if v >= p * n else stats.binom.cdf(v, n, p)


def christoffersen(eta):
    """Independence LR test (Christoffersen 1998, Ch. 8 slides), chi2(1). NaN if undefined."""
    prev, curr = eta[:-1], eta[1:]
    u00 = int(np.sum(~prev & ~curr)); u01 = int(np.sum(~prev & curr))
    u10 = int(np.sum(prev & ~curr)); u11 = int(np.sum(prev & curr))
    if u01 + u11 == 0 or u00 + u01 == 0 or u10 + u11 == 0:
        return np.nan, np.nan
    pi01, pi11 = u01 / (u00 + u01), u11 / (u10 + u11)
    pi2 = (u01 + u11) / (u00 + u01 + u10 + u11)
    l_u = xlogy(u00, 1 - pi01) + xlogy(u01, pi01) + xlogy(u10, 1 - pi11) + xlogy(u11, pi11)
    l_r = xlogy(u00 + u10, 1 - pi2) + xlogy(u01 + u11, pi2)
    lr = 2 * (l_u - l_r)
    return lr, stats.chi2.sf(lr, 1)


def backtest(r, var, p, mask):
    """Violation statistics over the testing days selected by mask (days without a forecast are dropped)."""
    keep = np.asarray(mask) & ~np.isnan(var)
    r_k, var_k = np.asarray(r)[keep], var[keep]
    eta = r_k < -var_k
    n, v = len(eta), int(eta.sum())
    lr_uc, p_uc = kupiec(eta, p) if n else (np.nan, np.nan)
    lr_ind, p_ind = christoffersen(eta) if n > 1 else (np.nan, np.nan)
    return {
        "W_T": n, "upsilon": v, "expected": p * n, "VR": v / (p * n) if n else np.nan,
        "p_uc": p_uc, "p_ind": p_ind, "p_binom": binom_tail(v, n, p) if n else np.nan,
        "excess": float(np.mean(-r_k[eta] - var_k[eta])) if v else np.nan,   # mean loss beyond VaR on violation days
        "mean_VaR": float(np.mean(var_k)) if n else np.nan,                 # average VaR: the cost of protection
        "enough": p * n >= MIN_EXPECTED,
    }


# ---- Episode periods ----------------------------------------------------------
def period_masks(dates):
    """Boolean masks over the return dates: before (250 days), during, after (250 days or to sample end)."""
    dates = pd.DatetimeIndex(dates)
    pos = np.arange(len(dates))
    masks = {}
    for name, (start, end, _) in EPISODES.items():
        i0 = int(np.searchsorted(dates, pd.Timestamp(start)))              # first day on or after start
        i1 = int(np.searchsorted(dates, pd.Timestamp(end), side="right"))  # one past the last day on or before end
        masks[(name, "before")] = (pos >= i0 - PERIOD_DAYS) & (pos < i0)
        masks[(name, "during")] = (pos >= i0) & (pos < i1)
        masks[(name, "after")] = (pos >= i1) & (pos < i1 + PERIOD_DAYS)
        masks[(name, "onset")] = (pos >= i0) & (pos < min(i0 + ONSET_DAYS, i1))
    return masks


def feasibility(dates, windows=(W_E_GFC, W_E, max(W_E_HS_SENS))):
    """Number of forecast days in each episode period for each estimation window."""
    masks = period_masks(dates)
    rows = []
    for w_e in sorted(set(windows)):
        has_fc = np.arange(len(dates)) >= w_e
        for name in EPISODES:
            rows.append({"W_E": w_e, "episode": name,
                         **{per: int((masks[(name, per)] & has_fc).sum()) for per in PERIODS},
                         **{f"{per}_len": int(masks[(name, per)].sum()) for per in PERIODS}})
    return pd.DataFrame(rows)


def episode_table(r, forecasts, dates, methods):
    """Backtest of each method, p, episode and period, plus the full testing window."""
    masks = period_masks(dates)
    masks[("Full", "all")] = np.ones(len(dates), dtype=bool)
    rows = []
    for (episode, period), mask in masks.items():
        for method in methods:
            for p in P_LEVELS:
                rows.append({"episode": episode, "period": period, "method": method, "p": p,
                             **backtest(r, forecasts[(method, p)], p, mask)})
    return pd.DataFrame(rows)


def calm_rate(r, var, dates):
    """Violation rate outside the four 'during' windows (sanity check against p)."""
    masks = period_masks(dates)
    calm = ~np.logical_or.reduce([masks[(e, "during")] for e in EPISODES])
    keep = calm & ~np.isnan(var)
    eta = np.asarray(r)[keep] < -var[keep]
    return eta.mean(), int(keep.sum())


def fmt_date(d):
    """15 Sep 2008"""
    d = pd.Timestamp(d)
    return f"{d.day} {d:%b %Y}"


# ---- Run ----------------------------------------------------------------------
if __name__ == "__main__":
    import time
    pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_columns", 30)
    prices, y, R, R_pi = load_returns()
    dates = R_pi.index
    print(f"Sample: {fmt_date(dates[0])} to {fmt_date(dates[-1])}, T = {len(R_pi)} returns")

    print("\n== Feasibility: forecast days per period (period length in *_len)")
    print(feasibility(dates).to_string(index=False))

    t0 = time.time()
    fc_main, n_fail = all_forecasts(R_pi.to_numpy(), W_E)
    print(f"\nmain forecasts: {time.time() - t0:.1f} s, GARCH non-converged refits: {n_fail}")

    methods = ["HS", "EWMA", "GARCH"]
    tab = episode_table(R_pi.to_numpy(), fc_main, dates, methods)
    tab.to_csv("dev/analysis_main.csv", index=False)
    print("\n== Full testing window, W_E = 500")
    print(tab[tab.episode == "Full"].round(4).to_string(index=False))

    print("\n== Calm-period violation rate (outside the four 'during' windows)")
    for m in methods:
        for p in P_LEVELS:
            rate, n = calm_rate(R_pi.to_numpy(), fc_main[(m, p)], dates)
            print(f"{m:6s} p={p:.2f}: rate {rate:.4f} over {n} days")
