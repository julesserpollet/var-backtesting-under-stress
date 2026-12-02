# Risk models under stress: market crashes versus oil shocks

Did standard value-at-risk models protect a 10/90 Delta/Exxon portfolio in a crisis, and do they fail differently in market-wide crashes and in oil shocks? This five-page note backtests daily VaR from **historical simulation (HS)**, **EWMA** and **GARCH(1,1)** over 2009–2026, then zooms in on four stress episodes: the global financial crisis, Covid-19, the invasion of Ukraine and the 2026 Iran war.

It follows on from [Delta and Exxon: a natural hedge in crises?](https://github.com/julesserpollet/delta-exxon-crisis-hedge), which chose the 10/90 portfolio.

📄 **Read the note: [`FM442_A2.pdf`](FM442_A2.pdf)**: code and text in [`FM442_A2.qmd`](FM442_A2.qmd).

> **Status:** draft, last updated 1 Dec 2026. The final version will replace these files.

## Findings

* **The type of crisis mattered more than the model.** In the Covid-19 crash the portfolio's volatility was 4.6 times its level a year earlier, and HS was breached on 10 of 51 days at 1% (0.5 expected), against 4 for GARCH. In the oil shocks volatility rose at most 1.4 times and every method had 2 to 4 violations at 1%.
* **HS is right on average but badly timed.** Over the full test window it has about the right number of 1% violations (50 against 44.3 expected) but they cluster (independence test p < 0.001). It is late at the start of a crash and over-cautious for up to two years after it.
* **GARCH reacts within days, but its normal tails are too thin at 1%** (68 violations against 44.3), while its 5% count is close to expected (226 against 221.5).

**Recommendation:** use GARCH for the daily 5% loss limit and the larger of HS and GARCH VaR for the 1% capital figure. That rule had 32 violations against 44.3 expected and behaved the same in both halves of the test window (violation ratios 0.68 and 0.77). It was chosen after seeing the results, which the note discloses. Treat a positive 60-day DAL/XOM correlation together with a volatility spike as the signal of a market-wide crisis.

## Method

* Daily simple returns of the 10/90 portfolio, 26 Apr 2007 to 30 Nov 2026 (T = 4,930); 500-day estimation window; testing from 22 Apr 2009.
* HS with the k-th smallest return, EWMA with λ = 0.94 (RiskMetrics), and GARCH(1,1) with normal errors re-estimated before every forecast (8,860 fits, all converged).
* Kupiec unconditional coverage and Christoffersen independence tests on the full window, exact binomial tail probabilities in the short episode windows, and a 300-day side test that covers the GFC itself.

## Files

* `FM442_A2.qmd`: the note; every number in the text is computed by its code.
* `dev/analysis.py`: prototype of the backtest.
* `dev/sanity.py`: checks for look-ahead, violation counts, return aggregation and the cost of daily GARCH re-estimation.
* `dev/fetch_data.py`: downloads the prices without displaying or saving the API key.

## Running it

The price data come from [EODHD](https://eodhd.com) and are not included here, because the data licence doesn't allow redistribution.

```bash
pip install numpy pandas matplotlib scipy arch eodhd
python dev/fetch_data.py           # asks for your EODHD key and writes data.csv
quarto render FM442_A2.qmd         # rebuilds the PDF (about 80 s: daily GARCH refits)
python dev/sanity.py
```

*Coursework for FM442 at the London School of Economics (Assignment 2, autumn 2026).*
