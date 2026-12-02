"""Download DAL and XOM adjusted closes from EODHD and write data.csv (development only, not submitted).

Run it yourself in a terminal from the project folder:
    python dev/fetch_data.py
Copy the EODHD token first, then press Enter at the prompt: the script reads the token from the
macOS clipboard (pbpaste) and empties the clipboard afterwards. You can also paste or type it at the
hidden prompt (getpass). Either way the token is never shown on screen, written to a file or kept in
the shell history. The submitted .qmd keeps the A1 placeholder
TOKEN = "YOUR_TOKEN" and only downloads if data.csv is missing.

The download mirrors download_prices() in the A1 .qmd (same symbols, same EODHD call, same
column layout: one column per asset on the union of their dates, index label "date").
A short summary, without the token, is written to dev/fetch_out.txt.
"""
import subprocess
from getpass import getpass
from pathlib import Path

import pandas as pd
from eodhd import APIClient

ASSETS = {"DAL": "DAL.US", "XOM": "XOM.US"}   # name -> EODHD symbol, as in A1
END_DATE = "2026-11-30"                        # A2 sample end (A1 used 2026-09-30)
ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = ROOT / "data.csv"
LOG_FILE = ROOT / "dev" / "fetch_out.txt"


def download_prices(token):
    """Adjusted closes of all assets on the union of their dates (one column each)."""
    api = APIClient(token)
    columns = {}
    for name, symbol in ASSETS.items():
        raw = api.get_eod_historical_stock_market_data(symbol=symbol, period="d", to_date=END_DATE, order="a")
        if not raw or not isinstance(raw, list):
            raise RuntimeError(f"EODHD returned no data for {symbol}; check the token, symbol and network.")
        frame = pd.DataFrame(raw)
        if "adjusted_close" not in frame.columns:
            raise RuntimeError(f"EODHD reply for {symbol} has no adjusted_close column: {list(frame.columns)}")
        frame["date"] = pd.to_datetime(frame["date"])
        columns[name] = frame.set_index("date")["adjusted_close"]
    return pd.concat(columns, axis=1).sort_index()


def read_token():
    """Token typed at a hidden prompt, or, if Enter is pressed alone, taken from the clipboard."""
    typed = getpass("Copy your EODHD token, then press Enter (or paste it here; input hidden): ").strip()
    if typed:
        return typed, False
    clip = subprocess.run(["pbpaste"], capture_output=True, text=True, check=False).stdout.strip()
    return clip, True


def looks_like_token(text):
    """Plausibility check only (never prints the text): one word of letters, digits, dots, dashes or underscores."""
    return 8 <= len(text) <= 200 and all(ch.isalnum() or ch in "._-" for ch in text)


def main():
    token, from_clipboard = read_token()
    if not looks_like_token(token):
        raise SystemExit("That does not look like an EODHD token (empty, or contains spaces or other "
                         "characters). Copy the token alone and run the script again; nothing downloaded.")
    try:
        merged = download_prices(token)
    finally:
        del token
        if from_clipboard:
            subprocess.run(["pbcopy"], input="", text=True, check=False)   # empty the clipboard
            print("Clipboard emptied.")
    common = merged.dropna()
    merged.to_csv(CSV_FILE, index_label="date")
    lines = [
        f"wrote {CSV_FILE.name}: {len(merged)} rows, columns {list(merged.columns)}",
        f"all dates: {merged.index.min().date()} to {merged.index.max().date()}",
        f"common dates: {common.index.min().date()} to {common.index.max().date()}, {len(common)} prices, {len(common) - 1} returns",
    ]
    LOG_FILE.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
