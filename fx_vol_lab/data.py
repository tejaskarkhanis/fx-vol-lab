"""ECB euro foreign-exchange reference rates (free, public, daily).

Source: https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.xml
Rates are units of currency per 1 EUR, published on TARGET business days.
Crosses are derived arithmetically; these are reference fixings, not
tradable quotes — a limitation stated wherever results are reported.
"""
from __future__ import annotations

import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ECB_HIST_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.xml"
_NS = {"ecb": "http://www.ecb.int/vocabulary/2002-08-01/eurofxref"}


def download_ecb(cache_path: str | Path) -> Path:
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(ECB_HIST_URL, headers={"User-Agent": "fx-vol-lab/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        cache_path.write_bytes(resp.read())
    return cache_path


def parse_ecb(xml_path: str | Path) -> pd.DataFrame:
    """DataFrame indexed by date, columns = currency per EUR."""
    tree = ET.parse(xml_path)
    rows: dict[pd.Timestamp, dict[str, float]] = {}
    for day in tree.getroot().iter("{http://www.ecb.int/vocabulary/2002-08-01/eurofxref}Cube"):
        date = day.get("time")
        if date is None:
            continue
        rows[pd.Timestamp(date)] = {
            c.get("currency"): float(c.get("rate")) for c in day
        }
    df = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    df.index.name = "date"
    return df


def crosses(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Standard G10 crosses from EUR-based reference rates."""
    usd = df["USD"]
    return {
        "EURUSD": usd,
        "GBPUSD": usd / df["GBP"],
        "USDJPY": df["JPY"] / usd,
        "AUDUSD": usd / df["AUD"],
        "NZDUSD": usd / df["NZD"],
        "USDCHF": df["CHF"] / usd,
        "USDCAD": df["CAD"] / usd,
        "USDSEK": df["SEK"] / usd,
        "USDNOK": df["NOK"] / usd,
    }
