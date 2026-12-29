"""The same ideas on every US stock since 1926, dead companies included: Ken French's data library.

It is built on CRSP (NYSE, AMEX and NASDAQ, with delisted stocks), so it has no survivorship bias. The
portfolios are ready-made: monthly, value weighted, before trading costs. Read at run time from
mba.tuck.dartmouth.edu, never stored here (copyright Eugene F. Fama and Kenneth R. French)."""
from __future__ import annotations

import io
import re
import zipfile

import numpy as np
import pandas as pd
import requests

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{}_CSV.zip"

# strategy key -> file, column bought, column sold, year of the paper, how it is built
SETS = {
    "mom": {"all": ("10_Portfolios_Prior_12_2", "Hi PRIOR", "Lo PRIOR"),
            "big": ("6_Portfolios_ME_Prior_12_2", "BIG HiPRIOR", "BIG LoPRIOR"), "paper": 1993,
            "what": "the tenth of stocks with the best return from 12 to 2 months ago"},
    "rev": {"all": ("10_Portfolios_Prior_1_0", "Lo PRIOR", "Hi PRIOR"),
            "big": ("6_Portfolios_ME_Prior_1_0", "BIG LoPRIOR", "BIG HiPRIOR"), "paper": 1990,
            "what": "the tenth of stocks with the worst return last month"},
    "lowvol": {"all": ("Portfolios_Formed_on_VAR", "Lo 10", "Hi 10"),
               "big": ("25_Portfolios_ME_VAR_5x5", "BIG LoVAR", "BIG HiVAR"), "paper": 2006,
               "what": "the tenth of stocks with the lowest variance in the last 60 days"},
}


def parse(text: str) -> pd.DataFrame:
    """First monthly table of a file, in decimals. Files hold several tables one after the other."""
    lines = text.splitlines()
    first = next(i for i, l in enumerate(lines) if re.match(r"^\s*\d{6}\s*,", l))
    last = first
    while last < len(lines) and re.match(r"^\s*\d{6}\s*,", lines[last]):
        last += 1
    head = [re.sub(r"\s+", " ", c.strip()) for c in lines[first - 1].split(",")]
    d = pd.read_csv(io.StringIO("\n".join(lines[first:last])), header=None)
    d.columns = ["month"] + head[1:len(d.columns)]
    d.index = pd.to_datetime(d.pop("month").astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    d = d.apply(pd.to_numeric, errors="coerce")
    return d.where(d > -99) / 100


def fetch(name: str) -> pd.DataFrame:
    r = requests.get(URL.format(name), timeout=40, headers={"User-Agent": "Mozilla/5.0 (portfolio manager)"})
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    return parse(z.read(z.namelist()[0]).decode("latin-1"))


def load(key: str) -> pd.DataFrame:
    """Monthly returns: bought and sold side among all stocks and among large ones, market, cash."""
    f = fetch("F-F_Research_Data_Factors")
    out = {"cash": f["RF"], "market": f["Mkt-RF"] + f["RF"]}
    for size in ("all", "big"):
        name, buy, sell = SETS[key][size]
        d = fetch(name)
        out[size + " buy"], out[size + " sell"] = d[buy], d[sell]
    return pd.DataFrame(out).dropna(subset=["market", "all buy"])
