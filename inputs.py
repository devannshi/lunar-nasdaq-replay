"""Translate minute tapes to one full-session observation, never overnight."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

import ephem
import exchange_calendars as xc
import numpy as np
import pandas as pd

NQ = "https://www.kaggle.com/api/v1/datasets/download/tgtanalytics/nq-futures-1min-bar-2022-2025"
SOURCE = (
    "https://huggingface.co/datasets/Drece/historical-market-data/resolve/"
    "e014af6788ee1a53bfd2267e963b3fb2597af70a/data/futures/1m/NQ.parquet"
)
HASH = {
    "NQ": "1577e60a7feab411e49da7a56c7052a64738cd1757cfd60aa11fd783ff43b60b",
    "sync": "35071bdad8b4abefabdf2543543d56b39c54dd56ee0ae7251ffed73107fb1681",
}


def load(symbol, path):
    if symbol == "NQ":
        with ZipFile(path) as z:
            name = "Dataset_NQ_1min_2022_2025.csv"
            digest = hashlib.sha256(z.read(name)).hexdigest()
            with z.open(name) as f:
                df = pd.read_csv(f, usecols=["timestamp ET", "open", "close"])
        df.index = pd.to_datetime(df.pop("timestamp ET"), format="%m/%d/%Y %H:%M")
        df.index -= pd.Timedelta(minutes=1)  # right edge; RTH VWAP starts at 09:31
    elif symbol == "sync":
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        df = pd.read_parquet(path, columns=["ts", "open", "close", "volume"]).set_index(
            "ts"
        )
        df = df.tz_convert("America/New_York").tz_localize(None)
    else:
        raise ValueError(symbol)
    if digest != HASH[symbol]:
        raise ValueError("Input has changed; audit source before re-running")
    return df


def endpoints(bars, start, end):
    """Input: naive Eastern time, left-labeled minutes. Use regular full days only."""
    s = xc.get_calendar("XNYS", start=start, end=end).schedule
    dates = s.index[(s.close - s.open) == pd.Timedelta(minutes=390)]
    bars = bars.between_time("09:30", "15:59")
    if not bars.index.is_unique:
        raise ValueError("Duplicate regular-session bar")
    fields = [("open", 570), ("close", 629), ("open", 900), ("close", 959)]
    marks = np.array(
        [bars[k].reindex(dates + pd.Timedelta(minutes=m)).values for k, m in fields]
    ).T
    good = np.isfinite(marks).all(axis=1) & (marks > 0).all(axis=1)
    audit = {
        "full_sessions": len(dates),
        "short_sessions": len(s) - len(dates),
        "excluded": dates[~good].strftime("%Y-%m-%d").tolist(),
        "retained": int(good.sum()),
    }
    if not np.allclose(marks[good] * 4, np.round(marks[good] * 4), rtol=0, atol=1e-7):
        raise ValueError("Check NQ tick grid")
    return pd.DataFrame(
        np.round(marks[good] * 4) / 4, index=dates[good], columns=["a", "b", "c", "d"]
    ), audit


def lunar_angle(t):
    """Moon minus Sun geocentric ecliptic longitude of date in degrees."""
    date = ephem.Date(t.to_pydatetime())

    def longitude(body):
        return ephem.Ecliptic(body(date), epoch=date).lon

    return np.degrees(longitude(ephem.Moon) - longitude(ephem.Sun)) % 360


def angles(dates):
    t = (dates + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York")
    return np.array([lunar_angle(d) for d in t.tz_convert("UTC")])
