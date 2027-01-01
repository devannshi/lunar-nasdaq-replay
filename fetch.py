"""Fetch public research inputs without credentials or automatic redistribution."""

import argparse
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import requests

from inputs import HASH, NQ, SOURCE


def fetch(url, symbol, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print("Already present:", path)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        f = Path(tmp) / "download"
        with (
            requests.get(url, stream=True, timeout=120) as response,
            f.open("wb") as stream,
        ):
            response.raise_for_status()
            shutil.copyfileobj(response.raw, stream)
        if symbol == "sync":
            data = f.read_bytes()
        else:
            with ZipFile(f) as z:
                data = z.read("Dataset_NQ_1min_2022_2025.csv")
        if sha256(data).hexdigest() != HASH[symbol]:
            raise ValueError("Unexpected file. Verify data source and version.")
        f.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Also retrieve secondary validation source"
    )
    args = parser.parse_args()
    fetch(SOURCE, "sync", Path("data/NQ.parquet"))
    if args.check:
        fetch(NQ, "NQ", Path("data/comparison.zip"))
