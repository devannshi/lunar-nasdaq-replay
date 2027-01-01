"""Exact gross NQ point attribution from aggregate results; no external data."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from pathlib import Path

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def group(row):
    if row["phase"] == "Full":
        return "Full moon day long"
    if row["video"] == "DAY L":
        return "Other day long"
    if row["video"] == "DAY S":
        return "Day short"
    if row["video"] in ["LAST L", "LAST S"]:
        return "Last hour"
    raise ValueError("Unexpected rule")

def run(directory):
    totals = defaultdict(lambda: [0, Decimal(0), Decimal(0)])
    rows = read(directory / "phases.csv")
    benchmark = {(row["period"], row["policy"]): row
                 for row in read(directory / "returns.csv")
                 if Decimal(row["cost"]) == 0}
    for row in rows:
        for k in ("All", group(row)):
            stats = totals[(row["period"], k)]
            stats[0] += int(row["sessions"])
            stats[1] += Decimal(row[row["video"]])
            stats[2] += Decimal(row["DAY L"])
    for period in dict.fromkeys(r["period"] for r in rows):
        n, actual, long = totals[(period, "All")]
        for policy, total in [("Video", actual), ("Day long", long)]:
            bench = benchmark[(period, policy)]
            assert total == Decimal(bench["total"]), (period, policy)
            assert n == int(bench["sessions"]), (period, policy)
        print(f"\n{period} | group | sessions | gross | long benchmark | differential")
        for k in ["Full moon day long","Other day long","Day short","Last hour","All"]:
            n, pnl, base = totals[(period,k)]
            print(f"{k:20s} {n:4d} {pnl:10.2f} {base:10.2f} {pnl-base:10.2f}")
    n, actual, long = totals["2026 YTD","All"]
    short = totals["2026 YTD","Day short"]
    hour = totals["2026 YTD","Last hour"]
    full = totals["2026 YTD","Full moon day long"]
    assert short[1]-short[2] == Decimal("4110.5")
    assert hour[1]-hour[2] == Decimal("1160")
    assert actual-long == Decimal("5270.5")
    assert full[1]-full[2] == 0
    assert full[1] == Decimal("3166.25")
    print(f"\nFull-moon share of YTD gross P&L: {100*full[1]/actual:.2f}%")
    print("All aggregate reconciliations passed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=Path(__file__).resolve().parent/"results")
    run(parser.parse_args().directory)
