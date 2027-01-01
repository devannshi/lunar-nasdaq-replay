"""Run the paper from authenticated local artifacts, producing aggregate tables only."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inputs import HASH, angles, endpoints, load
from research import (
    ACTIONS,
    ALT,
    PHASES,
    VIDEO,
    bins,
    blocks,
    execute,
    fit,
    fixed_reference,
    metrics,
    payoffs,
    reference,
    stratified,
)


def figures(p, test, r, act, dist, out):
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.titlelocation": "left",
        }
    )
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    ax.hist(dist, bins=30, color="#34697c", edgecolor="white")
    ax.axvline(dist[0], color="#ac391c", lw=2)
    ax.text(
        dist[0] + 250,
        ax.get_ylim()[1] * 0.94,
        "Actual alignment",
        color="#ac391c",
        va="top",
    )
    ax.set(
        title="Re-optimizing each calendar shift makes the training score ordinary",
        xlabel="Optimized gross points, 2021–23",
        ylabel="Number of rotations",
    )
    fig.savefig(out / "selection.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    for k, c in zip(["Video", "Refit", "Day long"], ["#ac391c", "#34697c", "#717171"]):
        pnl = execute(act[k][test], r[test])
        ax.plot(p.index[test], pnl.cumsum(), lw=1.5, label=k, color=c)
    ax.axhline(0, color="black", lw=0.7)
    ax.axvline(pd.Timestamp("2026-01-01"), color="#999999", ls="--")
    ax.legend(frameon=False, ncols=3, loc="lower left")
    ax.set(
        title="The rebound comes in 2026",
        ylabel="Cumulative gross NQ points",
        xlabel="New York trading date • January 2024 to 20 October 2026",
    )
    fig.savefig(out / "replay.png", dpi=180)
    plt.close(fig)


def run(path, alt_path, out):
    bars = load("sync", path)
    p, audit = endpoints(bars, "2017-01-03", "2026-10-20")
    audit["source_sha256"] = HASH["sync"]
    for minute in ["09:29", "09:30", "09:31"]:
        v = bars.at_time(minute).volume
        audit["median_volume_" + minute] = v.groupby(v.index.year).median().to_dict()
    if alt_path:
        q, _ = endpoints(load("NQ", alt_path), "2023-01-03", "2025-12-11")
        audit["cross_check_csv_sha256"] = HASH["NQ"]
        audit["common_dates"] = len(p.index.intersection(q.index))
        audit["correlations"] = {
            k: (p[x] - p[y]).corr(q[x] - q[y])
            for k, x, y in [("day", "d", "a"), ("first", "b", "a"), ("last", "d", "c")]
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    y = p.index.year
    train = (y >= 2021) & (y <= 2023)
    test = y >= 2024
    periods = {
        "2017-20": y < 2021,
        "2021-23": train,
        "2024-25": test & (y < 2026),
        "2026 YTD": y == 2026,
        "Post": test,
    }
    angle = angles(p.index)
    labels = bins(angle)
    r = payoffs(p)
    refit = fit(labels[train], r[train])
    policies = {
        "Video": VIDEO,
        "Refit": refit,
        "Both first": ALT,
        "Day long": np.ones(8, int),
    }
    act = {name: rule[labels] for name, rule in policies.items()}

    def save(name, rows):
        pd.DataFrame(rows).to_csv(
            out / (name + ".csv"), index=False, float_format="%.8f"
        )

    save(
        "returns",
        [
            dict(period=k, policy=name, cost=cost, **metrics(a[m], r[m], cost))
            for k, m in periods.items()
            for name, a in act.items()
            for cost in [0, 0.5, 1, 2, 5]
        ],
    )
    save(
        "phases",
        [
            dict(
                period=k,
                phase=PHASES[i],
                sessions=(m & (labels == i)).sum(),
                video=ACTIONS[VIDEO[i]],
                refit=ACTIONS[refit[i]],
                **dict(zip(ACTIONS, r[m & (labels == i)].sum(axis=0))),
            )
            for k, m in periods.items()
            for i in range(8)
        ],
    )
    save(
        "boundary",
        [
            dict(period=k, shift=shift, **metrics(VIDEO[bins(angle[m] + shift)], r[m]))
            for k, m in periods.items()
            for shift in [-22.5, -11.25, 0, 11.25, 22.5]
        ],
    )
    rows, ci, tails = [], [], []
    for k, m in periods.items():
        for name in ["Video", "Refit"]:
            a = act[name][m]
            pnl = execute(a, r[m])
            for what, stats in [
                ("circular", fixed_reference(a, r[m])),
                ("calendar", stratified(a, r[m], p.index[m])),
            ]:
                rows.append(dict(period=k, policy=name, reference=what, **stats))
            for days in [5, 21, 42]:
                for comparison, values in [("flat", pnl), ("day long", pnl - r[m, 1])]:
                    lo, hi = blocks(values, length=days)
                    ci.append(
                        {
                            "period": k,
                            "policy": name,
                            "vs": comparison,
                            "length": days,
                            "mean": values.mean(),
                            "lower": lo,
                            "upper": hi,
                        }
                    )
            ordered = np.sort(pnl)
            tails.append(
                {
                    "period": k,
                    "policy": name,
                    "top5": ordered[-5:].sum(),
                    "ex_top5": ordered[:-5].sum(),
                    "trim_both": ordered[5:-5].sum(),
                }
            )
    # Run the entire search again at every training rotation, not just the winner.
    dist = []
    for j in range(train.sum()):
        z = np.roll(labels[train], j)
        dist.append(execute(fit(z, r[train])[z], r[train]).sum())
    dist = np.array(dist)
    rows.append(
        dict(
            period="2021-23",
            policy="Optimize each rotation",
            reference="circular",
            **reference(dist[0], dist),
        )
    )
    rng = np.random.default_rng(2027)
    random = []
    for j in range(10000):
        z = rng.permutation(labels[train])
        random.append(execute(fit(z, r[train])[z], r[train]).sum())
    rows.append(
        dict(
            period="2021-23",
            policy="Optimize each permutation",
            reference="random",
            **reference(dist[0], np.array(random)),
        )
    )
    save("references", rows)
    save("uncertainty", ci)
    save("concentration", tails)
    save("placebos", clock_test(p, angle, r, train, test))
    figures(p, test, r, act, dist, out)
    print(
        pd.read_csv(out / "returns.csv")
        .query("cost == 0 and policy == 'Video'")[
            ["period", "sessions", "total", "pf", "win_rate", "max_dd"]
        ]
        .to_string(index=False)
    )


def clock_test(p, angle, r, train, test):
    # False clocks start in sync with lunar phase on the first training morning.
    t = (p.index + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York")
    start = np.flatnonzero(train)[0]
    elapsed = (t - t[start]).total_seconds() / 86400
    clocks = {"Ephemeris": bins(angle)}
    for days in [24, 25, 26, 27, 28, 29, 29.53059, 30, 31, 32, 33, 34, 35]:
        clocks[str(days)] = bins(angle[start] + elapsed * 360 / days)
    rows = []
    for name, z in clocks.items():
        for policy, rule in [("Video", VIDEO), ("Refit", fit(z[train], r[train]))]:
            pnl = execute(rule[z], r)
            rows.append(
                {
                    "clock": name,
                    "policy": policy,
                    "training": pnl[train].sum(),
                    "post": pnl[test].sum(),
                    "ytd": pnl[p.index.year == 2026].sum(),
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/NQ.parquet"))
    parser.add_argument("--check", type=Path, help="Optional secondary NQ ZIP")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data, args.check, args.out)
