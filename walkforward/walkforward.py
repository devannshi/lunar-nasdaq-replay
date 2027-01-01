"""Trailing-three-calendar-year refits; non-overlapping evaluation years."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from inputs import load, endpoints, angles
from research import ACTIONS, PHASES, bins, payoffs, execute, blocks, reference, VIDEO


def folds(dates):
    y = np.asarray(dates.year)
    for year in range(2020, 2027):
        train = np.where((y >= year - 3) & (y < year))[0]
        test = np.where(y == year)[0]
        assert len(train) > 0 and len(test) > 0 and train[-1] < test[0]
        yield year, train, test


def fit(labels, r):
    score = np.array(
        [np.bincount(labels, weights=r[:, j], minlength=8) for j in range(r.shape[1])]
    ).T
    return score.argmax(axis=1)


def replay(labels, objective, f):
    actions = np.full(len(labels), -1)
    constant = actions.copy()
    maps = []
    for year, train, test in f:
        policy = fit(labels[train], objective[train])
        actions[test] = policy[labels[test]]
        constant[test] = objective[train].sum(axis=0).argmax()
        maps.append((year, policy, constant[test[0]]))
    return actions, constant, maps


def summary(r, cost, actions, baseline):
    selected = execute(actions, r) - cost[np.arange(len(r)), actions]
    base = execute(baseline, r) - cost[np.arange(len(r)), baseline]
    d = selected - base
    equity = np.r_[0, selected.cumsum()]
    equity_base = np.r_[0, base.cumsum()]
    return dict(
        n=len(r),
        trades=(actions != 0).sum(),
        long_days=np.isin(actions, [1, 3, 5]).sum(),
        short_days=np.isin(actions, [2, 4, 6]).sum(),
        flat_days=(actions == 0).sum(),
        total=selected.sum(),
        baseline_total=base.sum(),
        differential=d.sum(),
        pf=selected[selected > 0].sum() / (-selected[selected < 0].sum())
        if (selected < 0).any()
        else np.nan,
        baseline_pf=base[base > 0].sum() / (-base[base < 0].sum())
        if (base < 0).any()
        else np.nan,
        maxdd=(np.maximum.accumulate(equity) - equity).max(),
        baseline_maxdd=(np.maximum.accumulate(equity_base) - equity_base).max(),
        sharpe=np.sqrt(252) * selected.mean() / selected.std(ddof=1),
        baseline_sharpe=np.sqrt(252) * base.mean() / base.std(ddof=1),
        win_rate=(selected > 0).sum() / max(1, (actions != 0).sum()),
        active_mean=d.mean(),
        active_sd=d.std(ddof=1),
        paired_information_ratio=np.sqrt(252) * d.mean() / d.std(ddof=1)
        if d.std(ddof=1) > 0
        else np.nan,
    )


def costs(p):
    # NQ points for a flat daily round trip; same in both directions.
    starts = p[["a", "a", "c"]].to_numpy()
    return np.column_stack([np.zeros(len(p)), np.repeat(1 / starts, 2, axis=1)]) * 1e4


def main(path, out):
    p, _ = endpoints(load("sync", path), "2017-01-03", "2026-10-20")
    ang = angles(p.index)
    z = bins(ang)
    r = payoffs(p)
    costbps = costs(p)
    rb = r * costbps
    pointcost = np.column_stack([np.zeros(len(p)), np.ones((len(p), 6))])
    fold = list(folds(p.index))
    m = np.concatenate([te for _, _, te in fold])
    assert np.all(np.diff(m) == 1)
    t = (p.index + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York")
    elapsed = (t - t[0]).total_seconds() / 86400
    rows, lohi, maprows, nullrows, refs = [], [], [], [], []
    for objective_name, objective in [("Points", r), ("Entry bps", rb)]:
        a, c, maps = replay(z, objective, fold)
        for year, policy, constant in maps:
            maprows.append(
                dict(
                    objective=objective_name,
                    year=year,
                    constant=ACTIONS[constant],
                    **dict(zip(PHASES, [ACTIONS[k] for k in policy])),
                )
            )
        for unit, returns, costs1 in [
            ("Points", r, pointcost),
            ("Entry bps", rb, costbps),
        ]:
            for name, actions in [
                ("Rolling", a),
                ("Video fixed", VIDEO[z]),
                ("Rolling single", c),
            ]:
                for year, i in [("All", m)] + [(y, te) for y, tr, te in fold]:
                    long = np.ones(len(i), int)
                    for cost in [0, 1, 2]:
                        s = summary(returns[i], costs1[i] * cost, actions[i], long)
                        rows.append(
                            dict(
                                objective=objective_name,
                                unit=unit,
                                policy=name,
                                year=year,
                                cost_points=cost,
                                **s,
                            )
                        )
                    if name == "Rolling" and year == "All":
                        for cost in [0, 1, 2]:
                            y = (
                                execute(actions[i], returns[i])
                                - cost * costs1[i, actions[i]]
                            )
                            for baseline, base in [
                                ("Day long", long),
                                ("Rolling single", c[i]),
                            ]:
                                d = (
                                    y
                                    - execute(base, returns[i])
                                    + cost * costs1[i, base]
                                )
                                for block in [5, 21, 42, 63]:
                                    low, high = blocks(d, length=block)
                                    lohi.append(
                                        dict(
                                            objective=objective_name,
                                            unit=unit,
                                            base=baseline,
                                            cost_points=cost,
                                            block=block,
                                            mean=d.mean(),
                                            lower=low,
                                            upper=high,
                                        )
                                    )
        # Refitted, same seven folds, for every calendar rotation over entire date range.
        # Cyclic rotations preserve full-sample serial sequence/counts except wrap seam.
        # Constant-speed clocks preserve periodic serial structure but not actual label counts.
        schemes = [("rotation", str(k), np.roll(z, k)) for k in range(len(z))]
        schemes.extend(("angular_offset", str(k), bins(ang + k)) for k in range(360))
        schemes.extend(
            (
                "constant_clock",
                f"{days}:{offset}",
                bins(ang[0] + elapsed * 360 / days + offset),
            )
            for days in np.arange(24, 35.01, 0.5)
            for offset in np.arange(0, 360, 11.25)
        )
        for kind, name, labels in schemes:
            a0, c0, _ = replay(labels, objective, fold)
            for unit, returns, cost1 in [
                ("Points", r, pointcost),
                ("Entry bps", rb, costbps),
            ]:
                yy = execute(a0[m], returns[m])
                yy2 = yy - 2 * cost1[m, a0[m]]
                long = returns[m, 1]
                single = execute(c0[m], returns[m])
                nullrows.append(
                    dict(
                        objective=objective_name,
                        unit=unit,
                        null=kind,
                        clock=name,
                        gross=yy.sum(),
                        vs_long=(yy - long).sum(),
                        vs_single=(yy - single).sum(),
                        net2=yy2.sum(),
                        net2_vs_long=(yy2 - long + 2 * cost1[m, 1]).sum(),
                    )
                )
        sub = pd.DataFrame(nullrows).query("objective == @objective_name")
        for unit in ["Points", "Entry bps"]:
            s = sub[sub.unit == unit]
            for key in ["gross", "vs_long", "vs_single", "net2", "net2_vs_long"]:
                observed = float(
                    s[(s.null == "rotation") & (s.clock == "0")][key].iloc[0]
                )
                for kind in ["rotation", "angular_offset", "constant_clock"]:
                    q = s[s.null == kind]
                    refs.append(
                        dict(
                            objective=objective_name,
                            unit=unit,
                            statistic=key,
                            null=kind,
                            **reference(observed, q[key].to_numpy()),
                        )
                    )
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [
        ("fold_results", rows),
        ("map", maprows),
        ("bootstrap", lohi),
        ("null_draws", nullrows),
        ("null_summary", refs),
    ]:
        pd.DataFrame(data).to_csv(
            out / (name + ".csv"), index=False, float_format="%.8f"
        )
    print(
        pd.DataFrame(rows)
        .query(
            "objective == 'Points' and unit == 'Points' and cost_points == 0 and policy == 'Rolling'"
        )
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    main(args.data, args.out)
