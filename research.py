"""A separable exhaustive optimizer with a chronologically locked evaluation."""

import numpy as np

ACTIONS = ["FLAT", "DAY L", "DAY S", "FIRST L", "FIRST S", "LAST L", "LAST S"]
PHASES = [
    "New",
    "Waxing crescent",
    "First quarter",
    "Waxing gibbous",
    "Full",
    "Waning gibbous",
    "Last quarter",
    "Waning crescent",
]


def bins(angle):
    return np.floor((np.asarray(angle) + 22.5) % 360 / 45).astype(int)


def payoffs(p):
    starts = p[["a", "a", "c"]].to_numpy()
    ends = p[["d", "b", "d"]].to_numpy()
    diff = ends - starts
    pairs = np.stack([diff, -diff], axis=2).reshape(len(diff), 6)
    return np.column_stack([np.zeros(len(diff)), pairs])


def fit(labels, returns):
    """Additive P&L, no interday constraints. Ties favor first action listed."""
    totals = np.zeros((8, 7))
    np.add.at(totals, labels, returns)
    return totals.argmax(axis=1)


def execute(actions, returns, cost=0):
    return returns[np.arange(len(actions)), actions] - cost * (actions != 0)


def metrics(actions, returns, cost=0):
    y = execute(actions, returns, cost)
    trades = (actions != 0).sum()
    equity = np.r_[0, y.cumsum()]
    return {
        "sessions": len(y),
        "trades": trades,
        "pf": y[y > 0].sum() / -y[y < 0].sum() if (y < 0).any() else np.nan,
        "win_rate": (y > 0).sum() / max(1, trades),
        "total": y.sum(),
        "per_day": y.mean(),
        "per_trade": y.sum() / max(1, trades),
        "max_dd": (np.maximum.accumulate(equity) - equity).max(),
        "mean_sd_ann": np.sqrt(252) * y.mean() / y.std(ddof=1) if y.std() else np.nan,
    }


def blocks(x, length=21, repeats=10000, seed=2027):
    """Circular moving-block resampling of frozen paired daily differences."""
    rng = np.random.default_rng(seed)
    count = (len(x) + length - 1) // length
    starts = rng.integers(len(x), size=(repeats, count))
    indices = ((starts[:, :, None] + np.arange(length)) % len(x)).reshape(repeats, -1)
    samples = x[indices[:, : len(x)]].mean(axis=1)
    return np.quantile(samples, [0.025, 0.975])


VIDEO = np.array([5, 2, 6, 2, 1, 2, 1, 1])
ALT = np.array([3, 2, 4, 2, 1, 2, 1, 1])


def fixed_reference(actions, r):
    """Rotate actions across tape; same counts, cadence (apart from one seam)."""
    null = np.array(
        [execute(np.roll(actions, k), r).sum() for k in range(len(actions))]
    )
    return reference(null[0], null)


def reference(observed, dist):
    return {
        "observed": observed,
        "count": len(dist),
        "median": np.median(dist),
        "lower": np.quantile(dist, 0.025),
        "upper": np.quantile(dist, 0.975),
        "at_least": int((dist >= observed).sum()),
        "tail": (dist >= observed).mean(),
    }


def stratified(actions, r, dates, reps=4999):
    """Shuffle actions within year x month x weekday; plus observed assignment."""
    rng = np.random.default_rng(19)
    pnl = np.zeros(reps)
    for key in np.unique(dates.year * 1000 + dates.month * 10 + dates.weekday):
        i = np.flatnonzero(dates.year * 1000 + dates.month * 10 + dates.weekday == key)
        perm = rng.permuted(np.tile(actions[i], (reps, 1)), axis=1)
        pnl += r[i, perm].sum(axis=1)
    observed = execute(actions, r).sum()
    return reference(observed, np.r_[observed, pnl])
