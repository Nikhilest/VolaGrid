"""Offline European call reconstruction with zero rates and dividends."""
import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

SPOT = 100.0
STRIKES = (70, 76, 82, 88, 92, 96, 100, 104, 108, 112, 118, 126, 136)
EXPIRIES = (0.125, 0.25, 0.5, 1.0)


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float

    @property
    def mid(self):
        return (self.bid + self.ask) / 2


def call(strike, expiry, volatility):
    """Black-Scholes call for S0=100 and r=q=0."""
    scale = volatility * math.sqrt(expiry)
    d1 = math.log(SPOT / strike) / scale + scale / 2
    return SPOT * normal_cdf(d1) - strike * normal_cdf(d1 - scale)


def normal_cdf(x):
    return math.erfc(-x / math.sqrt(2)) / 2


def simulate(seed):
    """A fixed mixture of two volatility regimes shared across expiries."""
    rng = random.Random(seed)
    truth, quotes = [], []
    for expiry in EXPIRIES:
        prices = [0.7 * call(k, expiry, 0.17) + 0.3 * call(k, expiry, 0.38)
                  for k in STRIKES]
        missing = set(rng.sample(range(1, len(STRIKES) - 1), 3))
        row = []
        for i, (k, price) in enumerate(zip(STRIKES, prices)):
            if i in missing:
                row.append(None)
                continue
            half = 0.06 + 0.006 * abs(k - SPOT)
            noise = rng.gauss(0, half)
            if rng.random() < 0.1:
                noise += rng.choice([-1, 1]) * 1.5
            center = max(0, price + noise)
            row.append(Quote(round(max(0, center - half), 2), round(center + half, 2)))
        truth.append(prices)
        quotes.append(row)
    return truth, quotes


def interpolate(strikes, quotes):
    """Use only available mids. Each slice must have both endpoints."""
    if len(strikes) < 2 or any(not math.isfinite(k) or k <= 0 for k in strikes):
        raise ValueError("Need at least two positive finite strikes")
    if any(a >= b for a, b in zip(strikes, strikes[1:])):
        raise ValueError("Strikes must increase strictly")
    if not quotes:
        raise ValueError("Need at least one expiry")
    grid = []
    for row in quotes:
        if len(row) != len(strikes) or row[0] is None or row[-1] is None:
            raise ValueError("Each slice needs a quote at both endpoints")
        observed = [i for i, q in enumerate(row) if q is not None]
        if any(not (0 <= row[i].bid <= row[i].ask < math.inf) for i in observed):
            raise ValueError("Invalid bid/ask")
        values = [q.mid if q else 0.0 for q in row]
        for a, b in zip(observed, observed[1:]):
            for i in range(a + 1, b):
                fraction = (strikes[i] - strikes[a]) / (strikes[b] - strikes[a])
                values[i] = values[a] + fraction * (values[b] - values[a])
        grid.append(values)
    return grid


def halfspaces(strikes, count):
    """Sparse inequalities a·x <= b, with x flattened in expiry-major order."""
    n = len(strikes)
    for t in range(count):
        offset = t * n
        for i, k in enumerate(strikes):
            j = offset + i
            yield ((j, -1.0),), -max(SPOT - k, 0)
            yield ((j, 1.0),), SPOT
            if t:
                yield ((j - n, 1.0), (j, -1.0)), 0.0
            if i:
                yield ((j, 1.0), (j - 1, -1.0)), 0.0
                yield ((j - 1, 1.0), (j, -1.0)), k - strikes[i - 1]
            if 0 < i < n - 1:
                # The middle price must lie below its neighbors' chord.
                weight = (k - strikes[i - 1]) / (strikes[i + 1] - strikes[i - 1])
                yield ((j - 1, weight - 1), (j, 1.0), (j + 1, -weight)), 0.0


def project(strikes, grid, tolerance=1e-8, max_sweeps=20000):
    """Dykstra projection onto the intersection of the price halfspaces."""
    n = len(strikes)
    x = [v for row in grid for v in row]
    constraints = [(a, b, sum(c * c for _, c in a))
                   for a, b in halfspaces(strikes, len(grid))]
    corrections = [0.0] * len(constraints)
    for sweep in range(1, max_sweeps + 1):
        largest_step = 0.0
        for i, (a, b, norm_squared) in enumerate(constraints):
            # Restore the previous correction, then project onto this halfspace.
            residual = sum(c * x[j] for j, c in a) - b
            updated = max(0.0, corrections[i] + residual / norm_squared)
            step = corrections[i] - updated
            corrections[i] = updated
            if step:
                for j, c in a:
                    x[j] += step * c
                largest_step = max(largest_step, abs(step))
        if largest_step <= tolerance:
            worst = max(sum(c * x[j] for j, c in a) - b for a, b, _ in constraints)
            if worst <= tolerance:
                return [x[i:i+n] for i in range(0, len(x), n)], sweep
    raise RuntimeError(f"Projection failed to converge after {max_sweeps} sweeps")


def violations(strikes, grid, tolerance=1e-7):
    """Independent audit in price units, including unequal strike spacing."""
    gaps = {name: [] for name in ("bounds", "monotonicity", "slope_floor",
                                   "convexity", "calendar")}
    for t, row in enumerate(grid):
        for i, (k, value) in enumerate(zip(strikes, row)):
            gaps["bounds"].append(max(SPOT - k - value, -value, value - SPOT))
            if i:
                change = value - row[i - 1]
                gaps["monotonicity"].append(change)
                gaps["slope_floor"].append(-change - (k - strikes[i - 1]))
            if 0 < i < len(row) - 1:
                left = k - strikes[i - 1]
                right = strikes[i + 1] - k
                chord = (right * row[i - 1] + left * row[i + 1]) / (left + right)
                gaps["convexity"].append(value - chord)
            if t:
                gaps["calendar"].append(grid[t - 1][i] - value)
    return {name: {"count": sum(g > tolerance for g in values),
                   "max_gap": max([0.0, *values])}
            for name, values in gaps.items()}


def score(grid, quotes, truth):
    observed, hidden = [], []
    covered = 0
    for row, quoted, clean in zip(grid, quotes, truth):
        for value, q, target in zip(row, quoted, clean):
            if q is None:
                hidden.append((value - target) ** 2)
            else:
                observed.append((value - target) ** 2)
                covered += q.bid - 1e-7 <= value <= q.ask + 1e-7
    return {"violations": violations(STRIKES, grid),
            "observed_rmse": math.sqrt(sum(observed) / len(observed)),
            "held_out_rmse": math.sqrt(sum(hidden) / len(hidden)),
            "inside_spread": covered, "observed": len(observed), "held_out": len(hidden)}


def experiment(seed):
    truth, quotes = simulate(seed)
    start = time.perf_counter()
    baseline = interpolate(STRIKES, quotes)
    repaired, sweeps = project(STRIKES, baseline)
    elapsed = time.perf_counter() - start
    return {"seed": seed, "strikes": STRIKES, "expiries_years": EXPIRIES,
            "quotes": [[vars(q) if q else None for q in row] for row in quotes],
            "truth": truth, "baseline_prices": baseline, "repaired_prices": repaired,
            "baseline": score(baseline, quotes, truth), "repaired": score(repaired, quotes, truth),
            "sweeps": sweeps, "fit_ms": elapsed * 1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1, help="consecutive seeds")
    parser.add_argument("--output", type=Path, help="write a new JSON report")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    results = [experiment(seed) for seed in range(args.seed, args.seed + args.runs)]
    print(f"Seeds {args.seed} to {args.seed + args.runs - 1} | {args.runs} surfaces")
    for method in ("baseline", "repaired"):
        scores = [result[method] for result in results]
        print(f"{method}: mean held-out RMSE {sum(s['held_out_rmse'] for s in scores)/args.runs:.5f}"
              f" | mean observed RMSE {sum(s['observed_rmse'] for s in scores)/args.runs:.5f}"
              f" | inside spread {sum(s['inside_spread'] for s in scores)}/{sum(s['observed'] for s in scores)}")
        for name in scores[0]["violations"]:
            checks = [s["violations"][name] for s in scores]
            print(f"  {name}: {sum(c['count'] for c in checks)} violations"
                  f" | max gap {max(c['max_gap'] for c in checks):.3g}")
    wins = sum(r["repaired"]["held_out_rmse"] < r["baseline"]["held_out_rmse"] for r in results)
    print(f"Held-out improvement: {wins}/{args.runs} | mean fit time "
          f"{sum(r['fit_ms'] for r in results)/args.runs:.2f} ms"
          f" | max sweeps {max(r['sweeps'] for r in results)}")
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(results, file, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    main()
