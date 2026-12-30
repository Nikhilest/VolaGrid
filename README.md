# Arbitrage-Constrained Options Surface Repair

*Repository identifier: VolaGrid · Version 1*

An offline experiment in repairing synthetic European call prices. The inputs are noisy bid/ask pairs with missing strikes. The outputs are a linear interpolation baseline, a jointly constrained grid, and an audit of both against known clean prices. All prices are per unit of the underlying in arbitrary currency units.

This AI-assisted V1 uses synthetic data throughout. The results describe this simulation only.

## Run locally

Run these commands from the repository root with Python 3.11 or newer. Tested on Python 3.14.2. Only the standard library is used. Substitute `python3` if needed.

```text
python -B volagrid.py
python -B -m unittest -v
python -B volagrid.py --seed 0 --runs 100
python -B volagrid.py --seed 70 --output seed70.json
```

The default seed is 42. Each run starts an independent random generator. The optional output is a JSON array with one record per seed. Choose a new filename each time. Exclusive creation protects existing reports. The included seed42.json and benchmark.json contain the original runs. To repeat the benchmark without writing files, use the third Python command above. Runtime varies by machine and workload.

## What the experiment measures

- Spot is 100. Rates and dividends are zero. The underlying is a risk-neutral martingale. At time zero choose volatility 17% with probability 0.7 or 38% with probability 0.3 and retain that regime across maturities. The clean price is the corresponding weighted average of Black–Scholes calls. The common regime makes the four expiries consistent.
- Each surface has 13 unevenly spaced strikes and four expiries from 0.125 to 1 year. Each row hides three random interior strikes. The remaining prices receive Gaussian noise with standard deviation equal to the half-spread, 0.06 + 0.006 × |strike − 100|. A 10% chance of a signed 1.5-unit shock adds outliers. Centers and bids are floored at zero and quotes are rounded to cents.
- The baseline uses quoted midpoints and linearly interpolates missing values in strike. Neither method sees the clean prices. The solver projects the entire baseline, including interpolated values, onto the feasible set. Each grid point gets equal weight.
- RMSE is computed against clean prices separately for observed and hidden positions. The summary averages per-surface RMSEs. Spread coverage counts fitted prices inside the original interval with a 1e-7 allowance. The baseline has full coverage by construction.
- An independent audit counts local breaches larger than 1e-7 price units. The maximum gap includes smaller residuals. A single bad quote can trigger several checks.

## Why the optimization works

For a call, the payoff max(S_T − K, 0) is decreasing and convex in K with slopes between −1 and 0. Taking expectations preserves those properties. The martingale assumption and conditional Jensen inequality imply that expected call payoffs cannot decrease with maturity at a fixed strike.

For each row of prices C, impose intrinsic value ≤ C ≤ 100, successive slopes in [−1, 0], and nondecreasing slopes. The middle value of any adjacent triple must be below or on the chord through its neighbors. The chord weights depend on the strike gaps. Across consecutive maturities impose C_later ≥ C_earlier at every strike.

The fit minimizes half the sum of squared changes from the baseline. All constraints are linear, and the intrinsic-value grid is feasible. Strict convexity gives a unique nearest grid. Each constraint has the form a·x ≤ b. Dykstra's algorithm retains one scalar correction per constraint. For an old correction u, compute v = max(0, u + (a·x − b)/‖a‖²), then update x by (u − v)a and store v. These corrections distinguish nearest-point projection from simply cycling through feasibility checks.

The solver requires both the largest correction change and the worst inequality residual to be at most 1e-8. It raises an error after 20,000 sweeps. The tests include a known three-strike projection, reversed calendars, irregular spacing, bad inputs, a small perturbation and a replay of the stored fixture.

## Measured results

Seeds 0–99, 100 surfaces, 4,000 observed prices and 1,200 held-out prices.

| Metric | Linear baseline | Constrained |
|---|---:|---:|
| Mean held-out RMSE | 0.47914 | 0.43277 |
| Mean observed RMSE | 0.48982 | 0.32356 |
| Bounds violations | 238 | 0 |
| Increasing strike-price pairs | 271 | 0 |
| Slopes below −1 | 242 | 0 |
| Convexity violations | 626 | 0 |
| Calendar violations | 379 | 0 |
| Within bid/ask | 4,000 | 2,939 |

The repair improved held-out RMSE on 83 seeds and worsened it on 10. Seed 70 had the largest deterioration, about 0.0179 price units. The mean time for interpolation plus projection was 70.24 ms per surface, with a median of 55.07 ms and a maximum of 850 sweeps. Timing excludes simulation, scoring and file writing. These are local measurements.

## Limitations and next steps

The shape checks apply to the modeled grid. Linear interpolation in strike and then maturity preserves these inequalities inside the common rectangle. The model leaves extrapolation, tail conditions and smooth density recovery open. It assumes synchronized calls, known spot, common strikes and zero carry. The midpoints enter the objective, while spreads serve as diagnostics. The 1,061 outside-spread fits do not establish that those intervals were jointly infeasible.

The next experiment should compare equal weights with a spread-aware objective and explicitly measure feasibility of the quote bands. Then test different generators, missing strike blocks and maturity gaps. For nonzero carry, derive forward normalization before changing the calendar checks. This is a simulation for studying valuation-data quality.

Related reading

- [Cohen, Reisinger and Wang on bid/ask-aware repair](https://arxiv.org/abs/2008.09454)
- [Gatheral and Jacquier on calendar and butterfly conditions in implied variance](https://arxiv.org/abs/1204.0646)
