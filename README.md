# Dynamic Ride Pricing Simulator with Causal Evaluation

![tests](https://github.com/VishalWarke29/ride-pricing/actions/workflows/tests.yml/badge.svg)

A simulated ride market where driver pay is set by optimization and the result is then checked the way a real launch would be: with a controlled roll-out and a difference-in-differences read-out. The market's true response is known, so the read-out can be checked against it.

Status: built and run on 2026-12-25. The numbers below are measured.

Stack: Python, cvxpy, XGBoost, pandas, pytest

## How it works

- Simulate: 40 zones, each with its own demand, fare and driver response to pay. 60 days of hourly requests (57,600 rows) with rush hours, weekends and rain.
- Forecast: XGBoost predicts requests per zone and hour; it is compared with a zone-average baseline on the last 7 days.
- Optimize: cvxpy picks a driver pay share per zone to complete the most rides, subject to a 20% margin floor and the same total payout share as flat pay (62%).
- Roll out: half the zones switch to the new pay after 21 days; the other half stay on flat pay.
- Read out: difference-in-differences on the daily gap between the two halves, with a bootstrap interval, compared with the true effect.
- Placebo: the same read-out when nothing changed must find nothing.

## Run it

1. Clone this repo and open the folder.
2. pip install cvxpy xgboost pandas pytest
3. Run ./run.sh. Read out/results.json.

## Measured results (From ./run.sh on a 2-core machine, about 2 seconds.)

| What | Result |
|---|---|
| Forecast error (mean absolute) | 2.85 requests against 4.17 for the baseline (32% lower) |
| Completed rides per day, flat pay | 4,304 |
| Completed rides per day, optimized pay | 4,462 (+3.66%) |
| Payout share of revenue | 62.0% before and after (same budget) |
| Lowest margin in any zone | 30% (floor is 20%) |
| Difference-in-differences estimate | +5.94% completed rides in the treated zones (95% interval 4.06 to 7.78) |
| True effect in those zones | +5.47% (inside the interval) |
| Placebo estimate | +1.2% (interval -0.74 to 3.13, includes zero) |
| Tests | 10 passed |

## Files

- `src/sim.py`: The simulated market, the demand history and the roll-out panel
- `src/pipeline.py`: Forecast, optimizer, difference-in-differences, report
- `tests/test_pipeline.py`: 10 tests
- `run.sh`: Runs the tests, then the pipeline

## Limits

- The market is simulated. It is not real ride data.
- The optimizer is given each zone's true driver response. A real system would have to estimate it first.
 Do not list DoWhy for this project.

## Reproduce

Every number above comes from running `./run.sh`. The output of that run is in `out/`.

## License

MIT
