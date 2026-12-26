"""Forecast demand, set driver pay by convex optimization, then check the effect with difference-in-differences."""
import json, time, numpy as np, pandas as pd, cvxpy as cp, xgboost as xgb
from .sim import zones, history, accept, did_panel
GRID = np.linspace(0.45, 0.85, 9)                      # allowed driver pay share of the fare
def forecast(hist):
    X = hist[['hour', 'zone', 'dow', 'rain']]; tr = hist.day < hist.day.max() - 6; te = ~tr
    m = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.08, tree_method='hist', n_jobs=2, random_state=0).fit(X[tr], hist.requests[tr])
    pred = m.predict(X[te]); y = hist.requests[te].values
    naive = hist[tr].groupby('zone').requests.mean().reindex(hist[te].zone).values
    return m, float(np.abs(pred - y).mean()), float(np.abs(naive - y).mean())
def optimise(z, demand, margin_floor=0.20, budget_share=0.62):
    """Pick one pay share per zone. Completed rides are concave in pay after a piecewise-linear cut, so this is a linear programme."""
    n = len(z); acc = np.stack([accept(z, np.full(n, g)) for g in GRID], 1)            # n x grid
    w = cp.Variable((n, len(GRID)), nonneg=True)                                       # convex weights over the grid
    share = w @ GRID; done = cp.multiply(demand[:, None] * acc, w).sum()
    fare = z.fare.values
    pay = cp.multiply((demand * fare)[:, None] * acc * GRID[None, :], w).sum()         # expected pay-out
    rev = cp.multiply((demand * fare)[:, None] * acc, w).sum()
    cons = [w.sum(1) == 1, share <= 1 - margin_floor, pay <= budget_share * rev]
    prob = cp.Problem(cp.Maximize(done), cons); prob.solve()
    s = np.asarray(share.value).ravel(); return np.clip(s, GRID[0], GRID[-1]), prob.status
def did(panel):
    """Difference-in-differences on the daily gap between treated and control zones (in log points x100, so about percent).
    The zones are fixed, so the interval comes from a bootstrap over days inside each period."""
    g = panel.groupby(['day', 'post', 'treated']).completed.sum().unstack('treated'); gap = (100 * np.log(g[1] / g[0])).reset_index(name='gap')
    pre = gap.gap[gap.post == 0].values; post = gap.gap[gap.post == 1].values; point = float(post.mean() - pre.mean()); r = np.random.default_rng(5)
    boots = [r.choice(post, len(post)).mean() - r.choice(pre, len(pre)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5]); return point, float(lo), float(hi)
def run(seed=11):
    t0 = time.time(); z = zones(seed); hist = history(z, seed=seed + 1); m, mae, mae_naive = forecast(hist)
    demand = hist.groupby('zone').requests.mean().values * 24
    flat = np.full(len(z), 0.62); opt, status = optimise(z, demand)
    done_flat = float((demand * accept(z, flat)).sum()); done_opt = float((demand * accept(z, opt)).sum())
    fare = z.fare.values; pay = lambda s: float((demand * accept(z, s) * fare * s).sum()); rev = lambda s: float((demand * accept(z, s) * fare).sum())
    treated = np.arange(len(z)) % 2 == 0; panel, truth = did_panel(z, flat, opt, treated, seed=seed + 2); point, lo, hi = did(panel)
    placebo, plo, phi = did(did_panel(z, flat, flat, treated, seed=seed + 3)[0])
    return dict(zones=len(z), history_rows=len(hist), forecast_mae=round(mae, 2), naive_mae=round(mae_naive, 2), solver_status=status,
                completed_flat=round(done_flat), completed_optimised=round(done_opt), completion_lift_pct=round(100 * (done_opt / done_flat - 1), 2),
                payout_share_flat=round(pay(flat) / rev(flat), 4), payout_share_optimised=round(pay(opt) / rev(opt), 4), min_margin=round(float(1 - opt.max()), 3),
                did_estimate_pct=round(point, 2), did_ci_pct=[round(lo, 2), round(hi, 2)], did_true_effect_pct=round(truth, 2), did_ci_excludes_zero=bool(lo > 0 or hi < 0), ci_covers_truth=bool(lo <= truth <= hi),
                placebo_estimate_pct=round(placebo, 2), placebo_ci_pct=[round(plo, 2), round(phi, 2)], placebo_ci_covers_zero=bool(plo <= 0 <= phi), seconds=round(time.time() - t0, 1))
if __name__ == '__main__':
    r = run(); json.dump(r, open('out/results.json', 'w'), indent=1); print('\n'.join(f'{k}: {v}' for k, v in r.items()))
