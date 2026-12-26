"""Simulated ride market: zones x hours. Drivers accept a ride more often when pay is higher. The true rule is known."""
import numpy as np, pandas as pd
ZONES, HOURS = 40, 24
def zones(seed=11):
    r = np.random.default_rng(seed)
    return pd.DataFrame(dict(zone=np.arange(ZONES), base=r.uniform(20, 160, ZONES), fare=r.uniform(11, 26, ZONES),
                             a=r.uniform(-1.6, -0.2, ZONES), b=r.uniform(1.2, 3.2, ZONES)))        # accept = sigmoid(a + b*(pay_share-0.6)*5)
def accept(z, share): return 1 / (1 + np.exp(-(z.a.values + z.b.values * (share - 0.6) * 5)))
def history(z, days=60, seed=12):
    r = np.random.default_rng(seed); rows = []
    for d in range(days):
        for h in range(HOURS):
            peak = 1 + 0.9 * np.exp(-((h - 8) ** 2) / 6) + 1.2 * np.exp(-((h - 18) ** 2) / 8); wk = 1.15 if d % 7 in (4, 5) else 1.0
            lam = z.base.values * peak * wk / 10; rain = r.random() < 0.12
            rows.append(pd.DataFrame(dict(day=d, hour=h, zone=z.zone.values, dow=d % 7, rain=int(rain), requests=r.poisson(lam * (1.25 if rain else 1)))))
    return pd.concat(rows, ignore_index=True)
def did_panel(z, share_ctrl, share_trt, treated, days_pre=21, days_post=21, seed=13):
    """Daily completed rides per zone; treated zones switch to the new pay shares after day `days_pre`."""
    r = np.random.default_rng(seed); rows = []; daily = z.base.values * 2.4
    p0 = accept(z, share_ctrl); p1 = accept(z, share_trt)
    for d in range(days_pre + days_post):
        post = d >= days_pre; trend = 1 + 0.004 * d; p = np.where(post & treated, p1, p0)
        req = r.poisson(daily * trend); done = r.binomial(req, p)
        rows.append(pd.DataFrame(dict(day=d, zone=z.zone.values, treated=treated.astype(int), post=int(post), completed=done)))
    truth = float(100 * np.log((daily * p1)[treated].sum() / (daily * p0)[treated].sum()))   # true change in completed rides, treated zones
    return pd.concat(rows, ignore_index=True), truth
