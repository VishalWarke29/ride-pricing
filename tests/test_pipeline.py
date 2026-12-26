import numpy as np, pytest
from src.sim import zones, accept, history, did_panel
from src.pipeline import optimise, did, run, GRID
@pytest.fixture(scope='module')
def res(): return run()
def test_accept_rises_with_pay():
    z = zones(); assert (accept(z, np.full(len(z), 0.8)) > accept(z, np.full(len(z), 0.5))).all()
def test_history_shape(): h = history(zones(), days=3); assert len(h) == 3 * 24 * 40 and (h.requests >= 0).all()
def test_optimiser_respects_margin_and_grid():
    z = zones(); s, st = optimise(z, np.full(len(z), 100.0)); assert st == 'optimal' and s.max() <= 0.80 + 1e-6 and s.min() >= GRID[0] - 1e-6
def test_optimiser_respects_budget(res): assert res['payout_share_optimised'] <= 0.62 + 1e-3
def test_optimised_beats_flat(res): assert res['completed_optimised'] >= res['completed_flat']
def test_forecast_beats_naive(res): assert res['forecast_mae'] < res['naive_mae']
def test_did_recovers_truth(res): assert res['ci_covers_truth']
def test_placebo_finds_nothing(res): assert res['placebo_ci_covers_zero']
def test_did_zero_when_no_change():
    z = zones(); tr = np.arange(len(z)) % 2 == 0; p, truth = did_panel(z, np.full(len(z), .6), np.full(len(z), .6), tr); assert truth == 0
def test_run_is_repeatable(res): assert run()['completed_optimised'] == res['completed_optimised']
