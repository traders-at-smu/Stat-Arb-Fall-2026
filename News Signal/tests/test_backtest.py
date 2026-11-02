import numpy as np
import pandas as pd
from news_signal.backtest import performance, run_backtest

DATES = pd.date_range('2026-01-05', periods=500, freq='B')


def market():
    rng = np.random.default_rng(3)
    spy = pd.Series(rng.normal(0, 0.01, len(DATES)), index=DATES)
    etf = pd.DataFrame({
        'XLE': 1.5 * spy + rng.normal(0, 0.003, len(DATES)),
        'XLF': 0.8 * spy + rng.normal(0, 0.003, len(DATES)),
    })
    return etf, spy


def test_weights_are_applied_to_next_session_return():
    etf, spy = market()
    w = pd.DataFrame(0.0, index=DATES, columns=etf.columns)
    w.iloc[10, 0] = 1.0
    betas = pd.DataFrame(0.0, index=DATES, columns=etf.columns)
    out = run_backtest(w, etf, spy, betas, cost_bps=0)
    assert out['gross'].iloc[10] == 0
    assert out['gross'].iloc[11] == etf['XLE'].iloc[11]


def test_true_beta_hedge_removes_market_exposure():
    etf, spy = market()
    w = pd.DataFrame({'XLE': 0.5, 'XLF': 0.5}, index=DATES)
    hedged = pd.DataFrame({'XLE': 1.5, 'XLF': 0.8}, index=DATES)
    unhedged = hedged * 0
    good = performance(run_backtest(w, etf, spy, hedged, 0)['net'], spy)
    bad = performance(run_backtest(w, etf, spy, unhedged, 0)['net'], spy)
    assert abs(good['beta_to_spy']) < 0.05
    assert bad['beta_to_spy'] > 1.0


def test_costs_charge_both_legs_of_turnover():
    etf, spy = market()
    w = pd.DataFrame(0.0, index=DATES, columns=etf.columns)
    w.iloc[5:, 0] = 1.0
    betas = pd.DataFrame(1.0, index=DATES, columns=etf.columns)
    out = run_backtest(w, etf, spy, betas, cost_bps=10)
    assert out['turnover'].iloc[6] == 2.0
    assert np.isclose(out['cost'].iloc[6], 2.0 * 10 / 1e4)
    assert np.isclose(out['net'].sum(), out['gross'].sum() - 0.002)
