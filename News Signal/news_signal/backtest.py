# Daily backtest of sector ETF weights hedged to SPY. Weights formed at the
# close of session d are held over the return of session d+1; betas are
# indexed by return date and must only use information before it.
import numpy as np
import pandas as pd


def run_backtest(weights, etf_returns, spy_returns, betas, cost_bps):
    held = weights.shift(1).fillna(0.0)
    spy_position = -(held * betas).sum(axis=1)
    gross = (held * etf_returns).sum(axis=1) + spy_position * spy_returns
    trades = held.diff().fillna(held).abs().sum(axis=1)
    trades += spy_position.diff().fillna(spy_position).abs()
    cost = trades * cost_bps / 1e4
    return pd.DataFrame({'gross': gross, 'cost': cost, 'net': gross - cost,
                         'turnover': trades, 'spy_position': spy_position})


def performance(returns, spy_returns, periods=252):
    vol = returns.std() * np.sqrt(periods)
    wealth = (1 + returns).cumprod()
    return {
        'ann_return': returns.mean() * periods,
        'ann_vol': vol,
        'sharpe': returns.mean() * periods / vol if vol > 0 else np.nan,
        'max_drawdown': (wealth / wealth.cummax() - 1).min(),
        'beta_to_spy': returns.cov(spy_returns) / spy_returns.var(),
        'corr_to_spy': returns.corr(spy_returns),
    }


def hedge_diagnostics(etf_returns, spy_returns, betas):
    # Residual size and leftover market correlation per sector ETF
    resid = etf_returns - betas.mul(spy_returns, axis=0)
    return pd.DataFrame({
        'residual_vol': resid.std() * np.sqrt(252),
        'residual_corr_to_spy': resid.corrwith(spy_returns),
    })
