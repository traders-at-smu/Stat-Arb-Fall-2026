# Turns scored articles into daily sector scores and target ETF weights
import numpy as np


def sector_scores(scored, sessions, sectors):
    # Daily sums of P(sector) * tone and of P(sector), one column per sector
    probs = scored[sectors]
    num = probs.mul(scored['tone'], axis=0).groupby(scored['session']).sum()
    den = probs.groupby(scored['session']).sum()
    return (num.reindex(sessions, fill_value=0.0),
            den.reindex(sessions, fill_value=0.0))


def target_weights(num, den, halflife, min_weight, purge, demean):
    # Exponentially weighted average tone per sector; sectors with too
    # little recent news sit out. Purging removes each sector's own
    # historical average tone, a crude analog of the paper's "pure news".
    num_s = num.ewm(halflife=halflife, adjust=False).mean()
    den_s = den.ewm(halflife=halflife, adjust=False).mean()
    active = den_s >= min_weight
    score = (num_s / den_s.where(active)).astype(float)
    if purge:
        score = score - score.expanding().mean().shift(1).fillna(0.0)
    if demean:
        score = score.sub(score.mean(axis=1), axis=0)
    score = score.where(active, 0.0)
    gross = score.abs().sum(axis=1).replace(0, np.nan)
    return score.div(gross, axis=0).fillna(0.0)
