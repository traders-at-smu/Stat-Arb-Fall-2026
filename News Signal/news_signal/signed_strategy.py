# Directional news book: long positive tone, short negative tone, each name
# hedged on its own (abnormal returns), with no cross-sectional demeaning so
# a broad drift in the tone direction is kept. Optional strength sizing,
# trailing tone centering and a regime switch on the book's own track record.
import numpy as np
import pandas as pd

from news_signal.equity_strategy import book_pnl, cohort_weights


def centered_tone(events, window):
    # Tone minus the trailing mean of earlier sessions' average tone; the
    # first session has no history and sits at zero
    daily = events.groupby('session')['tone'].mean()
    offset = daily.rolling(window, min_periods=1).mean().shift(1)
    out = events['tone'] - events['session'].map(offset)
    return out.fillna(0.0).to_numpy()


def run_signed(events, abnormal, cfg):
    events = events.dropna(subset=['tone']).copy()
    tone = (centered_tone(events, cfg['center_window'])
            if cfg['center'] == 'trailing' else events['tone'].to_numpy())
    events['score'] = np.sign(tone) * np.abs(tone) ** cfg['size_power']
    weights = cohort_weights(events, abnormal.index, list(abnormal.columns),
                             cfg['hold_sessions'], cfg['min_names'],
                             demean=False)
    return book_pnl(weights, abnormal, cfg['cost_bps'])


def regime_switch(frame, window, cost_bps):
    # Trade with the news while the book's trailing P&L is positive, against
    # it otherwise; a flip turns over twice the gross book
    trailing = frame['net'].rolling(window).sum().shift(1)
    direction = np.sign(trailing).replace(0, 1).fillna(1.0)
    flips = direction.diff().abs().fillna(0.0)
    return (direction * frame['net']
            - flips * frame['gross_exposure'] * cost_bps / 1e4)


def signed_grid(events_by_bench, abnormal_by_bench, cfg):
    daily = {}
    for bench, events in events_by_bench.items():
        start = events['session'].min()
        for center in cfg['centers']:
            for power in cfg['powers']:
                for hold in cfg['holds']:
                    run = run_signed(events, abnormal_by_bench[bench], {
                        'hold_sessions': hold, 'min_names': cfg['min_names'],
                        'center': center, 'size_power': power,
                        'center_window': cfg['center_window'],
                        'cost_bps': cfg['cost_bps']})
                    run = run[run.index > start]
                    for window in cfg['regime_windows']:
                        key = f'{bench}_{center}_p{power}_h{hold}_r{window}'
                        daily[key] = (run['net'] if not window else
                                      regime_switch(run, window,
                                                    cfg['cost_bps']))
    return pd.DataFrame(daily)
