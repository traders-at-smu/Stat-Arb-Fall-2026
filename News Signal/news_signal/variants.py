# Alternative article scorings that all feed the same sector signal:
#   bow          walk-forward bag-of-words router and tone
#   jev          Jev's zero-shot sector probabilities and tone
#   jev_novelty  Jev tone scaled by how new the information is, in the
#                spirit of the paper's "pure news"
#   jev_topic    Jev tone signed by topic, so topics prone to overreaction
#                trade against the news instead of with it
import pandas as pd


def signal_variants(bow, jev, sectors, jev_cfg):
    out = {'bow': bow}
    if jev is None or jev.empty:
        return out
    rows = jev.index.intersection(bow.index)
    jev = jev.loc[rows]
    base = pd.DataFrame({s: jev[f'jev_{s}'] for s in sectors}, index=rows)
    base['session'] = bow.loc[rows, 'session']
    weight = jev['topic'].map(jev_cfg['topic_weights']).fillna(0.0)
    tones = {
        'jev': jev['jev_tone'],
        'jev_novelty': jev['jev_tone'] * jev['novelty'],
        'jev_topic': jev['jev_tone'] * weight,
    }
    for name, tone in tones.items():
        out[name] = base.assign(tone=tone)
    return out
