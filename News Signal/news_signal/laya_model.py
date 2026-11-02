# Open-source stand-in for Jev: Convai's Laya runs locally (GPU if present)
# with the same question types and answer format, so questions, parsing and
# the shared score schema are reused unchanged. No per-token cost.
import pandas as pd

from news_signal.jev import build_questions, jev_text, parse_answer


def load_agent(cfg):
    import laya
    import torch

    # Fail loudly rather than fall back to CPU when a GPU was asked for
    if cfg['device'].startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but torch cannot see a GPU')
        print(f'laya on {torch.cuda.get_device_name(cfg["device"])}')
    return laya.load(cfg['model'], device=cfg['device'])


def score_articles_local(articles, agent, sectors, cfg, cache_path, norm_cfg,
                         flush_every=20000):
    # Resumable like the Jev scorer: cached ids are skipped
    done = (pd.read_csv(cache_path, dtype={'id': str})
            if cache_path.exists() else pd.DataFrame({'id': []}))
    todo = articles[~articles['id'].astype(str).isin(done['id'])]
    questions = build_questions(sectors, cfg)
    ids, texts = todo['id'].astype(str).tolist(), jev_text(todo, norm_cfg)
    for i in range(0, len(texts), flush_every):
        answers = agent.predict_batch(texts[i:i + flush_every], questions,
                                      batch_size=cfg['batch_size'],
                                      sort_by_length=True)
        rows = [{'id': art_id, **parse_answer(body, cfg)}
                for art_id, body in zip(ids[i:i + flush_every], answers)]
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(cache_path, index=False)
        print(f'laya scored {min(i + flush_every, len(texts))}/{len(texts)}')
    return done
