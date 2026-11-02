# Nonsecret settings come from config.json; Alpaca keys come from .env
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_settings(path=None):
    path = path or os.environ.get('NEWS_SIGNAL_CONFIG', ROOT / 'config.json')
    return json.loads(Path(path).read_text())


def resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_sector_map(path):
    # Latest GICS sector per ticker, codes kept as strings ('10', '45', ...)
    df = pd.read_csv(path, dtype=str).sort_values('fromdate')
    df = df.drop_duplicates('tic', keep='last')
    return dict(zip(df['tic'], df['gsector']))


def alpaca_keys(env_files=('.env',)):
    from dotenv import load_dotenv

    # Earlier files win; load_dotenv never overrides a value already set
    for name in env_files:
        load_dotenv(resolve(name))
    key = os.environ.get('ALPACA_API_KEY')
    secret = os.environ.get('ALPACA_SECRET_KEY')
    if not key or not secret:
        raise RuntimeError('Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env')
    return key, secret
