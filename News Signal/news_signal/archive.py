# Forward-only feeds (RSS, Yahoo) carry recent items, so each pull is
# appended to a local CSV that grows into history
import pandas as pd


def append_archive(frames, path):
    if path.exists():
        frames = [*frames, pd.read_csv(path, keep_default_na=False)]
    archive = pd.concat(frames, ignore_index=True)
    archive['id'] = archive['id'].astype(str)
    archive['created_at'] = pd.to_datetime(archive['created_at'], utc=True)
    archive = archive.drop_duplicates('id').sort_values('created_at')
    path.parent.mkdir(parents=True, exist_ok=True)
    archive.to_csv(path, index=False)
    return archive.reset_index(drop=True)
