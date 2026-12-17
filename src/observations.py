"""Loading, camera noise and frame sampling shared by the selected fits."""
import numpy as np
import pandas as pd

from paths import PUBLIC


def load_examples():
    """Read labeled movies in the same observation order used for evaluation."""
    root = PUBLIC / "examples_bonds"
    manifest = pd.read_csv(root / "movies.csv").set_index("movie_id", verify_integrity=True)
    movies = {}
    for name in manifest.index:
        frame = pd.read_parquet(root / "tracks" / f"{name}.parquet")
        movies[name] = frame.sort_values(["track_id", "frame"]).reset_index(drop=True)
    return movies, manifest


D1_TO_ANCHOR = 1 / 0.824  # mean ratio in the three movies with known D_anchor


def camera_error(frame):
    """Position error makes consecutive steps anticorrelated by minus its variance."""
    track, at = frame.track_id.to_numpy(), frame.frame.to_numpy()
    step = np.diff(frame[['x_um', 'y_um']].to_numpy(float), axis=0)
    ok = (np.diff(track) == 0) & (np.diff(at) == 1)
    both = ok[1:] & ok[:-1]
    return np.sqrt(max(-(step[1:] * step[:-1]).sum(axis=1)[both].mean() / 2, 0))


def thin(frame, keep=5):
    f = frame[frame.frame % keep == 0]
    f = f.assign(frame=f.frame // keep)
    return f[f.groupby('track_id').frame.transform('size') >= 5].reset_index(drop=True)
