"""Make an offline track viewer. Real data stays in the local output directory."""
from pathlib import Path
import argparse
import json
import numpy as np

from phase1_hmm import (PROJECT, PUBLIC, Params, Tracks, fit_labeled, fit_unlabeled,
                         load_examples, posterior)
from phase1_simulator import Movie, simulate_movie


def encode(frame, gamma):
    pred = gamma.argmax(1) + 1
    encoded = {}
    for tid, rows in frame.groupby("track_id", sort=True):
        ix = rows.index.to_numpy()
        encoded[int(tid)] = [rows.frame.astype(int).tolist(), rows.bonds.astype(int).tolist(),
                             pred[ix].tolist(), np.round(gamma[ix].max(1), 3).tolist(),
                             rows.x_um.round(3).tolist(), rows.y_um.round(3).tolist()]
    return encoded


def example():
    result = {}
    for sites in [6, 18]:
        m = Movie(kon=.08/sites, kloss=.012, D1=.45, alpha=.83, landings=12, N=sites, n_frames=600)
        frame, _ = simulate_movie(m, np.random.default_rng(320 + sites))
        frame = frame.sort_values(["track_id","frame"]).reset_index(drop=True)
        p = Params(D1=m.D1, alpha=m.alpha, kon=m.kon, kloss=m.kloss,
                   start=np.eye(sites)[0], N=sites, spread=m.D_spread, noise=m.noise)
        gamma = posterior(p, Tracks(frame, m.dt, m.n_frames))[0]
        result[f"Simulated · {sites} sites"] = encode(frame, gamma)
    return result


def real():
    movies, manifest = load_examples()
    result = {}
    for movie, frame in movies.items():
        train = {m:f for m,f in movies.items() if m != movie}
        cache = PROJECT / ".bayes-cache" / f"{movie}_from_{'_'.join(train)}.npz"
        if cache.exists():
            with np.load(cache) as z:
                gamma = z["gamma"]
        else:
            info = manifest.loc[movie]
            tracks = Tracks(frame, info.dt_s, info.n_frames)
            gamma = posterior(fit_unlabeled(fit_labeled(train, manifest), tracks), tracks)[0]
        if gamma.shape != (len(frame),6) or not np.allclose(gamma.sum(1), 1):
            raise ValueError(f"Invalid posterior for {movie}")
        result[movie] = encode(frame,gamma)
    return result


def write_viewer(path, simulated=False):
    data = example() if simulated else real()
    raw = json.dumps(data, separators=(",",":"), allow_nan=False).replace("<", r"\u003c")
    title = "Simulated tracks · illustrative parameters" if simulated else "Labeled examples · held-out predictions"
    template = Path(__file__).with_name("viewer.html").read_text()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("{{KIND}}",title).replace("{{DATA}}",raw))
    print(path, sum(map(len,data.values())), "tracks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    write_viewer(PROJECT / ("demo.html" if args.demo else "tracks.html"),args.demo)
