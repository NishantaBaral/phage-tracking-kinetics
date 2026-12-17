"""Do steps remember earlier steps? Decides whether an autoregressive HMM could help.
Real labeled movies only.

    python phase1_memory_test.py

Steps are scaled by the known count and by each particle's own speed, so a memoryless
Brownian particle leaves independent values with variance one.
"""
from paths import PROJECT
from phase0_kl_mixture import load_examples
import numpy as np
import pandas as pd

LAGS = 5


def scaled_steps(frame):
    d = frame[['x_um', 'y_um']].diff().where(frame.stable).to_numpy()
    r2 = pd.Series((d ** 2).sum(axis=1), index=frame.index).where(frame.stable)
    u = r2 / r2.groupby(frame.bonds).transform('mean')
    own = u.groupby(frame.track_id).transform('mean')
    size = u.groupby(frame.track_id).transform('count')
    scale = np.sqrt(r2.groupby(frame.bonds).transform('mean') * own / 2).where(size >= 50).to_numpy()
    return d / scale[:, None], (u / own - 1).where(size >= 50).to_numpy()


def lagged(v, frame, lag):
    """Value 'lag' frames earlier in the same track, blank if any frame between is missing."""
    ok = (frame.track_id.to_numpy()[lag:] == frame.track_id.to_numpy()[:-lag]) & \
         (frame.frame.to_numpy()[lag:] - frame.frame.to_numpy()[:-lag] == lag)
    out = np.full_like(v, np.nan)
    out[lag:][ok] = v[:-lag][ok]
    return out


def correlation(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.mean(a[ok] * b[ok]) / np.sqrt(np.mean(a[ok] ** 2) * np.mean(b[ok] ** 2)), 1 / np.sqrt(ok.sum())


def main():
    movies, _ = load_examples()
    data, rows = {}, []
    for name, frame in movies.items():
        z, e = scaled_steps(frame)
        past = [lagged(z, frame, j) for j in range(1, LAGS + 1)]
        for j in range(1, LAGS + 1):
            c, s = correlation(z.ravel(), past[j - 1].ravel())
            m, ms = correlation(e, lagged(e, frame, j))
            rows.append(dict(movie=name, what='all counts', lag=j, direction=c, size=m, se=s, size_se=ms))
        k = frame.bonds.to_numpy()
        for count in range(1, 7):
            c, s = correlation(z[k == count].ravel(), past[0][k == count].ravel())
            rows.append(dict(movie=name, what=f'{count} bonds', lag=1, direction=c, se=s))
        # One row per coordinate for the autoregressive fits.
        X, y = np.stack(past, axis=-1).reshape(-1, LAGS), z.ravel()
        ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
        data[name] = X[ok], y[ok]
    table = pd.DataFrame(rows)
    table.to_csv(PROJECT / 'phase1_memory_test.csv', index=False)
    print('Link between a step and an earlier one: direction, and size\n')
    print(table[table.what.eq('all counts')].round(4).to_string(index=False))
    print('\nDirection link to the previous step, by count (standard error)\n')
    t = table[table.what.ne('all counts')]
    print((t.direction.round(4).astype(str) + ' (' + t.se.round(4).astype(str) + ')').groupby([t.what, t.movie]).first().unstack().to_string())

    print('\nAutoregressive models fitted on two movies: share of step variance predicted in the third')
    out = {}
    for name in data:
        X = np.concatenate([data[m][0] for m in data if m != name])
        y = np.concatenate([data[m][1] for m in data if m != name])
        Xt, yt = data[name]
        out[name] = {f'AR({p})': 1 - ((yt - Xt[:, :p] @ np.linalg.lstsq(X[:, :p], y, rcond=None)[0]) ** 2).sum() / (yt ** 2).sum()
                     for p in range(1, LAGS + 1)}
    print((100 * pd.DataFrame(out)).round(4).to_string(), '(percent)')

    print('\nMean leftover step size around a bond change, percent (standard error)')
    res = {}
    for name, frame in movies.items():
        _, e = scaled_steps(frame)
        joined = (frame.track_id.diff().eq(0) & frame.frame.diff().eq(1)).to_numpy()
        run = np.cumsum(~joined)
        change = np.flatnonzero(joined & (frame.bonds.diff() != 0).to_numpy())
        for off in (-3, -2, -1, 1, 2, 3):
            at = change + off
            at = at[(at >= 0) & (at < len(e))]
            src = at - off
            v = e[at[run[at] == run[src]]]
            v = v[np.isfinite(v)]
            res.setdefault(name, {})[f'{off:+d} s'] = f'{100 * v.mean():.2f} ({100 * v.std() / np.sqrt(len(v)):.2f})'
    print(pd.DataFrame(res).to_string())


if __name__ == '__main__':
    main()
