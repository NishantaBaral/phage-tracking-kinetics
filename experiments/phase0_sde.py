"""Compare the shape of within-count MSD curves on three held-out movies."""
from phase0_baseline import DATA, PROJECT
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls

LAGS = np.arange(1, 17)
MODELS = ('Brownian', 'OU', 'Brownian + OU')
TAUS = np.geomspace(0.25, 256., 101)


def stable_msd(frame, dt):
    """Identical origins for every lag. Require a full gap-free constant-label window."""
    xy = frame[['x_um', 'y_um']].to_numpy(dtype=float)
    new_run = frame.track_id.diff().ne(0) | frame.frame.diff().ne(1) | frame.bonds.diff().ne(0)
    run = new_run.cumsum().to_numpy()
    horizon = LAGS[-1]
    origins = np.flatnonzero(run[:-horizon] == run[horizon:])
    counts = frame.bonds.to_numpy()[origins]
    rows = []
    for k in np.unique(counts):
        start = origins[counts == k]
        for lag in LAGS:
            delta = xy[start + lag] - xy[start]
            rows.append((k, lag * dt, len(start), (delta ** 2).sum(axis=1).mean()))
    return pd.DataFrame(rows, columns=['count', 'lag_s', 'origins', 'msd_um2'])


def fit_curve(t, y, model):
    # Independent position error contributes a constant to positive-lag MSD.
    # OU coefficient is its initial MSD slope. Brownian + OU assumes independent motion.
    best = None
    for tau in ([None] if model == 'Brownian' else TAUS):
        columns = [np.ones_like(t)]
        if model in ('Brownian', 'Brownian + OU'):
            columns.append(t)
        if tau is not None:
            columns.append(-tau * np.expm1(-t / tau))
        basis = np.column_stack(columns)
        coef, residual = nnls(basis / y[:, None], np.ones(len(t)))
        if best is None or residual < best[0]:
            best = residual, basis @ coef, tau
    return best[1], best[2]


def main():
    manifest = pd.read_csv(DATA / 'movies.csv').set_index('movie_id')
    if manifest.dt_s.nunique() != 1:
        raise ValueError('Comparing matched lags requires common frame spacing.')
    summaries = []
    for movie, row in manifest.iterrows():
        frame = pd.read_parquet(DATA / 'tracks' / f'{movie}.parquet').sort_values(['track_id', 'frame'])
        summaries.append(stable_msd(frame, row.dt_s).assign(movie=movie))
    obs = pd.concat(summaries, ignore_index=True)
    obs['relative_msd'] = obs.msd_um2 / obs.groupby(['movie', 'count']).msd_um2.transform('first')
    predictions = []
    for (movie, count), held in obs.groupby(['movie', 'count']):
        train = obs[(obs.movie != movie) & (obs['count'] == count)]
        train_curve = train.groupby('lag_s').relative_msd.mean()
        t = train_curve.index.to_numpy()
        assert np.array_equal(t, held.lag_s.to_numpy())
        for model in MODELS:
            fit, tau = fit_curve(t, train_curve.to_numpy(), model)
            normalized = fit / fit[0]
            result = held.assign(model=model, predicted_ratio=normalized, fitted_tau_s=np.nan if tau is None else tau)
            result['abs_fractional_error'] = abs(normalized / result.relative_msd - 1)
            predictions.append(result)
    results = pd.concat(predictions, ignore_index=True)
    results.to_csv(PROJECT / 'phase0_sde_curves.csv', index=False)
    scored = results[results.lag_s > results.lag_s.min()]
    print(scored.pivot_table(index='model', columns='movie', values='abs_fractional_error'))
    print(scored.groupby('model').abs_fractional_error.mean())
    print(obs[obs.lag_s == obs.lag_s.max()].groupby('movie').relative_msd.agg(['min','median','max']))
    print('Total eligible origins', obs[obs.lag_s == obs.lag_s.min()].origins.sum())
    fig, axes = plt.subplots(1, len(manifest), figsize=(11.5, 4), sharex=True, sharey=True, layout='constrained')
    for ax, movie in zip(axes, manifest.index):
        measured = obs[obs.movie == movie]
        for count, group in measured.groupby('count'):
            ax.plot(group.lag_s, group.relative_msd, marker='.', label=str(count))
        times = np.sort(measured.lag_s.unique())
        ax.plot(times, times / times[0], '--', color='#252525', lw=1.4, label='Free diffusion')
        ax.set(title=movie, xlabel='Lag (s)', xticks=[1, 4, 8, 12, 16])
    axes[0].set_ylabel('MSD relative to the one-second MSD')
    axes[-1].legend(title='Reference count', fontsize=8)
    fig.suptitle('Observed motion during constant-count intervals')
    fig.savefig(PROJECT / 'phase0_sde.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
