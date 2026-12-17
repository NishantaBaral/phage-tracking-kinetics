"""Turn the LPS profiles into 95% profile-likelihood ranges for kdig and koff.

    python phase1_profile_ranges.py

used = kdig * (bond-seconds / relative LPS) * theta, with theta = 1 / (LPS stock at reference level),
shared by all movies. theta is informed by the movies with known kdig, and by the rule that kdig
cannot exceed koff + kdig in any movie. Every range below profiles over theta and D1, kon, kloss.

Positions misjudge 'used': against the true counts of the three labeled movies the differences are
0.12, 0.06 and -0.01 (rms 0.08, phase1_depletion.csv). Each movie therefore gets its own unknown
error with that spread. Without it, the range for X6BIQ3 misses its known kdig.
"""
from phase1_hmm import PROJECT, PUBLIC
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

THETA = np.geomspace(3e-7, 1e-4, 500)
CUT = 1.92
SYSTEMATIC = 0.0


class Profile:
    def __init__(self, t, rel_lps):
        t = t.sort_values('used')
        self.movie, self.condition, self.a = t.movie.iloc[0], t.condition.iloc[0], t.bond_seconds.iloc[0] / rel_lps
        self.u, self.grid = t.used.to_numpy(), np.linspace(0, t.used.max(), 2000)
        self.curves = {}
        for k, v in dict(gains=t.gains, landings=t.landings, both=t.gains + t.landings).items():
            y = CubicSpline(self.u, v)(self.grid)
            self.curves[k] = y - y.max()
        self.raw = dict(self.curves)
        if SYSTEMATIC:
            y = self.curves['both']
            shift = -(self.grid[:, None] - self.grid) ** 2 / (2 * SYSTEMATIC ** 2)
            self.curves['both'] = (shift + y).max(axis=1)
            self.curves['both'] -= self.curves['both'].max()
        self.loss, self.kon = [np.interp(self.grid, self.u, t[c]) for c in ('kloss', 'kon')]

    def at(self, u, which='both'):
        """Log likelihood at any used fraction. Beyond the computed grid it is treated as ruled out."""
        return np.interp(u, self.grid, self.curves[which], right=-1e3)

    def interval(self, which):
        ok = self.grid[self.curves[which] > -CUT]
        return self.grid[self.curves[which].argmax()], ok.min(), ok.max()


def stock_evidence(known, others):
    """Log likelihood of theta from known kdig, and from kdig <= koff + kdig elsewhere."""
    total = sum((p.at(k * p.a * THETA) for p, k in known), np.zeros(len(THETA)))
    for p in others:
        allowed = p.grid[None] <= p.loss[None] * p.a * THETA[:, None]
        total = total + np.where(allowed, p.curves['both'][None], -1e3).max(axis=1)
    return total - total.max()


def kdig_profile(p, evidence):
    """Profile over theta for kdig from 0 to the fitted koff + kdig."""
    best = p.curves['both'].argmax()
    k = np.linspace(0, p.loss[best], 400)
    value = (p.at(k[:, None] * p.a * THETA) + evidence).max(axis=1)
    return k, value - value.max(), p.loss[best], p.kon[best]


def limits(x, y):
    ok = x[y > -CUT]
    return x[y.argmax()], ok.min(), ok.max()


def main():
    global SYSTEMATIC
    errors = pd.read_csv(PROJECT / 'phase1_depletion.csv').dropna(subset=['used_labels'])
    SYSTEMATIC = 0.0 if 'statistical-only' in sys.argv else np.sqrt(((errors.used - errors.used_labels) ** 2).mean())
    table = pd.read_csv(PROJECT / 'phase1_profile.csv')
    catalog = pd.read_csv(PROJECT / 'movie_catalog.csv').set_index('movie_id')
    level = {'C08': 6.0, 'C15': 0.167}
    profiles = {m: Profile(t, level.get(t.condition.iloc[0], 1.0)) for m, t in table.groupby('movie')}
    truth = pd.read_csv(PUBLIC / 'examples_kinetics' / 'kinetics.csv').set_index('movie_id')
    known = [(profiles[m], truth.kdig[m]) for m in truth.index]
    others = [p for m, p in profiles.items() if m not in truth.index]
    print(f'Error allowed in used, beyond statistics: {SYSTEMATIC:.3f}')
    print('Share of LPS used by the end, best (95% range)')
    rows = []
    for p in sorted(profiles.values(), key=lambda p: (p.condition, p.movie)):
        r = dict(condition=p.condition, movie=p.movie)
        for w in ('gains', 'landings', 'both'):
            b, lo, hi = p.interval(w)
            r[w] = f'{b:.2f} ({lo:.2f}-{hi:.2f})'
        # Do the two signals agree? Loss in likelihood from forcing one shared value.
        r['disagreement_chi2'] = round(-2 * (p.raw['gains'] + p.raw['landings']).max(), 1)
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

    print('\nLPS stock at reference level (molecules), best and 95% range')
    sources = {'SAUJ7P only': stock_evidence(known[:1] if known[0][0].movie == 'SAUJ7P' else [k for k in known if k[0].movie == 'SAUJ7P'], []),
               'X6BIQ3 only': stock_evidence([k for k in known if k[0].movie == 'X6BIQ3'], []),
               'known movies': stock_evidence(known, []), 'limit kdig <= koff + kdig only': stock_evidence([], others),
               'everything': stock_evidence(known, others)}
    for name, e in sources.items():
        b, lo, hi = limits(THETA, e)
        print(f'  {name:32s} {1 / b:10.0f}  ({1 / hi:.0f} to {1 / lo:.0f}){"  range reaches the edge of the search" if lo == THETA[0] or hi == THETA[-1] else ""}')

    print('\nHide each known kdig and recover it')
    for p, k in known:
        e = stock_evidence([x for x in known if x[0] is not p], others)
        b, lo, hi = limits(*kdig_profile(p, e)[:2])
        print(f'  {p.movie}: true {k:.4f}, estimate {b:.4f} ({lo:.4f} to {hi:.4f}); koff + kdig {kdig_profile(p, e)[2]:.4f}, true koff {truth.koff[p.movie]:.4f}')

    everything, out = sources['everything'], []
    for p in others:
        # Remove this movie's own use of the limit, since its profile is added back below.
        e = stock_evidence(known, [x for x in others if x is not p])
        k, y, loss, kon = kdig_profile(p, e)
        b, lo, hi = limits(k, y)
        width = (hi - lo) / loss
        out.append(dict(condition=p.condition, movie=p.movie, kon_start=kon, kloss=loss, kdig=b, kdig_low=lo, kdig_high=hi, koff=loss - b,
                        koff_low=loss - hi, koff_high=loss - lo, share=b / loss, share_low=lo / loss, share_high=hi / loss,
                        verdict='separable' if width < 0.35 else 'partly' if width < 0.7 else 'not separable'))
    out = pd.DataFrame(out).sort_values(['condition', 'movie'])
    out.to_csv(PROJECT / 'phase1_kdig_ranges.csv', index=False)
    print('\nkdig and koff with 95% ranges')
    print(out.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
