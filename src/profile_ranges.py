"""Turn the LPS profiles into 95% profile-likelihood ranges for kdig and koff.

    python profile_ranges.py

used = kdig * (bond-seconds / relative LPS) * theta, with theta = 1 / (LPS stock at reference level),
shared by all movies. theta is informed by the movies with known kdig, and by the rule that kdig
cannot exceed koff + kdig in any movie. Every range below profiles over theta and D1, kon, kloss.

Positions misjudge 'used': against the true counts of the three labeled movies the differences are
0.12, 0.06 and -0.01 (rms 0.08, phase1_depletion.csv). Each movie therefore gets its own unknown
error with that spread. The ranges are approximate and conditional on this error model.
"""
from paths import PROJECT, PUBLIC
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

THETA = np.geomspace(3e-7, 1e-4, 500)
CUT = 1.92


class Profile:
    def __init__(self, t, rel_lps, systematic):
        t = t.sort_values('used')
        self.movie, self.condition, self.a = t.movie.iloc[0], t.condition.iloc[0], t.bond_seconds.iloc[0] / rel_lps
        self.u, self.grid = t.used.to_numpy(), np.linspace(0, t.used.max(), 2000)
        self.curves = {}
        for k, v in dict(gains=t.gains, landings=t.landings, both=t.gains + t.landings).items():
            y = CubicSpline(self.u, v)(self.grid)
            self.curves[k] = y - y.max()
        if systematic:
            y = self.curves['both']
            shift = -(self.grid[:, None] - self.grid) ** 2 / (2 * systematic ** 2)
            self.curves['both'] = (shift + y).max(axis=1)
            self.curves['both'] -= self.curves['both'].max()
        self.loss, self.kon = [np.interp(self.grid, self.u, t[c]) for c in ('kloss', 'kon')]

    def at(self, u, which='both'):
        """Log likelihood at any used fraction. Beyond the computed grid it is treated as ruled out."""
        return np.interp(u, self.grid, self.curves[which], right=-1e3)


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


def read_profiles(work):
    """Use the discrepancy on count examples as an allowance for depletion error."""
    errors = pd.read_csv(work / 'phase1_depletion.csv').dropna(subset=['used_labels'])
    systematic = np.sqrt(((errors.used - errors.used_labels) ** 2).mean())
    table = pd.read_csv(work / 'phase1_profile.csv')
    level = {'C08': 6.0, 'C15': 0.167}
    return {m: Profile(t, level.get(t.condition.iloc[0], 1.0), systematic)
            for m, t in table.groupby('movie')}


def main():
    profiles = read_profiles(PROJECT)
    truth = pd.read_csv(PUBLIC / 'examples_kinetics' / 'kinetics.csv').set_index('movie_id')
    known = [(profiles[m], truth.kdig[m]) for m in truth.index]
    others = [p for m, p in profiles.items() if m not in truth.index]
    out = []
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
