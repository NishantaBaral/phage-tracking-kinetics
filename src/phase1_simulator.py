"""Simulate switching Brownian tracks with known bond counts and exact event times.

A particle lands with one bond. Bonds form at rate kon * (N - k) and break at rate
kloss * k, where kloss = koff + kdig. The particle leaves at k = 0. Between events
it diffuses with D_k = m * D1 / (1 + alpha * (k - 1)), where m is fixed for each particle.

Not simulated: LPS depletion (so koff and kdig appear only as their sum) and wobble
around the anchors.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

MIN_OBSERVATIONS = 5  # shortest track in the labeled movies


@dataclass
class Movie:
    kon: float            # 1/s per free site
    kloss: float          # 1/s per bond
    D1: float             # um^2/s with one bond
    alpha: float          # extra friction per additional bond, relative to the first
    landings: int         # expected number of labeled particles landing during the movie
    N: int = 6
    dt: float = 1.0
    n_frames: int = 3600
    noise: float = 0.026  # localization error per coordinate, um
    missed: float = 0.04  # chance that one frame is missing from a track
    rate_spread: float = 0.2  # particle-to-particle spread of each rate (log-normal sd)
    D_spread: float = 0.135   # the same for diffusivity, measured in the labeled movies
    field: float = 100.0


def diffusivity(k, D1, alpha):
    return D1 / (1 + alpha * (np.asarray(k) - 1))


def bond_path(start, end, kon, kloss, N, rng):
    """Event times and the count that follows each of them. The first entry is the landing."""
    times, counts = [start], [1]
    t, k = start, 1
    while k > 0:
        gain, loss = kon * (N - k), kloss * k
        t += rng.exponential(1 / (gain + loss))
        if t >= end:
            break
        k += 1 if rng.random() < gain / (gain + loss) else -1
        times.append(t)
        counts.append(k)
    return np.array(times), np.array(counts)


def simulate_movie(movie, rng):
    """Return (observations, events). Events hold the exact time of every count change."""
    end = (movie.n_frames - 1) * movie.dt
    tracks, events = [], []
    for track in range(rng.poisson(movie.landings)):
        kon, kloss = np.array([movie.kon, movie.kloss]) * rng.lognormal(0, movie.rate_spread, 2)
        D1 = movie.D1 * rng.lognormal(0, movie.D_spread)
        times, counts = bond_path(rng.uniform(0, end), end, kon, kloss, movie.N, rng)
        leave = times[-1] if counts[-1] == 0 else np.inf
        frames = np.arange(int(np.ceil(times[0] / movie.dt)), movie.n_frames)
        frames = frames[frames * movie.dt < leave]
        seen = rng.random(len(frames)) >= movie.missed
        if seen.sum() < MIN_OBSERVATIONS:
            continue
        # Integrate 2D over time exactly, including changes that fall between frames.
        t = frames * movie.dt
        bound = counts > 0
        knots = np.r_[times, max(t[-1], times[-1])]
        rate = np.where(bound, 2 * diffusivity(np.maximum(counts, 1), D1, movie.alpha), 0)
        clock = np.interp(t, knots, np.r_[0, np.cumsum(rate * np.diff(knots))])
        step_sd = np.sqrt(np.diff(clock, prepend=clock[0]))
        xy = rng.uniform(0, movie.field, 2) + np.cumsum(rng.normal(size=(len(t), 2)) * step_sd[:, None], axis=0)
        noisy = xy + rng.normal(scale=movie.noise, size=xy.shape)
        k = counts[np.searchsorted(times, t, side='right') - 1]
        tracks.append(pd.DataFrame(dict(track_id=track, frame=frames, t_s=t, x_um=noisy[:, 0], y_um=noisy[:, 1],
                                        bonds=k, x_true=xy[:, 0], y_true=xy[:, 1]))[seen])
        events.append(pd.DataFrame(dict(track_id=track, t_s=times[1:], before=counts[:-1], after=counts[1:],
                                        dwell_before=np.diff(times))))
    return pd.concat(tracks, ignore_index=True), pd.concat(events, ignore_index=True)
