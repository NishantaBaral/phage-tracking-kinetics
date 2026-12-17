"""Combine squared steps inside the short blocks used by the depletion fits."""
import numpy as np
from hmm import Tracks


class BlockTracks(Tracks):
    def __init__(self, frame, dt, n_frames, block):
        frame = frame.reset_index(drop=True)
        track, at = frame.track_id.to_numpy(), frame.frame.to_numpy()
        every = Tracks(frame, dt, n_frames)
        new = np.r_[True, np.diff(track) != 0]
        anchor = new | np.r_[np.diff(track) != 0, True] | np.r_[True, np.diff(at // block) != 0]
        self.anchor = np.flatnonzero(anchor)
        super().__init__(frame.iloc[self.anchor], dt, n_frames)
        # Sum squared steps by gap length over the steps that lead up to each anchor.
        owner = np.searchsorted(self.anchor, np.arange(len(frame)))
        steps = np.flatnonzero(every.gap)
        shape = (self.size, every.gap.max() + 1)
        cell = owner[steps] * shape[1] + every.gap[steps]
        self.sum_r2 = np.bincount(cell, every.r2[steps], minlength=shape[0] * shape[1]).reshape(shape)
        self.n_steps = np.bincount(cell, minlength=shape[0] * shape[1]).reshape(shape).astype(float)
        self.at, self.track = at, track

    def expand(self, gamma):
        """Count probabilities at every observation, interpolated between block anchors."""
        n = len(self.at)
        right = np.searchsorted(self.anchor, np.arange(n))
        left = np.maximum(right - (self.anchor[right] != np.arange(n)), 0)
        a, b = self.at[self.anchor[left]], self.at[self.anchor[right]]
        w = np.divide(self.at - a, b - a, out=np.zeros(n), where=b > a)[:, None]
        return gamma[left] * (1 - w) + gamma[right] * w

    def block_weights(self, rows, P, var):
        v = var[1:self.sum_r2.shape[1]].reshape(self.sum_r2.shape[1] - 1, -1)
        log_density = -(self.sum_r2[rows, 1:] @ (0.5 / v)) - self.n_steps[rows, 1:] @ np.log(2 * np.pi * v)
        transition = P[self.gap[rows], self.bin[rows]] if P.ndim == 4 else P[self.gap[rows]]
        return transition * np.exp(log_density).reshape(len(rows), *var.shape[1:])
