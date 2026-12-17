"""Neural HMM: a small transformer on top of the physics-based HMM.

    python phase2_neural_hmm.py check     verify the pieces
    python phase2_neural_hmm.py           train and score, three folds

The HMM keeps its Brownian steps, bond kinetics and per-particle speed. The transformer reads a
stretch of track and adds a correction to the evidence for each count at each position. The
corrected evidence goes through the HMM's forward-backward pass, so training adjusts it through the
physics. The correction starts at exactly zero: before training this is the HMM.

Each fold trains on the counts of two movies. One sixth of their tracks is held back to decide when
to stop. The third movie's counts are used only for the final score. Comparisons:
- the same transformer without the HMM;
- a control that starts from a weakened HMM without particle speeds, to see whether the network can
  learn something that is known to be missing.

A first version used a learning rate of 1e-3 with a patience of 3. It damaged the HMM's starting
point and stopped before recovering, so the settings here are gentler.
"""
import hmm
from paths import PROJECT
from hmm import MULTIPLIER_GRID, Tracks, fit_labeled, fit_unlabeled, posterior
from phase0_kl_mixture import load_examples
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch import nn

CROP, BATCH, EPOCHS, PATIENCE, LIMIT = 256, 16, 18, 6, 4.0
RATE = {'neural': 1.5e-4, 'control': 3e-4, 'alone': 1e-3}
NAMES = {'neural': 'Neural HMM', 'control': 'Neural HMM from weakened HMM', 'alone': 'Transformer without HMM'}
CACHE = PROJECT / '.neural-cache'


def tensor(a):
    """NumPy to torch without the NumPy bridge, which this build lacks."""
    a = np.ascontiguousarray(a)
    kind = {'float32': torch.float32, 'float64': torch.float64, 'int64': torch.int64}[a.dtype.name]
    return torch.frombuffer(bytearray(a.tobytes()), dtype=kind).reshape(a.shape)


def array(t):
    out = np.empty(tuple(t.shape), dtype=np.float32)
    torch.frombuffer(out, dtype=torch.float32).reshape(t.shape).copy_(t.detach().float())
    return out


def messages(p, tracks, delta=None):
    """Forward and backward messages at every position, for every particle speed and count."""
    parts = p.particles()
    M, N = len(parts), p.N
    tables = [hmm.step_tables(q, tracks) for _, q in parts]
    boost = np.ones((tracks.size, N)) if delta is None else np.exp(delta.astype(float))
    ahead, behind = np.empty((tracks.size, M, N), np.float32), np.empty((tracks.size, M, N), np.float32)
    f = np.exp([w for w, _ in parts])[None, :, None] * p.start * boost[tracks.first][:, None]
    f = f / f.sum(axis=(1, 2), keepdims=True)
    ahead[tracks.first] = f
    for depth in range(1, tracks.length[0]):
        rows = tracks.first[:tracks.active[depth]] + depth
        W = np.stack([hmm.step_weights(rows, tracks, P, v) for P, _, v in tables], axis=1)
        f = np.einsum('nmi,nmij->nmj', f[:len(rows)], W) * boost[rows][:, None]
        f /= f.sum(axis=(1, 2), keepdims=True)
        ahead[rows] = f
    leave = np.stack([l for _, l, _ in tables])
    b = np.where(tracks.left[:, None, None], leave[None], 1.0)
    for depth in range(tracks.length[0] - 1, -1, -1):
        n = tracks.active[depth]
        rows = tracks.first[:n] + depth
        b[:n] /= b[:n].max(axis=(1, 2), keepdims=True)
        behind[rows] = b[:n]
        if depth:
            W = np.stack([hmm.step_weights(rows, tracks, P, v) for P, _, v in tables], axis=1)
            b[:n] = np.einsum('nmij,nmj->nmi', W, b[:n] * boost[rows][:, None])
    return ahead, behind


def combine(ahead, behind):
    g = ahead.astype(float) * behind
    return (g / g.sum(axis=(1, 2), keepdims=True)).sum(axis=1)


class Data:
    """One movie: HMM messages, network inputs and, for training only, counts."""

    def __init__(self, frame, p, info):
        self.p, self.tracks = p, Tracks(frame, info.dt_s, info.n_frames)
        t = self.tracks
        self.ahead, self.behind = messages(p, t)
        both = self.ahead.astype(float) * self.behind
        both /= both.sum(axis=(1, 2), keepdims=True)
        gamma, speed = both.sum(axis=1), both.sum(axis=2) @ (MULTIPLIER_GRID if self.ahead.shape[1] > 1 else np.zeros(1))
        self.gamma, self.k = gamma, frame.bonds.to_numpy() - 1
        self.track = frame.track_id.to_numpy()
        n, gap = t.size, t.gap
        self.gap, self.r2 = gap.astype(np.int64), t.r2.astype(np.float32)
        step = np.column_stack([np.diff(frame[c], prepend=0) for c in ('x_um', 'y_um')])
        step[gap == 0] = 0
        # Steps in units of this movie's typical step. This scale uses no counts.
        real = gap > 0
        unit = np.sqrt(t.r2[real].sum() / gap[real].sum() / 2)
        step = step / (unit * np.sqrt(np.maximum(gap, 1)))[:, None]
        start, stop = np.empty(n, int), np.empty(n, int)
        for a, m in zip(t.first, t.length):
            start[a:a + m], stop[a:a + m] = a, a + m
        at = np.arange(n)
        self.start, self.stop = start, stop
        self.step = step.astype(np.float32)
        size = np.log((step ** 2).sum(axis=1) + 1e-3)
        self.movement = np.column_stack([np.where(real, size, 0), real, np.maximum(gap - 1, 0), np.log1p(at - start) / 5,
                                         np.log1p(stop - 1 - at) / 5, np.zeros(n)]).astype(np.float32)
        ends = np.empty(n)
        for a, m, l in zip(t.first, t.length, t.left):
            ends[a:a + m] = l
        self.movement[:, 5] = ends
        self.physics = np.column_stack([np.log(gamma + 1e-4) / 3, speed]).astype(np.float32)
        tables = [hmm.step_tables(q, t) for _, q in p.particles()]
        self.P = np.stack([x[0] for x in tables]).astype(np.float32)   # speed, gap, i, j
        self.V = np.stack([x[2] for x in tables]).astype(np.float32)
        self.V[:, 0] = 1
        self.P[:, 0] = np.eye(p.N)

    def crops(self, tracks, rng=None):
        """Starting rows of stretches that cover the given tracks, jittered when training."""
        out = []
        for a, m in zip(self.tracks.first, self.tracks.length):
            if self.track[a] in tracks:
                shift = 0 if rng is None or m <= CROP else rng.integers(0, CROP)
                out += [(a + max(s, 0), a + min(s + CROP, m)) for s in range(-shift, m, CROP) if min(s + CROP, m) - max(s, 0) >= 2]
        return out


class Net(nn.Module):
    def __init__(self, use_hmm, width=64, layers=3):
        super().__init__()
        self.use_hmm = use_hmm
        self.inp = nn.Linear(2 + 2 + 6 + 6 + (7 if use_hmm else 0), width)
        position = torch.arange(CROP)[:, None] * torch.exp(-torch.arange(0, width, 2) * 8.0 / width)
        self.register_buffer('where', torch.stack([position.sin(), position.cos()], 2).reshape(CROP, width))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.1, batch_first=True, norm_first=True, activation='gelu')
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 6))
        if use_hmm:
            nn.init.zeros_(self.out[1].weight)
            nn.init.zeros_(self.out[1].bias)

    def forward(self, b):
        step, later = b['step'], torch.cat([b['step'][:, 1:], torch.zeros_like(b['step'][:, :1])], 1)
        move, next_move = b['movement'], torch.cat([b['movement'][:, 1:], torch.zeros_like(b['movement'][:, :1])], 1)
        x = torch.cat([step, later, move, next_move] + ([b['physics']] if self.use_hmm else []), 2)
        x = self.body(self.inp(x) + self.where[:x.shape[1]], src_key_padding_mask=~b['mask'])
        x = self.out(x)
        return LIMIT * torch.tanh(x / LIMIT) if self.use_hmm else x


def batch(data, spans, rng=None):
    L = max(e - s for s, e in spans)
    idx, mask = np.zeros((len(spans), L), int), np.zeros((len(spans), L), bool)
    for i, (s, e) in enumerate(spans):
        idx[i] = np.minimum(np.arange(s, s + L), e - 1)
        mask[i, :e - s] = True
    out = {}
    step = data.step[idx] * mask[..., None]
    if rng is not None:  # direction carries no meaning: turn and mirror at random
        a = rng.uniform(0, 2 * np.pi, len(spans))
        turn = np.stack([np.cos(a), -np.sin(a), np.sin(a), np.cos(a)], 1).reshape(-1, 2, 2)
        turn[:, :, 1] *= rng.choice([-1, 1], len(spans))[:, None]
        step = np.einsum('blc,bcd->bld', step, turn).astype(np.float32)
    out['step'] = tensor(step)
    for k in ('movement', 'physics'):
        out[k] = tensor(getattr(data, k)[idx] * mask[..., None])
    out['mask'] = tensor(mask.astype(np.int64)).bool()
    out['k'] = tensor(data.k[idx].astype(np.int64))
    gap = np.where(mask, data.gap[idx], 0)
    out['gap'], out['r2'] = tensor(gap), tensor(np.where(mask, data.r2[idx], 0).astype(np.float32))
    out['ahead'] = tensor(data.ahead[idx[:, 0]])
    out['behind'] = tensor(data.behind[[e - 1 for _, e in spans]])
    return out


def corrected_log_posterior(data, b, delta):
    """The HMM's forward-backward pass with the network's correction added to the evidence."""
    if not hasattr(data, 'tP'):
        data.tP, data.tV = tensor(data.P), tensor(data.V)
    L = delta.shape[1]
    boost = torch.exp(delta * b['mask'][..., None])[:, :, None]                 # batch, time, 1, count
    W = data.tP[:, b['gap']].permute(1, 2, 0, 3, 4)
    v = data.tV[:, b['gap']].permute(1, 2, 0, 3, 4)
    density = torch.exp(-b['r2'][..., None, None, None] / (2 * v)) / (2 * np.pi * v)
    still = (b['gap'] == 0)[..., None, None, None]                              # padding: nothing happens
    W = torch.where(still, W, W * density).unbind(1)
    boosts = boost.unbind(1)
    f = b['ahead'] * boosts[0]
    forward = [f / f.sum((1, 2), keepdim=True)]
    for t in range(1, L):
        f = (forward[-1][:, :, None] @ W[t])[:, :, 0] * boosts[t]
        forward.append(f / f.sum((1, 2), keepdim=True))
    g = b['behind']
    backward = [g]
    for t in range(L - 1, 0, -1):
        g = (W[t] @ (g * boosts[t])[..., None])[..., 0]
        g = g / g.sum((1, 2), keepdim=True)
        backward.append(g)
    joint = torch.stack(forward, 1) * torch.stack(backward[::-1], 1)
    count = joint.sum(2)
    return torch.log(count / count.sum(2, keepdim=True) + 1e-9)


def run_net(net, data, spans):
    """Network output over whole tracks, from half-overlapping stretches, keeping the middles."""
    out, best = np.zeros((data.tracks.size, 6), np.float32), np.full(data.tracks.size, -1)
    pieces = []
    for a, m in spans:
        starts = [0] if m <= CROP else [*range(0, m - CROP, CROP // 2), m - CROP]
        pieces += [(a + s, a + min(s + CROP, m)) for s in starts]
    pieces.sort(key=lambda s: s[1] - s[0])
    net.eval()
    with torch.no_grad():
        for i in range(0, len(pieces), 64):
            part = pieces[i:i + 64]
            x = array(net(batch(data, part)))
            for (s, e), y in zip(part, x):
                inside = np.minimum(np.arange(e - s) + (10 ** 6 if s == data.start[s] else 0),
                                    np.arange(e - s)[::-1] + (10 ** 6 if e == data.stop[s] else 0))
                better = inside > best[s:e]
                out[s:e][better], best[s:e][better] = y[:e - s][better], inside[better]
    return out


def prepare(args):
    fold, name, movies, manifest, weak = args
    path = CACHE / f"{fold}_{name}{'_weak' if weak else ''}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    p = fit_labeled({m: f for m, f in movies.items() if m != fold}, manifest)  # never the test movie's counts
    if weak:
        p = replace(p, spread=0.0)
    p = fit_unlabeled(p, Tracks(movies[name], manifest.dt_s[name], manifest.n_frames[name]))
    CACHE.mkdir(exist_ok=True)
    pd.to_pickle(p, path)
    return p


def train(fold, movies, manifest, kind, seed, epochs=EPOCHS, verbose=True):
    use_hmm = kind != 'alone'
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = {m: Data(f, prepare((fold, m, movies, manifest, kind == 'control')), manifest.loc[m]) for m, f in movies.items() if m != fold}
    held = {m: set(np.random.default_rng(157).choice(np.unique(d.track), len(np.unique(d.track)) // 6, replace=False)) for m, d in data.items()}
    used = {m: set(np.unique(d.track)) - held[m] for m, d in data.items()}
    net = Net(use_hmm)
    optimizer = torch.optim.AdamW(net.parameters(), lr=RATE[kind], weight_decay=0.05)

    def log_prob(d, b):
        y = net(b)
        return corrected_log_posterior(d, b, y) if use_hmm else torch.log_softmax(y, 2)

    def validate():
        net.eval()
        loss = right = total = 0
        with torch.no_grad():
            for m, d in data.items():
                spans = sorted(d.crops(held[m]), key=lambda s: s[1] - s[0])
                for i in range(0, len(spans), 32):
                    b = batch(d, spans[i:i + 32])
                    q = log_prob(d, b)
                    loss -= (q.gather(2, b['k'][..., None])[..., 0] * b['mask']).sum().item()
                    right += ((q.argmax(2) == b['k']) & b['mask']).sum().item()
                    total += b['mask'].sum().item()
        return loss / total, right / total

    best, score, begin = {k: v.clone() for k, v in net.state_dict().items()}, validate(), time.time()
    history, stale = [(0, np.nan, *score)], 0
    per_epoch = sum(int(np.ceil(len(d.crops(used[m])) / BATCH)) for m, d in data.items())
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, RATE[kind], total_steps=EPOCHS * (per_epoch + 40), pct_start=0.1)
    for epoch in range(1, epochs + 1):
        net.train()
        groups = []
        for m, d in data.items():
            spans = sorted(d.crops(used[m], rng), key=lambda s: s[1] - s[0] + rng.uniform(0, 40))
            groups += [(d, spans[i:i + BATCH]) for i in range(0, len(spans), BATCH)]
        losses, weight = 0, 0
        for i in rng.permutation(len(groups)):
            d, spans = groups[i]
            b = batch(d, spans, rng)
            q = log_prob(d, b)
            n = b['mask'].sum()
            loss = -(q.gather(2, b['k'][..., None])[..., 0] * b['mask']).sum() / n
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            losses, weight = losses + loss.item() * n.item(), weight + n.item()
        now = validate()
        history.append((epoch, losses / weight, *now))
        if verbose:
            print(f"{fold} {NAMES[kind]} seed {seed} epoch {epoch}: train loss {losses / weight:.4f}, held-back loss "
                  f"{now[0]:.4f} (start {history[0][2]:.4f}), accuracy {now[1]:.4f} (start {history[0][3]:.4f}), {(time.time() - begin) / 60:.1f} min", flush=True)
        if now[0] < score[0] - 1e-5:
            score, best, stale = now, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    net.load_state_dict(best)
    return net, history


def evaluate(args):
    fold, movies, manifest, kind, seed = args
    use_hmm = kind != 'alone'
    net, history = train(fold, movies, manifest, kind, seed)
    d = Data(movies[fold], prepare((fold, fold, movies, manifest, kind == 'control')), manifest.loc[fold])
    y = run_net(net, d, list(zip(d.tracks.first, d.tracks.length)))
    if use_hmm:
        g = combine(*messages(d.p, d.tracks, delta=y))
    else:
        g = np.exp(y - y.max(axis=1, keepdims=True))
        g /= g.sum(axis=1, keepdims=True)
    CACHE.mkdir(exist_ok=True)
    np.save(CACHE / f'{kind}_{fold}_{seed}.npy', g.astype(np.float32))
    torch.save(net.state_dict(), CACHE / f'{kind}_{fold}_{seed}.pt')
    rows = []
    for label, q in [('Weakened HMM' if kind == 'control' else 'HMM', d.gamma)] * use_hmm + [(NAMES[kind], g)]:
        e = np.abs(q.argmax(axis=1) - d.k)
        rows.append(dict(movie=fold, method=label, seed=seed, positions=len(e), exact=(e == 0).sum(), within_one=(e <= 1).sum(),
                         absolute_error=e.sum(), bits=-np.log2(q[np.arange(len(e)), d.k] + 1e-9).sum(), best_epoch=int(np.argmin([h[2] for h in history])),
                         mean_correction=np.abs(y).mean() if use_hmm and label == NAMES[kind] else np.nan))
    return rows


def check():
    movies, manifest = load_examples()
    name = 'BWPU3Z'
    small = movies[name][movies[name].track_id.isin(movies[name].track_id.unique()[:25])].reset_index(drop=True)
    p = fit_labeled({name: movies[name]}, manifest)
    d = Data(small, p, manifest.loc[name])
    print('messages reproduce the HMM, largest difference:', np.abs(d.gamma - posterior(p, d.tracks)[0]).max())
    net = Net(True)
    spans = [s for s in d.crops(set(np.unique(d.track)))][:24]
    b = batch(d, spans)
    q = array(torch.exp(corrected_log_posterior(d, b, net(b))))
    mask = array(b['mask'].float()) > 0
    want = np.concatenate([d.gamma[s:e] for s, e in spans])
    print('untrained network gives the HMM, largest difference:', np.abs(q[mask] - want).max())
    # A correction applied in the torch pass must match the same correction in the full NumPy pass.
    a, m = d.tracks.first[-1], d.tracks.length[-1]
    m = min(m, CROP)
    delta = np.zeros((d.tracks.size, 6), np.float32)
    delta[a:a + m] = np.random.default_rng(0).normal(0, 0.7, (m, 6))
    full = combine(*messages(p, d.tracks, delta=delta))
    b = batch(d, [(a, a + m)])
    q = array(torch.exp(corrected_log_posterior(d, b, tensor(delta[a:a + m])[None])))[0]
    print('corrected pass agrees between the two codes, largest difference:', np.abs(q - full[a:a + m]).max(), '| track', m, 'positions')
    b = batch(d, spans[:BATCH])
    begin = time.time()
    for _ in range(3):
        (-corrected_log_posterior(d, b, net(b)).mean()).backward()
    print(f'one training step: {(time.time() - begin) / 3:.2f} s;', 'weights:', sum(x.numel() for x in net.parameters()))


def main():
    movies, manifest = load_examples()
    kinds = sys.argv[1:] or ['neural', 'control', 'alone']
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(prepare, [(f, m, movies, manifest, w) for w in (False, True) for f in movies for m in movies]))
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(evaluate, [(f, movies, manifest, k, s) for k in kinds for s in ((0, 1) if k == 'neural' else (0,)) for f in movies]):
            rows += r
    path = PROJECT / 'phase2_neural_hmm.csv'
    rows = pd.DataFrame(rows).drop_duplicates(['movie', 'method', 'seed'])
    if path.exists():
        old = pd.read_csv(path)
        rows = pd.concat([old[~old.method.isin(rows.method)], rows], ignore_index=True)
    rows.to_csv(path, index=False)
    s = rows.groupby(['method', 'seed'], sort=False)[['positions', 'exact', 'within_one', 'absolute_error', 'bits']].sum()
    print(s.drop(columns='positions').div(s.positions, axis=0).round(4).to_string())
    print(rows.assign(share=rows.exact / rows.positions).pivot(index=['method', 'seed'], columns='movie', values='share').round(4).to_string())
    print(rows[['movie', 'method', 'seed', 'best_epoch', 'mean_correction']].round(4).to_string(index=False))


if __name__ == '__main__':
    check() if sys.argv[1:] == ['check'] else main()
