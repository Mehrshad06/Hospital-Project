"""Whole-night sequence models: a bidirectional GRU over the 30-s epoch features of one night.

LightGBM sees each epoch with +-2 neighbours; sleep stages and breathing events, however, depend on the
context of the whole night (stage transitions, cycles, the night's own baseline). The GRU reads the
feature sequence of a full night and predicts every epoch at once.

* Inputs: the same per-epoch features as the LightGBM models, standardised with statistics of the
  training people only (no per-night normalisation, see ``data/03``); missing values -> 0 (= the mean).
* Training: random crops of ``crop`` epochs (augmentation), loss only on labelled epochs (``mask``),
  early stopping on people held out from the training folds, several seeds averaged.
* Tasks: ``"stage"`` (5-class softmax) and ``"event"`` (P(apnea/hypopnea) + Poisson event count).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Standardizer:
    mu: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        mu = np.nanmean(X, 0)
        sd = np.nanstd(X, 0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
        return cls(mu.astype(np.float32), sd.astype(np.float32))

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -8, 8).astype(np.float32)


def night_sequences(df: pd.DataFrame, cols: list[str], targets: dict[str, str], mask: str, group: str = "rec_id") -> list[dict]:
    """One dict per night (rows must be sorted by epoch inside each night)."""
    out = []
    for rid, d in df.groupby(group, sort=False):
        item = {"rec_id": rid, "x": d[cols].to_numpy(np.float32), "mask": d[mask].to_numpy(bool), "index": d.index.to_numpy()}
        for k, c in targets.items():
            item[k] = d[c].to_numpy(np.float32)
        out.append(item)
    return out


def _model(d_in: int, task: str, hidden: int = 64, dropout: float = 0.3):
    import torch
    from torch import nn

    class NightGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout))
            self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
            self.head = nn.Linear(2 * hidden, 5 if task == "stage" else 2)

        def forward(self, x):
            h, _ = self.gru(self.inp(x))
            return self.head(h)

    return NightGRU()


def _batches(seqs, crop, batch, rng):
    order = rng.permutation(len(seqs))
    for i in range(0, len(order), batch):
        items = [seqs[j] for j in order[i:i + batch]]
        L = min(crop, max(len(s["x"]) for s in items))
        xs, ms, ys = [], [], {}
        for s in items:
            n = len(s["x"])
            a = rng.integers(0, max(1, n - L + 1))
            sl = slice(a, a + L)
            pad = L - len(s["x"][sl])
            xs.append(np.pad(s["x"][sl], ((0, pad), (0, 0))))
            ms.append(np.pad(s["mask"][sl], (0, pad)))
            for k in s:
                if k.startswith("y_"):
                    ys.setdefault(k, []).append(np.pad(s[k][sl], (0, pad)))
        yield np.stack(xs), np.stack(ms), {k: np.stack(v) for k, v in ys.items()}


def _loss(out, m, ys, task, class_w):
    import torch
    import torch.nn.functional as F
    if task == "stage":
        logits = out[m]
        return F.cross_entropy(logits, ys["y_stage"][m].long(), weight=class_w)
    logit, log_rate = out[..., 0][m], out[..., 1][m]
    bce = F.binary_cross_entropy_with_logits(logit, ys["y_bin"][m])
    pois = F.poisson_nll_loss(log_rate, ys["y_cnt"][m], log_input=True)
    return bce + pois


def fit_predict(train: list[dict], test: list[dict], task: str, seeds=(0, 1, 2), val_frac: float = 0.2,
                groups: dict | None = None, crop: int = 240, batch: int = 16, max_epochs: int = 80,
                patience: int = 10, lr: float = 2e-3, device: str | None = None, verbose: bool = False) -> list[np.ndarray]:
    """Train on ``train`` nights (early stopping on a held-out share of the training *people*) and return,
    for each test night, the seed-averaged predictions: ``[n, 5]`` stage probabilities or ``[n, 2]``
    (P(event), expected event count)."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    std = Standardizer.fit(np.concatenate([s["x"] for s in train]))
    norm = lambda ss: [{**s, "x": std(s["x"])} for s in ss]  # noqa: E731
    train_n, test_n = norm(train), norm(test)
    people = np.array([groups[s["rec_id"]] if groups else s["rec_id"] for s in train_n])
    class_w = None
    if task == "stage":
        y = np.concatenate([s["y_stage"][s["mask"]] for s in train_n]).astype(int)
        freq = np.bincount(y, minlength=5) / len(y)
        class_w = torch.tensor((1 / np.sqrt(freq + 1e-6)) / (1 / np.sqrt(freq + 1e-6)).mean(), dtype=torch.float32, device=device)
    preds = [np.zeros((len(s["x"]), 5 if task == "stage" else 2)) for s in test_n]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        up = np.unique(people)
        val_people = set(rng.choice(up, max(1, int(round(val_frac * len(up)))), replace=False))
        tr = [s for s, p in zip(train_n, people) if p not in val_people]
        va = [s for s, p in zip(train_n, people) if p in val_people]
        model = _model(train_n[0]["x"].shape[1], task).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        best, best_state, bad = np.inf, None, 0
        for ep in range(max_epochs):
            model.train()
            for xb, mb, yb in _batches(tr, crop, batch, rng):
                xb = torch.tensor(xb, device=device); mb = torch.tensor(mb, device=device)
                yb = {k: torch.tensor(v, device=device) for k, v in yb.items()}
                if not mb.any():
                    continue
                loss = _loss(model(xb), mb, yb, task, class_w)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.eval()
            with torch.no_grad():
                vl, vn = 0.0, 0
                for s in va:
                    m = torch.tensor(s["mask"], device=device)[None]
                    if not m.any():
                        continue
                    out = model(torch.tensor(s["x"], device=device)[None])
                    yb = {k: torch.tensor(s[k], device=device)[None] for k in s if k.startswith("y_")}
                    vl += float(_loss(out, m, yb, task, class_w)) * int(m.sum()); vn += int(m.sum())
                vl /= max(vn, 1)
            if verbose:
                print(f"seed {seed} epoch {ep} val {vl:.4f}")
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            for i, s in enumerate(test_n):
                out = model(torch.tensor(s["x"], device=device)[None])[0]
                if task == "stage":
                    preds[i] += torch.softmax(out, -1).cpu().numpy() / len(seeds)
                else:
                    preds[i][:, 0] += torch.sigmoid(out[:, 0]).cpu().numpy() / len(seeds)
                    preds[i][:, 1] += torch.exp(out[:, 1]).cpu().numpy() / len(seeds)
    return preds
