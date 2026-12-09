"""Fit a public-only critic for the first shop at Ante 7."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


METRICS = ("reached_ante8", "won")
MODES = ("state_only", "upgrade")
MARGIN = .05


class Ante7Critic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, len(METRICS)))

    def forward(self, inputs):
        # Winning the run is conditional on reaching Ante 8.
        return self.net((inputs - self.center) / self.scale).sigmoid().cumprod(dim=-1)


def inputs(root, mode):
    state = root["public_state"]
    actions = root["public_actions"]
    zero = [0.] * len(actions[0])
    return torch.tensor([[*state, *(a if mode == "upgrade" else zero), float(i > 0)]
                         for i, a in enumerate(actions)], dtype=torch.float32)


def targets(root, bank="sampled"):
    return np.asarray(root[bank], dtype=np.float32).mean(axis=0)


def examples(roots, mode):
    if not roots:
        raise ValueError("A split has no eligible Ante 7 shops")
    rows = [inputs(root, mode) for root in roots]
    return (torch.cat(rows), torch.tensor(np.concatenate([targets(root) for root in roots])),
            torch.cat([torch.full((len(row),), 1. / len(row)) for row in rows]))


def fit(train, dev, mode):
    torch.manual_seed(47701)
    x, y, w = examples(train, mode)
    dx, dy, dw = examples(dev, mode)
    model = Ante7Critic(x.shape[1])
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    best, best_epoch, weights = float("inf"), 0, None
    for epoch in range(1, 41):
        for indices in torch.randperm(len(x)).split(64):
            bce = F.binary_cross_entropy(model(x[indices]), y[indices], reduction="none").mean(1)
            loss = (bce * w[indices]).sum() / w[indices].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            bce = F.binary_cross_entropy(model(dx), dy, reduction="none").mean(1)
            validation = float((bce * dw).sum() / dw.sum())
        if validation < best:
            best, best_epoch = validation, epoch
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    return model.eval(), {"development_bce": best, "epoch": best_epoch}


@torch.inference_mode()
def predict(models, roots):
    return [{mode: model(inputs(root, mode)).tolist() for mode, model in models.items()} for root in roots]


def select(prediction, mode):
    if len(prediction) == 1:
        return 0
    reach = np.asarray(prediction)[:, 0]
    best = int(np.argmax(reach[1:])) + 1
    if reach[best] - reach[0] < MARGIN:
        return 0
    return "uniform" if mode == "state_only" else best


def evaluate(roots, predictions):
    arms = ("standard", "uniform", *MODES)
    selections = [{"standard": 0, "uniform": "uniform" if len(r["public_actions"]) > 1 else 0,
                   **{mode: select(p[mode], mode) for mode in MODES}}
                  for r, p in zip(roots, predictions, strict=True)]
    report = {}
    draws = np.random.default_rng(47702).integers(len(roots), size=(10000, len(roots)))
    for bank in ("sampled", "natural"):
        outputs, brier, delta_errors = [], {m: [] for m in MODES}, {m: [] for m in MODES}
        for root, prediction, choice in zip(roots, predictions, selections, strict=True):
            expected = targets(root, bank)
            outputs.append([expected[1:].mean(axis=0) if choice[arm] == "uniform" else expected[choice[arm]] for arm in arms])
            for mode in MODES:
                q = np.asarray(prediction[mode])
                brier[mode].append((q * q + (1 - 2 * q) * expected).mean(axis=0))
                if len(expected) > 1:
                    delta_errors[mode].append((((q[1:] - q[0]) - (expected[1:] - expected[0])) ** 2).mean(axis=0))
        scores = np.asarray(outputs)
        paired = {}
        for i, arm in enumerate(arms[:-1]):
            d = scores[:, -1] - scores[:, i]
            paired[f"upgrade_minus_{arm}"] = {
                "delta": d.mean(axis=0).tolist(),
                "ci95": np.quantile(d[draws].mean(axis=1), [.025, .975], axis=0).T.tolist(),
                "shops_improved": np.count_nonzero(d > 0, axis=0).tolist(),
                "shops_harmed": np.count_nonzero(d < 0, axis=0).tolist(),
            }
        report[bank] = {"rates": dict(zip(arms, scores.mean(axis=0).tolist(), strict=True)), "paired": paired,
                        "brier": {m: np.mean(brier[m], axis=0).tolist() for m in MODES},
                        "delta_rmse": {m: np.sqrt(np.mean(delta_errors[m], axis=0)).tolist() if delta_errors[m] else None
                                       for m in MODES}}
    return report, selections
