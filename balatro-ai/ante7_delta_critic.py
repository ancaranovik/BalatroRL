"""Learn the paired gain of an Ante 7 action relative to Shop Credit."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ante7_upgrade_critic import MARGIN, METRICS, inputs, select as legacy_select


class DeltaCritic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, len(METRICS)), nn.Tanh())

    def forward(self, features):
        return self.net((features - self.center) / self.scale)


def training_rows(roots):
    xs, ys, weights = [], [], []
    for root in roots:
        actions = root["different_actions"]
        if not actions:
            continue
        # Every row is a sampled world shared by the candidate and control.
        y = np.asarray(root["sampled"], dtype=np.float32)
        delta = (y[:, actions] - y[:, [0]]).mean(axis=0)
        xs.append(inputs(root, "upgrade")[actions])
        ys.append(torch.from_numpy(delta))
        weights.append(torch.full((len(actions),), 1. / len(actions)))
    if not xs:
        raise ValueError("No distinct upgrade actions in the data split")
    return torch.cat(xs), torch.cat(ys), torch.cat(weights)


def fit(train, development):
    torch.manual_seed(47701)
    x, y, w = training_rows(train)
    dx, dy, dw = training_rows(development)
    model = DeltaCritic(x.shape[1])
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    best, epoch_at_best, weights = float("inf"), 0, None
    for epoch in range(1, 41):
        for indices in torch.randperm(len(x)).split(64):
            error = (model(x[indices]) - y[indices]).square().mean(1)
            loss = (error * w[indices]).sum() / w[indices].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            error = (model(dx) - dy).square().mean(1)
            validation = float((error * dw).sum() / dw.sum())
        if validation < best:
            best, epoch_at_best = validation, epoch
            weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(weights)
    return model.eval(), {"paired_delta_mse": best, "epoch": epoch_at_best}


def select(deltas, candidates):
    if not candidates:
        return 0
    winner = max(candidates, key=lambda i: deltas[i][0])
    return winner if deltas[winner][0] >= MARGIN else 0


@torch.inference_mode()
def predict(model, legacy, roots):
    scored = []
    for root in roots:
        x = inputs(root, "upgrade")
        old_probs = legacy(x).tolist()
        old_delta = (np.asarray(old_probs) - old_probs[0]).tolist()
        new_delta = [[0.] * len(METRICS) for _ in x]
        candidates = root["different_actions"]
        if candidates:
            for i, estimate in zip(candidates, model(x[candidates]).tolist(), strict=True):
                new_delta[i] = estimate
        choices = {"standard": 0, "v1": legacy_select(old_probs, "upgrade"),
                   "v1_filtered": select(old_delta, candidates), "delta": select(new_delta, candidates)}
        scored.append({"choices": choices, "v1_deltas": old_delta, "paired_deltas": new_delta})
    return scored


def evaluate(roots, scored):
    arms = ("standard", "v1", "v1_filtered", "delta")
    draws = np.random.default_rng(47712).integers(len(roots), size=(10000, len(roots)))
    reports = {}
    for bank in ("sampled", "natural"):
        values, errors = [], {"v1": [], "delta": []}
        for root, row in zip(roots, scored, strict=True):
            mean = np.asarray(root[bank], dtype=np.float64).mean(axis=0)
            values.append([mean[row["choices"][arm]] for arm in arms])
            selected = root["different_actions"]
            if selected:
                observed_delta = mean[selected] - mean[0]
                for method, key in (("v1", "v1_deltas"), ("delta", "paired_deltas")):
                    prediction = np.asarray(row[key])[selected]
                    errors[method].append(((prediction - observed_delta) ** 2).mean(axis=0))
        values = np.asarray(values)
        paired = {}
        for i, arm in enumerate(arms[:-1]):
            difference = values[:, -1] - values[:, i]
            paired[f"delta_minus_{arm}"] = {"delta": difference.mean(axis=0).tolist(),
                "ci95": np.quantile(difference[draws].mean(axis=1), [.025, .975], axis=0).T.tolist(),
                "shops_improved": np.count_nonzero(difference > 0, axis=0).tolist(),
                "shops_harmed": np.count_nonzero(difference < 0, axis=0).tolist()}
        reports[bank] = {"rates": dict(zip(arms, values.mean(axis=0).tolist(), strict=True)), "paired": paired,
                         "paired_delta_rmse": {m: np.sqrt(np.mean(e, axis=0)).tolist() if e else None for m, e in errors.items()}}
    return reports
