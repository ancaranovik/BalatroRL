"""Fit and score offline H1/H3/H6 critics from public shop features."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HORIZONS = (1, 3, 6)
SWAP_MARGIN = .05
MODES = ("state_only", "pair")


class ShopCritic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, len(HORIZONS)))

    def forward(self, features):
        # Survival across horizons is nested. Predict conditional survival.
        return self.net((features - self.center) / self.scale).sigmoid().cumprod(dim=-1)


def root_inputs(root, mode):
    state = root["public_state"]
    pairs = root["pairs"]
    width = len(pairs[0]["sold_embedding"])
    empty = [0.] * width
    rows = [[*state, *empty, *empty, 0., 0., 0.]]
    for pair in pairs:
        sold, bought, sale, cost = (empty, empty, 0., 0.)
        if mode == "pair":
            sold, bought = pair["sold_embedding"], pair["bought_embedding"]
            sale, cost = pair["sell_cost"] / 10., pair["buy_cost"] / 10.
        rows.append([*state, *sold, *bought, sale, cost, 1.])
    return torch.tensor(rows, dtype=torch.float32)


def root_targets(root, panel="sampled"):
    # Axis 0 is one matched simulator world per row. Axis 1 starts with hold.
    return np.asarray(root[panel], dtype=np.float32).mean(axis=0)


def examples(roots, mode):
    if not roots:
        raise ValueError("No eligible shops in a data split")
    inputs = [root_inputs(root, mode) for root in roots]
    x = torch.cat(inputs)
    y = torch.tensor(np.concatenate([root_targets(root) for root in roots]))
    weights = torch.cat([torch.full((len(rows),), 1. / len(rows)) for rows in inputs])
    return x, y, weights


def fit(train_roots, dev_roots, mode):
    torch.manual_seed(47031)
    train_x, train_y, train_w = examples(train_roots, mode)
    dev_x, dev_y, dev_w = examples(dev_roots, mode)
    model = ShopCritic(train_x.shape[1])
    model.center.copy_(train_x.mean(0))
    model.scale.copy_(train_x.std(0, unbiased=False).clamp_min(.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    best = float("inf")
    best_epoch = 0
    weights = None
    for epoch in range(1, 41):
        for index in torch.randperm(len(train_x)).split(64):
            terms = F.binary_cross_entropy(model(train_x[index]), train_y[index], reduction="none").mean(1)
            loss = (terms * train_w[index]).sum() / train_w[index].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            terms = F.binary_cross_entropy(model(dev_x), dev_y, reduction="none").mean(1)
            validation = float((terms * dev_w).sum() / dev_w.sum())
        if validation < best:
            best, best_epoch = validation, epoch
            weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(weights)
    return model.eval(), {"epoch": best_epoch, "development_bce": best}


@torch.inference_mode()
def predict(models, roots):
    # Only public features are passed here. No outcome arrays are read.
    return [{mode: model(root_inputs(root, mode)).tolist() for mode, model in models.items()} for root in roots]


def choice(prediction, mode):
    delta = np.asarray(prediction)[:, 1] - prediction[0][1]
    if mode == "state_only":
        return "uniform" if delta[1] >= SWAP_MARGIN else 0
    best = int(np.argmax(delta[1:])) + 1
    return best if delta[best] >= SWAP_MARGIN else 0


def policy_outcome(outcomes, selected):
    return outcomes[1:].mean(axis=0) if selected == "uniform" else outcomes[selected]


def summary_for_roots(rows, panel):
    if not rows:
        return {"roots": 0}
    sampled = np.stack([[policy_outcome(root_targets(row, panel), row["choices"][name])
                         for name in ("keep", "uniform", *MODES)] for row in rows])
    draws = np.random.default_rng(47032).integers(len(rows), size=(10000, len(rows)))
    comparisons = {}
    for name, left, right in (("pair_minus_keep", 3, 0), ("pair_minus_uniform", 3, 1),
                              ("pair_minus_state_only", 3, 2)):
        difference = sampled[:, left] - sampled[:, right]
        comparisons[name] = {
            "delta": difference.mean(axis=0).tolist(),
            "ci95": np.quantile(difference[draws].mean(axis=1), [.025, .975], axis=0).T.tolist(),
        }
    diagnostics = {}
    for mode in MODES:
        brier, rmse_terms = [], []
        for row in rows:
            y = root_targets(row, panel)
            q = np.asarray(row["predictions"][mode])
            brier.append((q * q + (1 - 2 * q) * y).mean(axis=0))
            rmse_terms.append((((q[1:] - q[0]) - (y[1:] - y[0])) ** 2).mean(axis=0))
        diagnostics[mode] = {
            "brier": np.mean(brier, axis=0).tolist(),
            "paired_delta_rmse": np.sqrt(np.mean(rmse_terms, axis=0)).tolist(),
            "shops_chose_swap": sum(row["choices"][mode] != 0 for row in rows),
        }
    return {"roots": len(rows), "rates": dict(zip(("keep", "uniform", *MODES), sampled.mean(0).tolist(), strict=True)),
            "comparisons": comparisons, "diagnostics": diagnostics}


def evaluate(roots, predictions):
    rows = [{**root, "predictions": p, "choices": {"keep": 0, "uniform": "uniform",
             **{m: choice(p[m], m) for m in MODES}}} for root, p in zip(roots, predictions, strict=True)]
    groups = {"all": rows, "antes_2_3": [r for r in rows if r["ante"] <= 3],
              "antes_4_5": [r for r in rows if r["ante"] >= 4]}
    summaries = {label: {panel: summary_for_roots(part, panel) for panel in ("sampled", "natural")}
                 for label, part in groups.items()}
    return summaries, rows
