"""Learn the change in Ante 6 reach from a swap at the entry to Ante 5."""
from __future__ import annotations

import torch
from torch import nn

from shop_swap_critic import root_inputs


MARGIN = .05


class Ante5SwapDelta(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh())

    def forward(self, features):
        return self.net((features - self.center) / self.scale).squeeze(-1)


def examples(roots):
    features, targets, weights = [], [], []
    for root in roots:
        rows = root_inputs(root, "pair")[1:]
        features.append(rows)
        targets.append(torch.tensor(root["target_delta"], dtype=torch.float32))
        weights.append(torch.full((len(rows),), 1. / len(rows)))
    if not features:
        raise ValueError("No swap shops in a fitted split")
    return torch.cat(features), torch.cat(targets), torch.cat(weights)


def fit(train, development):
    torch.manual_seed(50571)
    x, y, w = examples(train)
    dx, dy, dw = examples(development)
    model = Ante5SwapDelta(x.shape[1])
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
    best, best_epoch, weights = float("inf"), 0, None
    for epoch in range(1, 41):
        for ids in torch.randperm(len(x)).split(64):
            error = (model(x[ids]) - y[ids]).square()
            loss = (error * w[ids]).sum() / w[ids].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            val = float(((model(dx) - dy).square() * dw).sum() / dw.sum())
        if val < best:
            best, best_epoch = val, epoch
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    zero_mse = float((dy.square() * dw).sum() / dw.sum())
    return model.eval(), {"epoch": best_epoch, "delta_mse": best, "zero_delta_mse": zero_mse}


@torch.inference_mode()
def choose(model, public_state, pairs):
    if not pairs:
        return None, []
    estimates = model(root_inputs({"public_state": public_state, "pairs": pairs}, "pair")[1:]).tolist()
    best = max(range(len(estimates)), key=estimates.__getitem__)
    return (best if estimates[best] >= MARGIN else None), estimates
