"""Inference-only factor temperatures and descriptive conditional diagnostics.

Zero means local argmax. Positive T samples softmax(logits/T). No action,
entity, Joker or card receives a manually assigned preference.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
import math

from torch.distributions import Categorical


@dataclass(frozen=True)
class DecodingConfig:
    type_temperature: float = 1.0
    entity_temperature: float = 1.0
    card_temperature: float = 1.0
    repeat_temperature: float = 0.0

    def __post_init__(self):
        if any(not math.isfinite(t) or t < 0 for t in
               (self.type_temperature, self.entity_temperature, self.card_temperature,
                self.repeat_temperature)):
            raise ValueError("Temperatures must be finite and nonnegative; zero means greedy")

    def temperature(self, factor):
        return getattr(self, factor + "_temperature")

    def for_observation(self, observation):
        # ReorderHistory stores cumulative repeats/10 within the current
        # free-move streak. It resets after any non-reorder move.
        if self.repeat_temperature > 0 and observation.reorder_context[2] > 0:
            return replace(self, type_temperature=self.repeat_temperature,
                           entity_temperature=self.repeat_temperature)
        return self


def tempered_distribution(base: Categorical, temperature: float) -> Categorical:
    # Greedy selection still reports the original policy likelihood, matching
    # the historical deterministic=True API. It is not a stochastic likelihood.
    if temperature in (0, 1):
        return base
    return Categorical(logits=base.logits / temperature)


class DecodingTrace:
    """Aggregates only non-forced choices; includes STOP as a card token.

    Conditional statistics describe visited paths, not full joint entropy or
    comparable state distributions across policies. Base stats always use T=1.
    """
    def __init__(self):
        self.groups = defaultdict(lambda: defaultdict(float))

    def record(self, phase, action, choices):
        for factor, base, used, token, mask, stop in choices:
            count = int(mask.sum())
            stats = {"tokens": 1, "stop_tokens": int(stop is not None and token == stop), "choices": 0}
            if count > 1:
                probs = base.probs
                top = probs.topk(2).values
                entropy = float(base.entropy())
                stats.update(choices=1, base_top1=float(top[0]),
                             base_top1_minus_top2=float(top[0] - top[1]),
                             base_entropy=entropy, used_entropy=float(used.entropy()),
                             base_normalized_entropy=entropy / math.log(count),
                             nongreedy=int(token != int(probs.argmax())))
            for key in (factor, f"{phase}/{factor}", f"{phase}/{action}/{factor}"):
                row = self.groups[key]
                for metric, value in stats.items():
                    row[metric] += value

    def summary(self):
        result = {}
        for key, raw in sorted(self.groups.items()):
            n = raw["choices"]
            result[key] = {k: (int(v) if k in {"tokens", "choices", "stop_tokens"}
                               else v / n if n else None) for k, v in raw.items()}
        return result
