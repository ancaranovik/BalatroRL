"""Player-visible scoring hints; estimates, never engine score previews."""
from itertools import combinations
import math

import numpy as np

from observation_encoder import CARD_SCHEMA, HAND_LEVEL_SCHEMA, HANDS, RANKS, SUITS, GLOBAL_SCHEMA
from visible_heuristic import basic_hand_score, category, decode_log


SCORE_FEATURE_VERSION = "visible-base-score-v1"
SCORE_FEATURE_DIM = 4
RICH_SCORE_FEATURE_VERSION = "visible-joker-planet-score-v2"
RICH_SCORE_FEATURE_DIM = 12


class ScoreHints:
    """For a selected prefix, describe each next card and the STOP option.

    Exact enumeration here refers only to our approximate visible score formula.
    The action space itself is never enumerated, shortened, or reweighted by rules.
    """

    def __init__(self, observation, selection):
        a = observation.arrays
        rank_values = dict(zip(RANKS, range(2, 15), strict=True))
        self.cards = [(rank_values.get(category(row, CARD_SCHEMA, "rank", RANKS)),
                       category(row, CARD_SCHEMA, "suit", SUITS)) for row in a["hand"]]
        self.levels = {kind: (decode_log(row[HAND_LEVEL_SCHEMA.index["chips"]], 100),
                             decode_log(row[HAND_LEVEL_SCHEMA.index["mult"]], 10))
                       for kind, row in zip(HANDS, a["hands"], strict=True)}
        g = a["global"]
        self.remaining = max(1., decode_log(g[GLOBAL_SCHEMA.index["blind_chips"]], 300)
                             - decode_log(g[GLOBAL_SCHEMA.index["chips"]], 300))
        self.scores = {}
        self.best = {}
        allowed = np.flatnonzero(selection.allowed).tolist()
        # Avoid combinatorial blowup in unusually large hands. Every prefix
        # still gets its own score estimate; only best-completion hints are absent.
        cost = sum(math.comb(len(allowed), k) for k in range(selection.minimum, selection.maximum+1))
        self.has_completion = cost <= 3000
        if self.has_completion:
            for k in range(selection.minimum, selection.maximum+1):
                for combo in combinations(allowed, k):
                    if selection.can_finish(combo):
                        score = self.score(combo)
                        for j in range(k+1):
                            prefix = combo[:j]
                            self.best[prefix] = max(score, self.best.get(prefix, 0.))

    def score(self, prefix):
        if not prefix:
            return 0.
        if prefix not in self.scores:
            self.scores[prefix] = basic_hand_score([self.cards[j] for j in prefix], self.levels)
        return self.scores[prefix]

    def features(self, prefix, mask):
        out = np.zeros((len(mask), SCORE_FEATURE_DIM), np.float32)
        for token in np.flatnonzero(mask):
            stop = token == len(self.cards)
            p = prefix if stop else (*prefix, int(token))
            score = self.score(p)
            best = score if stop else self.best.get(p, 0.)
            out[token] = (math.log1p(min(score, 1e300))/math.log1p(300),
                          min(score/self.remaining, 2.),
                          math.log1p(min(best, 1e300))/math.log1p(300),
                          float(stop or self.has_completion))
        return out


class RichScoreHints(ScoreHints):
    """B2: same legal choices, richer visible Chips/Mult/Planet estimates."""

    def __init__(self, observation, selection):
        from visible_score import VisibleScorer
        self.scorer = VisibleScorer(observation)
        self.estimates = {}
        super().__init__(observation, selection)

    def estimate(self, prefix):
        if prefix not in self.estimates:
            self.estimates[prefix] = self.scorer.estimate(prefix)
        return self.estimates[prefix]

    def score(self, prefix):
        if not prefix:
            return 0.
        if prefix not in self.scores:
            self.scores[prefix] = self.estimate(prefix).total
        return self.scores[prefix]

    def features(self, prefix, mask):
        out = np.zeros((len(mask), RICH_SCORE_FEATURE_DIM), np.float32)
        out[:, :SCORE_FEATURE_DIM] = super().features(prefix, mask)
        def log(value, scale):
            return math.log1p(max(0., min(value, 1e300)))/math.log1p(scale)
        for token in np.flatnonzero(mask):
            p = prefix if token == len(self.cards) else (*prefix, int(token))
            e = self.estimate(p)
            out[token, SCORE_FEATURE_DIM:] = (
                log(e.base_chips, 100), log(e.base_mult, 10),
                log(e.chips, 100), log(e.mult, 10), log(e.xmult, 10),
                float(e.uncertain), log(e.planet_count, 2), log(e.planet_total, 300))
        return out
