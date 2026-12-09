"""Training-only, sampled shop preferences from matched policy continuations."""
from dataclasses import dataclass
from collections import Counter, defaultdict
import math

import numpy as np
import torch

from factored_environment import DecisionState
from action_interface import Decision


ROOTS_PER_UPDATE = 4
ALTERNATIVES = 3
TRIALS = 2
LOG_ODDS_CAP = .2
SAMPLING_MODES = ("uniform", "balanced")
MID_ANTES = (3, 4, 5)


@dataclass(frozen=True)
class CounterfactualBatch:
    state: DecisionState
    actions: tuple[Decision, ...]
    old_log_probs: torch.Tensor
    directions: torch.Tensor
    weights: torch.Tensor


class ShopSampler:
    def __init__(self, seed, policy_step, sampling="uniform"):
        if sampling not in SAMPLING_MODES:
            raise ValueError("Unknown counterfactual sampling mode")
        self.rng = np.random.default_rng([seed, policy_step or 0, 315])
        self.sampling = sampling
        self.roots = []
        self.seen = 0
        self.strata = {True: [], False: []}
        self.strata_seen = Counter()
        self.eligible_by_ante = Counter()

    def observe(self, env, decision):
        from analyze_counterfactual import clone_env
        if env._state.actions.type_mask.sum() <= 1:
            return
        self.seen += 1
        if self.sampling == "balanced":
            ante = env.player_view["game"]["ante"]
            self.eligible_by_ante[str(ante)] += 1
            mid = ante in MID_ANTES
            self.strata_seen[mid] += 1
            roots, seen = self.strata[mid], self.strata_seen[mid]
        else:
            roots, seen = self.roots, self.seen
        # Fill every reservoir slot before replacing any existing sample.
        if len(roots) < ROOTS_PER_UPDATE:
            roots.append((clone_env(env), decision))
            return
        j = int(self.rng.integers(seen))
        if j >= ROOTS_PER_UPDATE:
            return
        roots[j] = (clone_env(env), decision)

    def selected_roots(self):
        if self.sampling == "uniform":
            return self.roots
        # Reserve two slots for each stratum when available. Fill vacancies
        # from the other stratum's independent reservoir.
        groups = [[roots[int(i)] for i in self.rng.permutation(len(roots))]
                  for roots in self.strata.values()]
        quota = ROOTS_PER_UPDATE // 2
        chosen = [root for group in groups for root in group[:quota]]
        spare = [root for group in groups for root in group[quota:]]
        chosen.extend(spare[:ROOTS_PER_UPDATE-len(chosen)])
        return [chosen[int(i)] for i in self.rng.permutation(len(chosen))]

    @torch.no_grad()
    def evaluate(self, model, config):
        from analyze_counterfactual import enumerate_actions, action_key, state_signature
        batches = []
        stats = dict(cf_roots=0, cf_candidates=0, cf_trials=0, cf_sim_steps=0,
                     cf_truncated=0, cf_pairs=0, cf_better_alternatives=0)
        alternative_types=Counter();preferred_types=Counter()
        roots_by_ante=Counter();pairs_by_ante=Counter()
        # Counterfactual sampling never advances the main rollout's Torch RNG.
        with torch.random.fork_rng(devices=[]):
            for root, original in self.selected_roots():
                signature = state_signature(root)
                alternatives = [d for d in enumerate_actions(root._state.actions)
                                if action_key(d) != action_key(original)]
                if not alternatives:
                    continue
                actions = (original, *select_alternatives(alternatives,self.rng,self.sampling))
                alternative_types.update(d.action_type.name for d in actions[1:])
                trials = []
                stats['cf_roots'] += 1
                ante = str(root.player_view["game"]["ante"])
                roots_by_ante[ante] += 1
                stats['cf_candidates'] += len(actions)
                for _ in range(TRIALS):
                    seed = int(self.rng.integers(0,2**31))
                    returns, steps, truncated = branch_returns(root,actions,model,config,seed)
                    stats['cf_trials'] += len(actions)
                    stats['cf_sim_steps'] += steps
                    stats['cf_truncated'] += sum(truncated)
                    trials.append(returns)
                if state_signature(root)!=signature:
                    raise RuntimeError('Counterfactual branch mutated root')
                batch = make_batch(root._state, actions, model, trials)
                if batch is not None:
                    batches.append(batch)
                    stats['cf_pairs'] += int((batch.weights>0).sum())
                    pairs_by_ante[ante] += int((batch.weights>0).sum())
                    stats['cf_better_alternatives'] += int(((batch.weights>0)&(batch.directions>0)).sum())
                    preferred_types.update((d if sign>0 else original).action_type.name
                        for d,sign,w in zip(actions[1:],batch.directions,batch.weights,strict=True) if w>0)
        stats['cf_alternative_types']=dict(alternative_types)
        stats['cf_preferred_types']=dict(preferred_types)
        stats['cf_roots_by_ante']=dict(roots_by_ante)
        stats['cf_pairs_by_ante']=dict(pairs_by_ante)
        if self.sampling == "balanced":
            stats['cf_eligible_by_ante']=dict(self.eligible_by_ante)
        return tuple(batches),stats


def select_alternatives(alternatives,rng,sampling):
    limit=min(ALTERNATIVES,len(alternatives))
    if sampling=="uniform":
        return [alternatives[int(i)] for i in rng.choice(len(alternatives),size=limit,replace=False)]
    groups=defaultdict(list)
    for action in alternatives:
        groups[action.action_type].append(action)
    selected=[]
    # Each round samples distinct legal types uniformly, then one complete
    # action uniformly inside each type. Revisit a type only if necessary.
    while len(selected)<limit:
        types=[t for t,v in groups.items() if v]
        for index in rng.permutation(len(types))[:limit-len(selected)]:
            candidates=groups[types[int(index)]]
            selected.append(candidates.pop(int(rng.integers(len(candidates)))))
    return selected


@torch.no_grad()
def branch_returns(root, actions, model, config, seed):
    """Matched initial engine RNG and isolated policy RNG per legal action."""
    from analyze_counterfactual import clone_env, checked_step
    branches = [clone_env(root) for _ in actions]
    torch.manual_seed(seed)
    rng_states = [torch.get_rng_state().clone() for _ in actions]
    results = [checked_step(e,d) for e,d in zip(branches,actions,strict=True)]
    totals = [r.reward for r in results]
    discount = [config.gamma]*len(actions)
    steps = len(actions)
    active = [i for i,r in enumerate(results) if not (r.terminated or r.truncated)]
    while active:
        states = [results[i].state for i in active]
        features = model.encode([s.observation for s in states])
        nxt = []
        for j,(i,s) in enumerate(zip(active,states,strict=True)):
            torch.set_rng_state(rng_states[i])
            shop = branches[i].player_view['phase']=='shop'
            epsilon = config.type_exploration if shop or config.outside_shop_exploration is None else config.outside_shop_exploration
            decision = model._one_path(features,j,s.actions,deterministic=False,replay=None,
                observation=s.observation,type_exploration=epsilon,
                training_type_temperature=config.shop_type_temperature if shop else 1.)[0]
            rng_states[i] = torch.get_rng_state()
            r = checked_step(branches[i],decision)
            results[i] = r
            totals[i] += discount[i]*r.reward
            discount[i] *= config.gamma
            steps += 1
            if not (r.terminated or r.truncated):
                nxt.append(i)
        active = nxt
    truncated = [r.truncated and not r.terminated for r in results]
    return [None if t else float(v) for t,v in zip(truncated,totals,strict=True)],steps,truncated


@torch.no_grad()
def make_batch(state, actions, model, trials):
    """Keep only nonzero, same-sign return differences in both draws."""
    directions=[];weights=[]
    for i in range(1,len(actions)):
        deltas=[row[i]-row[0] for row in trials if row[i] is not None and row[0] is not None]
        direction=0.
        if len(deltas)==TRIALS and all(math.isfinite(d) for d in deltas):
            if all(d>0 for d in deltas):direction=1.
            elif all(d<0 for d in deltas):direction=-1.
        directions.append(direction)
        weights.append(min(abs(float(np.mean(deltas)))/2.,1.) if direction else 0.)
    if not any(weights):
        return None
    # Base policy likelihood, without the behavior exploration floor.
    old=model.evaluate_actions([state]*len(actions),actions).log_probs.detach()
    return CounterfactualBatch(state,actions,old,torch.tensor(directions),torch.tensor(weights))


def preference_loss(model,batch):
    """Bound positive log-odds change relative to the rollout policy."""
    logp=model.evaluate_actions([batch.state]*len(batch.actions),batch.actions).log_probs
    change=(logp[1:]-logp[0])-(batch.old_log_probs[1:]-batch.old_log_probs[0])
    improvement=batch.directions*change
    return -(batch.weights*improvement.clamp(max=LOG_ODDS_CAP)).sum()/len(batch.weights)
