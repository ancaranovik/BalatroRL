"""B3.8: frozen, paired shop-action interventions in the simulator.

Game clones are used only as independent environments. The model receives
the ordinary encoded player view and legal masks; no planning or training.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy, deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from jackdaw.env import ActionType, DirectAdapter

from evaluate_ppo import load_policy
from factored_environment import FactoredEnvironment
from policy_decoding import DecodingConfig
from replay_recording import observation_digest
from reward_function import RewardConfig, make_reward


def clone_env(env):
    """Fork live DirectAdapter, engine RNG and all episode bookkeeping.

    Encoded state/masks are read-only inputs shared at the branch point;
    every subsequent step builds its own new state. No live-game backend.
    """
    if env._done or type(env._env._adapter) is not DirectAdapter:
        raise ValueError("Need a nonterminal direct simulator")
    out = copy(env)
    out._env = copy(env._env)
    out._env._adapter = copy(env._env._adapter)
    out._env._adapter._game = env._game.clone()
    out._game = out._env._adapter.game
    out._player_view = deepcopy(env.player_view)
    out.reorder_history = deepcopy(env.reorder_history)
    # Explicit independent mutable episode configuration containers.
    out._env._back_keys = list(env._env._back_keys)
    out._env._stakes = list(env._env._stakes)
    return out


def action_key(d):
    return (d.action_type.name, d.entity_target, d.card_target)


def subsets(spec, prefix=()):
    mask = spec.next_mask(prefix)
    if mask[spec.stop_index]:
        yield prefix
    for i in np.flatnonzero(mask[:-1]):
        yield from subsets(spec, (*prefix, int(i)))


def enumerate_actions(context):
    """Enumerate complete legal factored actions, not a human-ranked subset."""
    for t in ActionType:
        if not context.type_mask[t]:
            continue
        mask = context.entity_mask(t)
        targets = (None,) if mask is None else np.flatnonzero(mask)
        for target in targets:
            e = None if target is None else int(target)
            spec = context.selection(t, e)
            for cards in (None,) if spec is None else subsets(spec):
                yield context.make_decision(t, entity_target=e, card_target=cards)


def checked_step(env, decision):
    r = env.step(decision)
    if r.error:
        raise RuntimeError(f"Simulator failure: {r.error}")
    return r


def state_signature(env):
    s = env._state
    return (observation_digest(s.observation), s.observation.reorder_context,
            s.actions.type_mask.tobytes(), env.blinds_beaten, env.bosses_beaten,
            env._env._step_count, env._env._free_moves, env.episode_return)


def termination(r):
    return (r.ante, r.blinds_beaten, r.bosses_beaten, r.won, r.terminated, r.truncated)


def describe_action(env, d):
    area = env._state.actions.entity_area(d.action_type)
    key = None
    if area is not None and d.entity_target is not None:
        cards = env.player_view['shop'][area.removeprefix('shop_')] if area.startswith('shop_') else env.player_view[area]
        key = cards[d.entity_target].get('key')
    return dict(type=d.action_type.name, entity=d.entity_target, card_target=d.card_target, item_key=key)


MODEL = None
CONFIG = None
HYBRID = DecodingConfig(.7,.7,0)
CONTINUATIONS = {'hybrid': HYBRID, 'adaptive07': DecodingConfig(0,0,0,repeat_temperature=.7)}


def init_worker(checkpoint):
    global MODEL, CONFIG
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    MODEL, meta = load_policy(Path(checkpoint))
    CONFIG = meta['config']


@torch.no_grad()
def play_branch(root, first, rng, greedy=False, decoding=HYBRID):
    branch = clone_env(root)
    start_blinds, start_bosses, start_return = root.blinds_beaten, root.bosses_beaten, root.episode_return
    start_step = root._env._step_count
    first_shop = True
    shop_actions = Counter()
    shop_purchases = []
    first_blind_ratio = None
    first_blind_points = 0.
    first_blind_target = None
    counts = Counter()
    torch.manual_seed(rng)
    d = first
    while True:
        v = branch.player_view
        action = d.action_type.name
        counts[action] += 1
        if first_shop and v['phase']=='shop':
            shop_actions[action] += 1
            if action in ('BuyCard','BuyAndUse','RedeemVoucher','OpenBooster'):
                shop_purchases.append(describe_action(branch,d)['item_key'])
        if action=='NextRound' or v['phase'] in ('selecting_hand','blind_select'):
            first_shop = False
        if action=='PlayHand' and first_blind_ratio is None and v.get('blind'):
            first_blind_target = float(v['blind']['chips'])
        r = checked_step(branch,d)
        if action=='PlayHand' and first_blind_ratio is None and first_blind_target:
            score = branch.player_view.get('last_score') or {}
            first_blind_points += float(score.get('total',0))
            if branch.blinds_beaten>start_blinds or r.terminated or r.truncated:
                first_blind_ratio = min(first_blind_points/first_blind_target, 1000.)
        if r.terminated or r.truncated:
            break
        d = MODEL.act([r.state], deterministic=greedy, decoding=None if greedy else decoding).decisions[0]
    return dict(rng=rng, greedy=greedy, blinds=r.blinds_beaten-start_blinds, bosses=r.bosses_beaten-start_bosses,
                won=r.won, ante=r.ante, truncated=r.truncated and not r.terminated, steps=branch._env._step_count-start_step,
                reward=r.episode_return-start_return, next_blind_score_ratio=first_blind_ratio,
                shop_actions=dict(shop_actions), shop_purchases=shop_purchases, actions=dict(counts),
                terminal_signature=list(termination(r)), terminal_digest=observation_digest(r.state.observation))


@torch.no_grad()
def play_branches_batched(root, actions, rng, batch_size=16, decoding=HYBRID, track_scores=False):
    """Frozen continuation with isolated per-branch RNG and batched encoders.

    No shared random stream between branches. Batched floating-point operations
    may perturb exact near-ties relative to the original single-state evaluator.
    Only ordinary policy inputs enter the model.
    """
    output=[]
    for start in range(0,len(actions),batch_size):
        chunk=actions[start:start+batch_size]
        envs=[clone_env(root) for _ in chunk]
        torch.manual_seed(rng)
        random_states=[torch.get_rng_state().clone() for _ in chunk]
        ratios=[defaultdict(list) for _ in chunk]
        results=[checked_step(e,d) for e,d in zip(envs,chunk,strict=True)]
        active=[i for i,r in enumerate(results) if not (r.terminated or r.truncated)]
        while active:
            states=[results[i].state for i in active]
            f=MODEL.encode([s.observation for s in states])
            nxt=[]
            for j,(i,s) in enumerate(zip(active,states,strict=True)):
                torch.set_rng_state(random_states[i])
                d=MODEL._one_path(f,j,s.actions,deterministic=False,replay=None,observation=s.observation,
                                  decoding=decoding)[0]
                random_states[i]=torch.get_rng_state()
                view=envs[i].player_view
                ante=view['game']['ante']
                measure=track_scores and d.action_type==ActionType.PlayHand and ante in (4,5)
                target=view['blind']['chips'] if measure else None
                r=checked_step(envs[i],d);results[i]=r
                if measure:
                    ratios[i][ante].append(float(envs[i].player_view['last_score']['total'])/target)
                if not (r.terminated or r.truncated):nxt.append(i)
            active=nxt
        for i,(e,r) in enumerate(zip(envs,results,strict=True)):
            output.append(dict(rng=rng,greedy=False,blinds=r.blinds_beaten-root.blinds_beaten,
                bosses=r.bosses_beaten-root.bosses_beaten,won=r.won,ante=r.ante,
                truncated=r.truncated and not r.terminated,steps=e._env._step_count-root._env._step_count,
                reward=r.episode_return-root.episode_return,terminal_signature=list(termination(r)),
                terminal_digest=observation_digest(r.state.observation)))
            if track_scores:
                output[-1]['median_score_ratio_by_ante']={str(a):float(np.median(v)) for a,v in ratios[i].items()}
    return output


@torch.no_grad()
def one_seed(seed, index, policy_rngs, batched=False, antes=None, continuation='hybrid'):
    """One independently seeded ordinary greedy game; uniform shop-visit root.

    Alternate preferred full/nonfull strata, fall back to available shops.
    Select a first shop decision per visit, not a state selected by outcome.
    """
    config = CONFIG
    env = FactoredEnvironment(back_keys=[config['deck']], stakes=[config['stake']], max_steps=config['max_steps'],
                              reward_fn=make_reward(config['reward_profile'],RewardConfig(**config['reward_config'])))
    s = env.reset(seed=seed)
    rng = np.random.default_rng(38700+index)
    preferred_full = index%2 == 0
    roots = {False:None, True:None}
    seen = Counter()
    in_visit = False
    while True:
        v = env.player_view
        shop = v['phase']=='shop'
        if shop and not in_visit:
            full = len(v['jokers'])>=v['game']['joker_slots']
            if int(s.actions.type_mask.sum()) > 1 and (antes is None or v['game']['ante'] in antes):
                seen[full] += 1
                if rng.integers(seen[full])==0:
                    roots[full] = clone_env(env)
            in_visit = True
        d = MODEL.act([s], deterministic=True).decisions[0]
        r = checked_step(env,d)
        if d.action_type==ActionType.NextRound or env.player_view['phase'] in ('blind_select','selecting_hand'):
            in_visit = False
        if r.terminated or r.truncated:
            break
        s=r.state
    root = roots[preferred_full] or roots[not preferred_full]
    if root is None:
        return dict(seed=seed,index=index,skip='no eligible shop visit',original=list(termination(r)))
    sig = state_signature(root)
    s = root._state
    actions = list(enumerate_actions(s.actions))
    chosen = MODEL.act([s],deterministic=True)
    base = chosen.decisions[0]
    keys = [action_key(d) for d in actions]
    if len(set(keys))!=len(keys) or action_key(base) not in keys:
        raise RuntimeError('Incomplete/duplicate legal action enumeration')
    base_idx = keys.index(action_key(base))
    # Verify full greedy clone continuation reproduces the original trajectory.
    parity = play_branch(root,base,policy_rngs[0],greedy=True)
    if (parity['terminal_signature']!=list(termination(r)) or
        parity['terminal_digest']!=observation_digest(r.state.observation) or
        abs(parity['reward']-(r.episode_return-root.episode_return))>1e-8):
        raise RuntimeError(f'Clone parity failed at {seed}')
    # Evaluate base-policy log probability of every legal action under same state.
    probs = MODEL.evaluate_actions([s]*len(actions),actions).log_probs.exp().tolist()
    if abs(sum(probs)-1)>2e-4:
        raise RuntimeError(f'Enumerated joint probability mass={sum(probs)}')
    rows = []
    for i,d in enumerate(actions):
        row = {**describe_action(root,d),'id':i,'base_probability':probs[i],
               'type_probability':float(chosen.base_type_probs[0,int(d.action_type)]),
               'trials':[]}
        if not batched:
            for policy_rng in policy_rngs:
                row['trials'].append(play_branch(root,d,policy_rng,decoding=CONTINUATIONS[continuation]))
        rows.append(row)
    if batched:
        for policy_rng in policy_rngs:
            trials=play_branches_batched(root,actions,policy_rng,decoding=CONTINUATIONS[continuation],track_scores=antes is not None)
            for row,trial in zip(rows,trials,strict=True):
                row['trials'].append(trial)
    if state_signature(root)!=sig:
        raise RuntimeError('Branch mutated root')
    v=root.player_view
    return dict(seed=seed,index=index,preferred_full=preferred_full,available_visits={str(k):v for k,v in seen.items()},
                root_step=root._env._step_count,ante=v['game']['ante'],dollars=v['game']['dollars'],
                joker_keys=[x['key'] for x in v['jokers']],full=len(v['jokers'])>=v['game']['joker_slots'],
                initial_blinds=root.blinds_beaten,initial_bosses=root.bosses_beaten,critic_value=float(chosen.values[0]),
                original=list(termination(r)),baseline=base_idx,parity=parity,actions=rows)


def paired_summary(values):
    d=np.array(values,dtype=float)
    if not len(d):return dict(n=0)
    ci=np.quantile(np.random.default_rng(38123).choice(d,(10000,len(d)),replace=True).mean(1),[.025,.975])
    return dict(n=len(d),mean=float(d.mean()),ci95=ci.tolist(),positive=int((d>0).sum()),zero=int((d==0).sum()),negative=int((d<0).sum()))


def summarize(records):
    valid=[x for x in records if 'actions' in x]
    groups=defaultdict(list)
    best_select=[]
    baseline_wins=total_trials=0
    for root in valid:
        base=root['actions'][root['baseline']]
        b=base['trials'];baseline_wins+=sum(t['won'] for t in b); total_trials+=len(b)
        by_type=defaultdict(list)
        alternatives=[]
        for a in root['actions']:
            if a['id']!=root['baseline']:
                by_type[a['type']].append(a);alternatives.append(a)
        for name,alts in by_type.items():
            for field in ('blinds','bosses','won','reward'):
                delta=np.mean([float(t[field])-float(b[j][field]) for a in alts for j,t in enumerate(a['trials'])])
                groups[(name,field,'all')].append(delta)
                groups[(name,field,'full' if root['full'] else 'open')].append(delta)
        # Select by first replicate only; test on independent policy RNG replicates.
        if alternatives and len(b)>1:
            pick=max(alternatives,key=lambda a:(a['trials'][0]['blinds'], -a['id']))
            for field in ('blinds','bosses','won','reward'):
                delta=np.mean([float(t[field])-float(b[j][field]) for j,t in enumerate(pick['trials']) if j>0])
                groups[('selected_alternative',field,'all')].append(delta)
            best_select.append(dict(seed=root['seed'],type=pick['type'],entity=pick['entity'],
                                    discovery_delta=pick['trials'][0]['blinds']-b[0]['blinds'],
                                    confirmation_delta=float(np.mean([t['blinds']-b[j]['blinds'] for j,t in enumerate(pick['trials']) if j>0])),
                                    base_probability=pick['base_probability']))
    return dict(games=len(records),roots=len(valid),full=sum(r['full'] for r in valid),
                ante_counts=dict(Counter(r['ante'] for r in valid)),baseline_types=dict(Counter(r['actions'][r['baseline']]['type'] for r in valid)),
                baseline_wins=baseline_wins,baseline_trials=total_trials,
                candidate_actions=sum(len(r['actions']) for r in valid),
                branch_trials=sum(len(a['trials']) for r in valid for a in r['actions']),
                groups={f'{t}/{f}/{s}':paired_summary(v) for (t,f,s),v in sorted(groups.items())},selected=best_select)


def summarize_focused(records):
    """Discovery RNG selects only strictly better actions; confirm on later RNGs."""
    rows=[]
    deltas=defaultdict(list)
    totals=Counter()
    for root in records:
        if 'actions' not in root:
            continue
        base=root['actions'][root['baseline']]
        pick=max(root['actions'],key=lambda a:(a['trials'][0]['blinds'],a['id']==base['id'],a['base_probability'],-a['id']))
        b,c=base['trials'][1:],pick['trials'][1:]
        row=dict(seed=root['seed'],ante=root['ante'],full=root['full'],base_type=base['type'],
                 selected_type=pick['type'],selected_item=pick['item_key'],selected_id=pick['id'],
                 changed=pick['id']!=base['id'],discovery_delta=pick['trials'][0]['blinds']-base['trials'][0]['blinds'],
                 selected_probability=pick['base_probability'])
        for name,metric in [('blinds',lambda t:t['blinds']),('boss5',lambda t:root['initial_bosses']+t['bosses']>=5),
                            ('boss6',lambda t:root['initial_bosses']+t['bosses']>=6),('won',lambda t:t['won'])]:
            before,after=[sum(metric(t) for t in series) for series in (b,c)]
            totals['baseline_'+name]+=before;totals['selected_'+name]+=after
            delta=(after-before)/len(b)
            row[name+'_delta']=delta
            deltas[name].append(delta)
        totals['confirmation_trials']+=len(b)
        for ante in ('4','5'):
            diffs=[]
            for x,y in zip(b,c,strict=True):
                u=x.get('median_score_ratio_by_ante',{}).get(ante)
                v=y.get('median_score_ratio_by_ante',{}).get(ante)
                if u is not None and v is not None:
                    diffs.append(v-u)
            if diffs:
                deltas['common_ante'+ante+'_score_ratio'].append(float(np.mean(diffs)))
        rows.append(row)
    return dict(roots=len(rows),changed=sum(r['changed'] for r in rows),totals=dict(totals),
                comparisons={k:paired_summary(v) for k,v in deltas.items()},selected=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--games',type=int,default=32)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--policy-rngs',type=int,nargs='+',default=[777,1789,2026])
    p.add_argument('--batched',action='store_true',help='batch branch encoders, independent policy RNG per branch')
    p.add_argument('--antes',type=int,nargs='+',choices=range(1,9))
    p.add_argument('--continuation',choices=CONTINUATIONS,default='hybrid')
    p.add_argument('--seed-prefix',default='CF38')
    p.add_argument('--resume',action='store_true',help='continue the exact collection described by its manifest')
    a=p.parse_args()
    if min(a.games,a.workers)<1 or a.offset<0 or len(set(a.policy_rngs))!=len(a.policy_rngs):p.error('Invalid options')
    if a.antes is not None and (not a.batched or len(a.policy_rngs)<2):p.error('Focused comparison needs batched branches and at least two policy RNGs')
    if not a.seed_prefix.isalnum():p.error('Seed prefix must be alphanumeric')
    if a.out_dir.exists() and any(a.out_dir.iterdir()) and not a.resume:p.error('Use a new directory or --resume')
    a.out_dir.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    manifest=dict(sha256=digest,seed_prefix=a.seed_prefix,offset=a.offset,games=a.games,
                  policy_rngs=a.policy_rngs,batched=a.batched,antes=a.antes,continuation=a.continuation)
    manifest_path=a.out_dir/'manifest.json'
    if manifest_path.exists():
        if not a.resume or json.loads(manifest_path.read_text())!=manifest:p.error('Collection manifest mismatch')
    else:
        if any(a.out_dir.iterdir()):p.error('Cannot resume a collection without a manifest')
        manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    start=time.perf_counter();results=[];pending=[]
    for i in range(a.offset,a.offset+a.games):
        seed=f'{a.seed_prefix}_{i:08d}'
        path=a.out_dir/f'{seed}.json'
        if path.exists():
            row=json.loads(path.read_text())
            if row['seed']!=seed or row['index']!=i:p.error('Saved row mismatch')
            results.append(row)
        else:
            pending.append((seed,i))
    if results:print(f'Resuming with {len(results)}/{a.games} saved games',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init_worker,initargs=(str(a.checkpoint.resolve()),)) as pool:
        futures=[pool.submit(one_seed,seed,i,a.policy_rngs,a.batched,a.antes,a.continuation) for seed,i in pending]
        for f in as_completed(futures):
            r=f.result();results.append(r)
            path=a.out_dir/f"{r['seed']}.json"
            temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
            temp.replace(path)
            print(f"{len(results)}/{a.games} {r['seed']}: ante={r.get('ante')}, full={r.get('full')}, candidates={len(r.get('actions',[]))}",flush=True)
    assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==digest
    results.sort(key=lambda r:r['index'])
    summary={**summarize(results), 'checkpoint':str(a.checkpoint),'sha256':digest,
             'policy_rngs':a.policy_rngs,'batched':a.batched,'antes':a.antes,'continuation':a.continuation,
             'seed_prefix':a.seed_prefix,'elapsed_seconds':time.perf_counter()-start,'checkpoint_unchanged':True}
    if a.antes is not None:
        summary['focused']=summarize_focused(results)
    (a.out_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Saved {a.out_dir/"summary.json"}',flush=True)


if __name__=='__main__':
    main()
