"""Frozen scoring/scaling bottleneck diagnosis. No policy/reward updates.

Baseline plays normally; diagnostic visible-best changes ONLY the card subset
after the actor has chosen PlayHand. It uses the existing approximate visible
score estimate, not the engine preview. Exact previews are offline diagnostics
on sampled baseline states only and never choose gameplay actions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from jackdaw.env import ActionType
from evaluate_ppo import load_policy
from factored_environment import FactoredEnvironment
from score_features import RichScoreHints
from analyze_counterfactual import clone_env, checked_step, paired_summary, state_signature, subsets
from reward_function import ProgressReward

MODEL=None
CONFIG=None


def init(checkpoint):
    global MODEL,CONFIG
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    MODEL,m=load_policy(Path(checkpoint));CONFIG=m['config']


def visible_choice(state,decision,hints=None):
    spec=state.actions.selection(ActionType.PlayHand)
    hints=hints or RichScoreHints(state.observation,spec)
    if not hints.has_completion:return decision,hints,False
    valid=[p for p in hints.scores if spec.can_finish(p)]
    if not valid:raise RuntimeError('No complete candidate')
    best=max(valid,key=lambda p:(hints.score(p),tuple(-i for i in p)))
    if hints.score(decision.card_target)>=hints.score(best):return decision,hints,False
    return state.actions.make_decision(ActionType.PlayHand,card_target=best),hints,True


def play_metrics(before,after):
    score=after.get('last_score') or {};trace=after.get('last_play') or {}
    target=before['blind']['chips'];current=before['game']['chips'];kind=score.get('hand_type')
    xmult=math.prod(float(e['x_mult']) for e in trace.get('events',[]) if e.get('x_mult') is not None)
    hand=before['hands'].get(kind,{})
    return dict(ante=before['game']['ante'],blind=before['blind']['key'],target=target,
        points=float(score['total']),chips=float(score['chips']),mult=float(score['mult']),xmult=xmult,
        level=hand.get('level'),base_chips=hand.get('chips'),base_mult=hand.get('mult'),kind=kind,
        ratio=float(score['total'])/target,remaining=max(0,target-current),
        hands_left=before['current_round']['hands_left'],money=before['game']['dollars'],jokers=len(before['jokers']))


def exact_diagnostic(root,chosen,observed):
    sig=state_signature(root);s=root._state;spec=s.actions.selection(ActionType.PlayHand)
    hints=RichScoreHints(s.observation,spec)
    if not hints.has_completion:return None
    valid=list(subsets(spec));best_visible,_,_=visible_choice(s,chosen,hints)
    exact=[]
    for p in valid:
        v=root._game.preview_play(p)
        exact.append(float(v.total))
    selected=exact[valid.index(chosen.card_target)];visible=exact[valid.index(best_visible.card_target)]
    if not math.isclose(selected,observed['points'],rel_tol=1e-8,abs_tol=1e-6):
        raise RuntimeError(f'Preview mismatch: {selected} != {observed["points"]}')
    if state_signature(root)!=sig:raise RuntimeError('Preview mutated root')
    best=max(exact);p=valid[int(np.argmax(exact))]
    return dict(**observed,legal=len(valid),chosen_cards=chosen.card_target,visible_cards=best_visible.card_target,
                oracle_cards=p,oracle_points=best,visible_points=visible,
                oracle_ratio=best/observed['target'],chosen_fraction_of_oracle=selected/best if best else 1.,
                visible_fraction_of_oracle=visible/best if best else 1.,
                visible_uncertain=hints.estimate(best_visible.card_target).uncertain)


@torch.no_grad()
def run(seed,index,override):
    env=FactoredEnvironment(back_keys=[CONFIG['deck']],stakes=[CONFIG['stake']],max_steps=CONFIG['max_steps'],reward_fn=ProgressReward())
    s=env.reset(seed=seed);env.enable_scoring_trace();rng=np.random.default_rng(41000+index)
    samples={};seen=Counter();last=None;hands=[];changed=0;steps=0
    while True:
        d=MODEL.act([s],deterministic=True).decisions[0];view=env.player_view
        if d.action_type==ActionType.PlayHand:
            a=view['game']['ante'];seen[a]+=1
            if override:
                d,_,c=visible_choice(s,d,MODEL._score_cache.get(s.actions.token));changed+=int(c)
            else:
                # One uniformly sampled played hand per reached Ante, plus the
                # final played hand. Exact previews happen only after the run.
                root=clone_env(env)
                last=(root,d,None,steps)
            r=checked_step(env,d);m=play_metrics(view,env.player_view);hands.append(m)
            if not override:
                last=(root,d,m,steps)
                if rng.integers(seen[a])==0:samples[a]=last
        else:r=checked_step(env,d)
        steps+=1
        if r.terminated or r.truncated:break
        s=r.state
    rows=[]
    if not override:
        for a,(root,d,m,j) in samples.items():
            q=exact_diagnostic(root,d,m)
            if q is not None:rows.append(dict(**q,sample='ante',step=j))
        if last is not None:
            root,d,m,j=last
            q=exact_diagnostic(root,d,m)
            if q is not None:rows.append(dict(**q,sample='last',step=j))
    return dict(seed=seed,mode='visible_best' if override else 'baseline',ante=r.ante,blinds=r.blinds_beaten,
                bosses=r.bosses_beaten,won=r.won,truncated=r.truncated and not r.terminated,steps=steps,
                changed=changed,hands=hands,headroom=rows)


def one(index):
    seed=f'SCALING_000{index:05d}'
    return dict(seed=seed,index=index,baseline=run(seed,index,False),visible_best=run(seed,index,True))


def summary(records):
    out={}
    for mode in ('baseline','visible_best'):
        rs=[r[mode] for r in records];stages=defaultdict(list)
        for r in rs:
            grouped=defaultdict(list)
            for h in r['hands']:grouped[h['ante']].append(h)
            for a,hs in grouped.items():
                stages[a].append({k:float(np.median([h[k] for h in hs if h[k] is not None])) for k in ('target','points','chips','mult','xmult','level','base_chips','base_mult','ratio')})
        out[mode]=dict(games=len(rs),mean_blinds=float(np.mean([r['blinds'] for r in rs])),wins=sum(r['won'] for r in rs),
                       reached={str(a):sum(r['ante']>=a for r in rs) for a in range(1,9)},
                       changed=sum(r['changed'] for r in rs),hands=sum(len(r['hands']) for r in rs),truncated=sum(r['truncated'] for r in rs),
                       ante={str(a):dict(n=len(v),**{k:float(np.median([q[k] for q in v])) for k in v[0]}) for a,v in sorted(stages.items())})
    stages=defaultdict(list)
    for r in records:
        for h in r['baseline']['headroom']:
            if h['sample']=='ante':stages[h['ante']].append(h)
    out['headroom']={str(a):dict(n=len(v),**{k:float(np.median([h[k] for h in v])) for k in ('ratio','oracle_ratio','chosen_fraction_of_oracle','visible_fraction_of_oracle')},
                        chosen_can_clear=sum(h['points']>=h['remaining'] for h in v),oracle_can_clear=sum(h['oracle_points']>=h['remaining'] for h in v),
                        uncertain=sum(h['visible_uncertain'] for h in v)) for a,v in sorted(stages.items())}
    out['paired_blinds']=paired_summary([r['visible_best']['blinds']-r['baseline']['blinds'] for r in records])
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--games',type=int,default=48);p.add_argument('--offset',type=int,default=0);p.add_argument('--workers',type=int,default=8)
    a=p.parse_args();assert a.games>0 and a.workers>0
    if a.out_dir.exists() and any(a.out_dir.iterdir()):p.error('Use new output')
    a.out_dir.mkdir(parents=True,exist_ok=True);h=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest();start=time.perf_counter();rs=[]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.checkpoint.resolve()),)) as pool:
        for f in as_completed([pool.submit(one,i) for i in range(a.offset,a.offset+a.games)]):
            r=f.result();rs.append(r);(a.out_dir/f"{r['seed']}.json").write_text(json.dumps(r,allow_nan=False),encoding='utf-8');print(len(rs),r['seed'],r['baseline']['blinds'],r['visible_best']['blinds'],flush=True)
    assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==h
    report={**summary(rs),'checkpoint_sha256':h,'checkpoint_unchanged':True,'elapsed_seconds':time.perf_counter()-start}
    (a.out_dir/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('Saved',a.out_dir/'summary.json',flush=True)


if __name__=='__main__':main()
