"""Replay fixed full-game validation seeds and measure late scoring capacity."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import torch
from jackdaw.env import ActionType

from analyze_counterfactual import clone_env, checked_step
from analyze_scaling import play_metrics, exact_diagnostic
from evaluate_ppo import load_policy
from factored_environment import FactoredEnvironment
from reward_function import ProgressReward


MODEL=None
CONFIG=None


def init(checkpoint):
    global MODEL,CONFIG
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    MODEL,meta=load_policy(Path(checkpoint));CONFIG=meta['config']


def resources(view):
    g=view['game']
    return dict(money=g['dollars'],jokers=len(view['jokers']),slots=g['joker_slots'],
                max_level=max(h['level'] for h in view['hands'].values()),
                sum_level=sum(h['level'] for h in view['hands'].values()),
                deck_size=view['deck_size'])


@torch.no_grad()
def run_chunk(seeds):
    envs=[FactoredEnvironment(back_keys=[CONFIG['deck']],stakes=[CONFIG['stake']],
                             max_steps=CONFIG['max_steps'],reward_fn=ProgressReward()) for _ in seeds]
    states=[e.reset(seed=s) for e,s in zip(envs,seeds,strict=True)]
    for e in envs:e.enable_scoring_trace()
    active=list(range(len(seeds)))
    rows=[dict(seed=s,antes={},steps=0) for s in seeds]
    first_roots=[{} for _ in seeds]
    last_roots=[None for _ in seeds]
    while active:
        decisions=MODEL.act([states[i] for i in active],deterministic=True).decisions
        remaining=[]
        for i,d in zip(active,decisions,strict=True):
            env=envs[i];row=rows[i];v=env.player_view;ante=v['game']['ante']
            stage=row['antes'].setdefault(str(ante),dict(entry=resources(v),hands=[],actions={},shop_actions={},shop_exits=[]))
            action=d.action_type.name
            stage['actions'][action]=stage['actions'].get(action,0)+1
            if v['phase']=='shop':
                stage['shop_actions'][action]=stage['shop_actions'].get(action,0)+1
                if d.action_type==ActionType.NextRound:stage['shop_exits'].append(resources(v))
            is_play=d.action_type==ActionType.PlayHand
            if is_play and ante in (4,5,6):
                root=clone_env(env)
            r=checked_step(env,d)
            row['steps']+=1
            if is_play:
                record=play_metrics(v,env.player_view)
                stage['hands'].append(record)
                if ante in (4,5,6):
                    first_roots[i].setdefault(ante,(root,d,record))
                    last_roots[i]=(ante,root,d,record)
            if r.terminated or r.truncated:
                row.update(ante=r.ante,blinds=r.blinds_beaten,bosses=r.bosses_beaten,
                           won=r.won,truncated=r.truncated and not r.terminated,
                           final_resources=resources(env.player_view))
            else:
                states[i]=r.state;remaining.append(i)
        active=remaining
    for i,row in enumerate(rows):
        row['first_hand_exact']={}
        # The engine preview is strictly a post-run diagnostic.
        for ante in (5,6):
            if ante in first_roots[i]:
                row['first_hand_exact'][str(ante)]=exact_diagnostic(*first_roots[i][ante])
        if not row['won'] and row['ante'] in (5,6) and last_roots[i] is not None:
            ante,root,decision,observed=last_roots[i]
            if ante==row['ante']:
                row['last_hand_exact']=exact_diagnostic(root,decision,observed)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--reference',type=Path,action='append',required=True,
                   help='Original greedy validation JSON, identical batch size')
    a=p.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):p.error('Use a new output directory')
    a.out_dir.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    expected={}
    for path in a.reference:
        for e in json.loads(path.read_text())['episodes']:
            if e['seed'] in expected:raise ValueError('Duplicate reference seed')
            expected[e['seed']]=e
    seeds=list(expected)
    batches=[seeds[i:i+8] for i in range(0,len(seeds),8)]
    records=[]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.checkpoint.resolve()),)) as pool:
        for f in as_completed([pool.submit(run_chunk,s) for s in batches]):
            for row in f.result():
                e=expected[row['seed']]
                row['reference_parity']=all(row[k]==e[k] for k in ('ante','blinds','bosses','won','truncated','steps'))
                (a.out_dir/f"{row['seed']}.json").write_text(json.dumps(row,allow_nan=False),encoding='utf-8')
                records.append(row)
            print(f'{len(records)}/{len(seeds)} games',flush=True)
    assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==h
    summary=dict(games=len(records),parity=sum(r['reference_parity'] for r in records),
                 reached={str(a):sum(r['ante']>=a for r in records) for a in range(1,9)},
                 bosses={str(a):sum(r['bosses']>=a for r in records) for a in range(1,9)},
                 wins=sum(r['won'] for r in records),sha256=h,checkpoint_unchanged=True)
    (a.out_dir/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(summary,flush=True)


if __name__=='__main__':main()
