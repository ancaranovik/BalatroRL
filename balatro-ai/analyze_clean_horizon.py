"""B4.3 observational public-only diagnostic. No PPO updates or counterfactuals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from jackdaw.env import ActionType as A
from jackdaw.env.action_space import FREE_ACTION_TYPES

from action_interface import NUM_TYPES
from evaluate_ppo import load_policy
from factored_environment import FactoredEnvironment
from reward_function import RewardConfig, make_reward
from replay_recording import observation_digest


ROOT=Path(__file__).resolve().parent
CHECKPOINT=ROOT/'runs/clean_pair_2m/baseline/step_002000000.pt'
OUT=ROOT/'runs/b43_public_horizon'
HORIZONS=np.array([1,3,6])


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def resources(v):
    return [float(v['game']['dollars']),len(v['jokers']),len(v['consumables']),
            sum(h['level'] for h in v['hands'].values()),len(v['deck']),v['game']['joker_slots']]


def simple(v,blinds):
    g=v['game'];s=v.get('last_score') or {}
    # All inputs available before the selected action. Counts, not rankings.
    return [g['ante'],blinds,g['dollars'],g['joker_slots'],len(v['jokers']),len(v['consumables']),
            g['consumable_slots'],g['hand_size'],len(v['deck']),g['interest_cap'],g['bankrupt_at'],
            g['chips'],v['current_round']['reroll_cost'],v['current_round']['free_rerolls'],
            sum(h['level'] for h in v['hands'].values()),max(h['level'] for h in v['hands'].values()),
            math.log1p(max(0.,float(s.get('total',0)))),math.log1p(max(0.,float(s.get('chips',0)))),
            math.log1p(max(0.,float(s.get('mult',0))))]


def inventory():
    replay_dir=CHECKPOINT.parent/'replays';seen=set();counts=Counter();outcomes=Counter();late=[]
    by_ante=defaultdict(lambda:dict(shops=0,actions=Counter(),game_ratios=defaultdict(list),terminal=0,game_seeds=set(),dollars_on_exit=[]))
    for path in sorted(replay_dir.rglob('*.json.gz')):
        if path.parent.name.endswith('-top'):continue
        with gzip.open(path,'rt',encoding='utf-8') as f:d=json.load(f)
        if d['seed'] in seen:raise ValueError('Duplicate periodic seed')
        seen.add(d['seed']);counts['periodic_games']+=1
        if d['metadata']['information_mode']!='public-v2' or not d['seed'].startswith('TRAIN_42001_'):
            raise ValueError('Unexpected replay provenance')
        end=d['steps'][-1];last=end['policy']['policy_step'];counts['periodic_steps']+=len(d['steps'])
        if last<1500000:continue
        counts['late_games']+=1;outcomes[str(d['summary']['ante'])]+=1
        late.append(d['summary']['blinds']);v=d['initial']['view']
        for s in d['steps']:
            a=s['action']['type'];ante=v['game']['ante'];row=by_ante[ante];after=s['after']['view']
            if v['phase']=='shop' and a not in {x.name for x in FREE_ACTION_TYPES}:
                row['shops']+=1;row['actions'][a]+=1;row['game_seeds'].add(d['seed'])
                if a=='NextRound':row['dollars_on_exit'].append(v['game']['dollars'])
            if a=='PlayHand' and v.get('blind') and after.get('last_score') and v['blind']['chips']>0:
                score=float(after['last_score']['total']);target=float(v['blind']['chips'])
                row['game_ratios'][d['seed']].append(score/target)
            v=after
        by_ante[d['summary']['ante']]['terminal']+=1
    report=dict(counts=dict(counts),late_terminal_ante=dict(outcomes),late_mean_blinds=float(np.mean(late)),by_ante={})
    for a,r in sorted(by_ante.items()):
        ratios=[float(np.median(v)) for v in r['game_ratios'].values()]
        report['by_ante'][str(a)]=dict(shop_decisions=r['shops'],shop_games=len(r['game_seeds']),actions=dict(r['actions']),
            score_games=len(ratios),median_game_score_ratio=float(np.median(ratios)) if ratios else None,
            terminal=r['terminal'],mean_exit_dollars=float(np.mean(r['dollars_on_exit'])) if r['dollars_on_exit'] else None)
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/'replay_inventory.json'
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(report),flush=True)


@torch.no_grad()
def collect_games(model, c, *, seed_prefix, first_game, count, policy_seed, predict_shop=None):
    """Collect ordinary PPO trajectories, with optional frozen pre-action probabilities."""
    torch.manual_seed(policy_seed)
    rows=[];episodes=[]
    for start in range(first_game, first_game + count, 8):
        batch_size = min(8, first_game + count - start)
        seeds = [f'{seed_prefix}_{start+i:08d}' for i in range(batch_size)]
        envs=[FactoredEnvironment(back_keys=[c['deck']],stakes=[c['stake']],max_steps=c['max_steps'],information_mode='public-v2',
            reward_fn=make_reward(c['reward_profile'],RewardConfig(**c['reward_config']))) for _ in seeds]
        states=[e.reset(seed=seed) for e, seed in zip(envs, seeds, strict=True)]
        active=list(range(batch_size));pending=[[] for _ in envs];tapes=[[] for _ in envs];blinds=[0]*batch_size;bosses=[0]*batch_size
        while active:
            obs=[states[i] for i in active]
            action=model.act(obs,type_exploration=c['type_exploration'],outside_shop_exploration=c['outside_shop_exploration'],shop_type_temperature=c['shop_type_temperature'])
            chosen=[j for j,i in enumerate(active) if envs[i].player_view['phase']=='shop' and action.decisions[j].action_type not in FREE_ACTION_TYPES]
            features=model.encode([obs[j].observation for j in chosen]) if chosen else None
            simple_rows = [simple(envs[active[j]].player_view, blinds[active[j]]) for j in chosen]
            probabilities = None
            if chosen and predict_shop is not None:
                probabilities = predict_shop({
                    "simple": np.asarray(simple_rows, dtype=np.float32),
                    "critic": action.values[chosen, None].numpy(),
                    "state": torch.cat((features.context, action.values[chosen, None]), dim=1).numpy(),
                })
            position={j:k for k,j in enumerate(chosen)};remaining=[]
            for j,i in enumerate(active):
                e=envs[i];d=action.decisions[j];v=e.player_view;row=None
                if j in position:
                    k=position[j];entity=torch.zeros(model.config.embedding_dim);cards=torch.zeros_like(entity)
                    if d.entity_target is not None:entity=features.rows(states[i].actions.entity_area(d.action_type),k)[d.entity_target]
                    if d.card_target:cards=features.rows('hand',k)[list(d.card_target)].mean(0)
                    typ=torch.nn.functional.one_hot(torch.tensor(int(d.action_type)),NUM_TYPES).float()
                    flags=torch.tensor([float(d.entity_target is not None),float(d.card_target is not None),len(d.card_target or ())/5.])
                    row=dict(game=start+i,ante=v['game']['ante'],blinds=blinds[i],bosses=bosses[i],action=int(d.action_type),
                        simple=simple_rows[k],critic=[float(action.values[j])],context=features.context[k].tolist(),
                        action_features=torch.cat((typ,entity,cards,flags)).tolist(),before_resources=resources(v),
                        full_slots=int(len(v['jokers'])>=v['game']['joker_slots']),
                        legal_sale=int(states[i].actions.type_mask[A.SellJoker]),step=len(tapes[i]))
                    if probabilities is not None:
                        row["probabilities"] = {name: values[k].tolist() for name, values in probabilities.items()}
                tapes[i].append([int(d.action_type),d.entity_target,d.card_target])
                result=e.step(d)
                if result.error:raise RuntimeError(result.error)
                if row is not None:
                    row['resource_delta']=(np.array(resources(e.player_view))-row.pop('before_resources')).tolist();pending[i].append(row)
                states[i]=result.state;blinds[i]=result.blinds_beaten;bosses[i]=result.bosses_beaten
                if result.terminated or result.truncated:
                    for r in pending[i]:
                        r['future_blinds']=result.blinds_beaten-r['blinds'];r['won']=int(result.won);rows.append(r)
                    episodes.append(dict(index=start+i,seed=seeds[i],steps=len(tapes[i]),blinds=result.blinds_beaten,
                        bosses=result.bosses_beaten,ante=result.ante,won=result.won,truncated=result.truncated,
                        money=e.player_view['game']['dollars'],terminal_observation_sha256=observation_digest(result.state.observation),
                        actions=tapes[i],shop_rows=len(pending[i])))
                else:remaining.append(i)
            active=remaining
        if len(episodes) % 32 == 0:
            print(f'{seed_prefix} {first_game}: {len(episodes)}/{count} games, {len(rows)} shop rows', flush=True)
    return rows, sorted(episodes, key=lambda episode: episode['index'])


def collect(shard):
    if not 0<=shard<4:raise ValueError('shard must be 0..3')
    OUT.mkdir(parents=True,exist_ok=True);dest=OUT/f'shard_{shard}.npz';meta=OUT/f'shard_{shard}.json'
    if dest.exists() or meta.exists():raise FileExistsError(dest)
    model,cp=load_policy(CHECKPOINT);source_sha=sha(CHECKPOINT);c=cp['config']
    assert cp['global_step']==2000000 and cp['information_contract']=='public-derived-v2' and c['counterfactual_coef']==0
    rows, episodes = collect_games(model, c, seed_prefix="HORIZON43", first_game=128*shard, count=128, policy_seed=43010+shard)
    assert len(episodes)==128 and source_sha==sha(CHECKPOINT)
    np.savez_compressed(dest,**{k:np.asarray([r[k] for r in rows],dtype=np.float32 if isinstance(rows[0][k],list) else np.int64)
                               for k in rows[0]})
    meta.write_text(json.dumps(dict(source_sha256=source_sha,policy_rng=43010+shard,episodes=episodes,rows=len(rows)),indent=2),encoding='utf-8')
    print(f'shard {shard} completed; {len(rows)} rows',flush=True)


def weights(games):
    _,inv,cnt=np.unique(games,return_inverse=True,return_counts=True)
    return (1/cnt[inv]).astype(np.float32)


def game_means(values,ids):
    return np.stack([values[ids==g].mean(0) for g in np.unique(ids)])


def weighted_ap(y,p,w):
    # Group tied probability thresholds, not arbitrary within-tie order.
    idx=np.argsort(-p,kind='stable');y,p,w=y[idx],p[idx],w[idx]
    tp=np.cumsum(y*w);mass=np.cumsum(w);ends=np.r_[np.flatnonzero(p[:-1]!=p[1:]),len(p)-1]
    if tp[-1]==0:return None
    return float(np.sum(np.diff(np.r_[0,tp[ends]])/tp[-1]*tp[ends]/mass[ends]))


def new_head(width):
    return nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 3))


def normalize(x, mean, std):
    return torch.tensor(np.clip((x-mean)/std, -10, 10), dtype=torch.float32)


def fit_ensemble(x,y,ids,train,val):
    w=weights(ids[train]);mean=np.average(x[train],axis=0,weights=w)
    std=np.maximum(np.sqrt(np.average((x[train]-mean)**2,axis=0,weights=w)),1e-3)
    x=normalize(x,mean,std);yt=torch.tensor(y,dtype=torch.float32)
    train_indices=np.flatnonzero(train);tw=torch.tensor(w/w.mean());models=[];epochs=[]
    for seed in (43021,43022,43023):
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        model=new_head(x.shape[1])
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01);best=float('inf');best_state=None;best_epoch=None
        for ep in range(1,41):
            model.train()
            for i in np.array_split(rng.permutation(len(train_indices)),math.ceil(len(train_indices)/256)):
                logits=model(x[train_indices[i]]);loss=(nn.functional.binary_cross_entropy_with_logits(logits,yt[train_indices[i]],reduction='none').mean(1)*tw[i]).mean()
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                p=model(x[val]).sigmoid().numpy();loss=float(game_means((p-y[val])**2,ids[val])[:,1:].mean())
            if loss<best:
                best=loss;best_epoch=ep;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(best_state);model.eval()
        models.append(model)
        epochs.append(best_epoch)
    return mean, std, models, epochs


@torch.no_grad()
def predict_ensemble(x, mean, std, models):
    x = normalize(x, mean, std)
    return np.mean([model(x).sigmoid().numpy() for model in models], axis=0)


def fit_predict(x,y,ids,train,val,test):
    mean, std, models, epochs = fit_ensemble(x, y, ids, train, val)
    return predict_ensemble(x[test], mean, std, models), epochs


def fit():
    dest=OUT/'probe_results.json'
    if dest.exists():raise FileExistsError(dest)
    shards=[dict(np.load(OUT/f'shard_{i}.npz',allow_pickle=False)) for i in range(4)]
    metas=[json.loads((OUT/f'shard_{i}.json').read_text()) for i in range(4)]
    assert {m['source_sha256'] for m in metas}=={sha(CHECKPOINT)}
    d={k:np.concatenate([s[k] for s in shards]) for k in shards[0]};ids=d['game'];y=(d['future_blinds'][:,None]>=HORIZONS).astype(np.float32)
    train=ids<320;val=(ids>=320)&(ids<384);test=ids>=384
    state=np.concatenate([d['context'],d['critic']],axis=1)
    models={'simple':d['simple'],'critic':d['critic'],'state':state,'action':np.concatenate([state,d['action_features']],axis=1)}
    report={'source_sha256':sha(CHECKPOINT),'splits':{},'models':{},'comparisons':{},'action_coverage':{},'shop_ante_coverage':{}}
    all_episodes=[e for m in metas for e in m['episodes']]
    for split,mask,lo,hi in [('fit',train,0,320),('development',val,320,384),('holdout',test,384,512)]:
        es=[e for e in all_episodes if lo<=e['index']<hi];acts=d['action'][mask];g=ids[mask]
        report['splits'][split]=dict(episodes=len(es),rows=int(mask.sum()),shop_games=len(np.unique(g)),wins=sum(e['won'] for e in es),
            total_steps=sum(e['steps'] for e in es),mean_blinds=float(np.mean([e['blinds'] for e in es])),
            ante_counts=dict(Counter(e['ante'] for e in es)),truncated=sum(e['truncated'] for e in es),
            positive_games=[len(np.unique(g[y[mask,j]>0])) for j in range(3)],
            prevalence=np.average(y[mask],axis=0,weights=weights(g)).tolist(),
            full_slot_sale_games=len(np.unique(g[(acts==int(A.SellJoker))&(d['full_slots'][mask]>0)])),
            sale_opportunities=int(d['legal_sale'][mask].sum()))
        report['action_coverage'][split]={a.name:dict(rows=int((acts==int(a)).sum()),games=len(np.unique(g[acts==int(a)])),
            resource_delta_mean=d['resource_delta'][mask][acts==int(a)].mean(0).tolist()) for a in A if (acts==int(a)).any()}
        antes=d['ante'][mask];report['shop_ante_coverage'][split]={str(a):dict(rows=int((antes==a).sum()),
            games=len(np.unique(g[antes==a])),positive_games=[len(np.unique(g[(antes==a)&(y[mask,j]>0)])) for j in range(3)])
            for a in np.unique(antes)}
    per={};w=weights(ids[test]);testy=y[test]
    for a,x in models.items():
        p,epochs=fit_predict(x,y,ids,train,val,test);p=np.clip(p,1e-7,1-1e-7)
        b=(p-testy)**2;bgame=game_means(b,ids[test]);per[a]=bgame
        ll=-(testy*np.log(p)+(1-testy)*np.log1p(-p))
        antes=d['ante'][test];acts=d['action'][test];g=ids[test]
        report['models'][a]=dict(epochs=epochs,brier=bgame.mean(0).tolist(),log_loss=game_means(ll,g).mean(0).tolist(),
            average_precision=[weighted_ap(testy[:,j],p[:,j],w) for j in range(3)],late_brier=float(bgame[:,1:].mean()),
            ante_brier={str(k):game_means(b[antes==k],g[antes==k]).mean(0).tolist() for k in np.unique(antes)},
            action_brier={k.name:game_means(b[acts==int(k)],g[acts==int(k)]).mean(0).tolist() for k in A if (acts==int(k)).any()})
        print(a,json.dumps({k:v for k,v in report['models'][a].items() if k not in ('ante_brier','action_brier')}),flush=True)
    needed=[]
    for other in ('critic','state'):
        delta=(per[other][:,1:]-per['action'][:,1:]).mean(1);n=len(delta)
        boot=delta[np.random.default_rng(2026).integers(n,size=(10000,n))].mean(1)
        reduction=float(delta.mean()/per[other][:,1:].mean());interval=np.quantile(boot,[.025,.975]).tolist()
        passed=reduction>=.02 and interval[0]>0
        report['comparisons'][f'action_vs_{other}']=dict(brier_improvement=float(delta.mean()),relative_reduction=reduction,interval95=interval,passed=passed);needed.append(passed)
    positives=all(n>=20 for n in report['splits']['holdout']['positive_games'])
    sale_fit=report['action_coverage']['fit'].get('SellJoker',{}).get('games',0);sale_test=report['action_coverage']['holdout'].get('SellJoker',{}).get('games',0)
    report['gate']=dict(passed=all(needed) and positives,sufficient_horizon_positives=positives,sale_specific_coverage=sale_fit>=50 and sale_test>=15)
    dest.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps({'splits':report['splits'],'comparisons':report['comparisons'],'gate':report['gate']}),flush=True)


def audit():
    """Replay only recorded actual actions, never an alternative or private state."""
    _,cp=load_policy(CHECKPOINT);c=cp['config'];checked=[]
    for shard in range(4):
        m=json.loads((OUT/f'shard_{shard}.json').read_text());data=dict(np.load(OUT/f'shard_{shard}.npz',allow_pickle=False))
        for episode in (m['episodes'][0],m['episodes'][-1]):
            e=FactoredEnvironment(back_keys=[c['deck']],stakes=[c['stake']],max_steps=c['max_steps'],information_mode='public-v2',
                reward_fn=make_reward(c['reward_profile'],RewardConfig(**c['reward_config'])))
            s=e.reset(seed=episode['seed']);b=0;rows={int(data['step'][i]):i for i in np.flatnonzero(data['game']==episode['index'])}
            assert len(rows)==episode['shop_rows']
            for j,(t,i,cards) in enumerate(episode['actions']):
                d=s.actions.make_decision(A(t),entity_target=i,card_target=cards);v=e.player_view
                eligible=v['phase']=='shop' and d.action_type not in FREE_ACTION_TYPES
                assert eligible==(j in rows)
                if eligible:
                    at=rows[j];before=resources(v)
                    assert int(data['blinds'][at])==b and int(data['action'][at])==t
                    assert int(data['future_blinds'][at])==episode['blinds']-b
                r=e.step(d);assert not r.error;s=r.state;b=r.blinds_beaten
                if eligible:np.testing.assert_allclose(data['resource_delta'][at],np.array(resources(e.player_view))-before,atol=1e-6)
            assert (r.terminated or r.truncated) and (r.blinds_beaten,r.bosses_beaten,r.ante,r.won,r.truncated)==tuple(episode[k] for k in ('blinds','bosses','ante','won','truncated'))
            assert observation_digest(s.observation)==episode['terminal_observation_sha256']
            checked.append(dict(seed=episode['seed'],steps=episode['steps'],rows=episode['shop_rows']))
    p=OUT/'audit.json'
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(checked,indent=2),encoding='utf-8');print(json.dumps(checked),flush=True)


def secondary():
    """Explicitly post-hoc paired state-only vs critic/simple diagnostics."""
    dest=OUT/'secondary_state_comparison.json'
    if dest.exists():raise FileExistsError(dest)
    original=json.loads((OUT/'probe_results.json').read_text())
    shards=[dict(np.load(OUT/f'shard_{i}.npz',allow_pickle=False)) for i in range(4)]
    d={k:np.concatenate([s[k] for s in shards]) for k in shards[0]};ids=d['game'];y=(d['future_blinds'][:,None]>=HORIZONS).astype(np.float32)
    train=ids<320;val=(ids>=320)&(ids<384);test=ids>=384
    per={};predictions={}
    for a,x in {'simple':d['simple'],'critic':d['critic'],'state':np.concatenate([d['context'],d['critic']],axis=1)}.items():
        p,_=fit_predict(x,y,ids,train,val,test);p=np.clip(p,1e-7,1-1e-7);predictions[a]=p
        per[a]=game_means((p-y[test])**2,ids[test]);assert abs(float(per[a][:,1:].mean())-original['models'][a]['late_brier'])<1e-6
    comparisons={}
    for other in ('simple','critic'):
        delta=(per[other][:,1:]-per['state'][:,1:]).mean(1);n=len(delta)
        boot=delta[np.random.default_rng(2026).integers(n,size=(10000,n))].mean(1)
        comparisons[f'state_vs_{other}']=dict(brier_improvement=float(delta.mean()),relative_reduction=float(delta.mean()/per[other][:,1:].mean()),
            interval95=np.quantile(boot,[.025,.975]).tolist())
    result=dict(note='Post-hoc secondary analysis, not a pass of the fixed action-conditional gate.',comparisons=comparisons)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['inventory','collect','fit','audit','secondary']);p.add_argument('--shard',type=int,default=0)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.mode=='inventory':inventory()
    elif a.mode=='collect':collect(a.shard)
    elif a.mode=='fit':fit()
    elif a.mode=='audit':audit()
    else:secondary()


if __name__=='__main__':main()
