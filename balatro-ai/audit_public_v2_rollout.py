"""Offline legality regression on naturally visited states, not training data."""
from collections import Counter
import json
from pathlib import Path

import torch
from jackdaw.env import get_action_mask
from action_interface import build_action_context
from public_action_mask import build_public_action_context
from audit_public_information import mask_signature
from evaluate_ppo import load_policy
from factored_environment import FactoredEnvironment


def main():
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parent
    model,_=load_policy(root/'runs/consolidated_b37_500k/step_001534240.pt')
    phases=Counter(); actions=Counter(); episodes=[]
    with torch.no_grad():
        for begin in (0,8):
            envs=[FactoredEnvironment(information_mode='public-v2') for _ in range(8)]
            states=[e.reset(seed=f'AUDIT42_{begin+i:08d}') for i,e in enumerate(envs)]
            lengths=[0]*8
            active=list(range(8))
            while active:
                for i in active:
                    e=envs[i]; view=e.player_view
                    phases[view['phase']]+=1
                    # The oracle is never supplied to the policy or runtime mask.
                    public=build_public_action_context(view)
                    oracle=build_action_context(e._game,view,get_action_mask(e._game),information_mode='public-v1')
                    if mask_signature(public)!=mask_signature(oracle):
                        raise AssertionError((f'AUDIT42_{begin+i:08d}',lengths[i],view['phase'],mask_signature(public),mask_signature(oracle)))
                out=model.act([states[i] for i in active],deterministic=True)
                remaining=[]
                for i,d in zip(active,out.decisions,strict=True):
                    actions[d.action_type.name]+=1
                    result=envs[i].step(d); lengths[i]+=1
                    if result.error: raise RuntimeError(result.error)
                    states[i]=result.state
                    if result.terminated or result.truncated:
                        episodes.append(dict(seed=f'AUDIT42_{begin+i:08d}',steps=lengths[i],ante=result.ante,
                                             won=result.won,blinds=result.blinds_beaten,truncated=result.truncated))
                    else: remaining.append(i)
                active=remaining
            print(f'{begin+8} games; {sum(phases.values())} mask comparisons',flush=True)
    out=root/'runs/public_v2_natural_audit.json'
    if out.exists(): raise FileExistsError(out)
    data=dict(episodes=episodes,phase_counts=dict(phases),action_counts=dict(actions),comparisons=sum(phases.values()))
    out.write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(json.dumps(dict(comparisons=data['comparisons'],phases=dict(phases),episodes=len(episodes))),flush=True)


if __name__=='__main__': main()
