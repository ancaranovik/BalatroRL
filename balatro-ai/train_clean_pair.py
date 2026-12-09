"""Launch two fresh matched CPU PPO arms, or resume this exact pair.

Each arm has an independent process, optimizer, checkpoint and metrics log.
The sole architecture difference is the public Joker identity residual.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


VARIANT = 'score-jokers-attention-reorder-memory-investment'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=2_000_000,help='absolute target per arm')
    p.add_argument('--seed',type=int,default=42001)
    p.add_argument('--threads',type=int,default=1,help='torch threads per arm')
    p.add_argument('--run-dir',type=Path,default=Path(__file__).resolve().parent/'runs/clean_pair_2m')
    p.add_argument('--resume',action='store_true',help='resume only a matching previously created pair')
    p.add_argument('--replay-every',type=int,default=100)
    p.add_argument('--top-replays',type=int,default=10)
    args=p.parse_args()
    if args.steps<=0 or args.steps%8 or args.threads<1 or min(args.replay_every,args.top_replays)<0:
        p.error('Positive target divisible by eight; threads >=1; nonnegative replay counts')
    root=args.run_dir.resolve()
    milestones=sorted(set(range(100_000,args.steps+1,100_000)) | {s for s in (250_000,args.steps) if s<=args.steps})
    common=['--information-mode','public-v2','--num-envs','8','--rollout-steps','256',
            '--minibatch-size','64','--epochs','2','--learning-rate','0.0001','--gamma','1','--gae-lambda','0.995',
            '--type-exploration','0.05','--outside-shop-exploration','0.01','--shop-type-temperature','1.5',
            '--reward','progress-ante-weighted','--deck','b_red','--stake','1','--counterfactual-coef','0',
            '--seed',str(args.seed)]
    manifest=dict(protocol='clean-pair-v1',target_per_arm=args.steps,seed=args.seed,variant=VARIANT,
                  information_contract='public-derived-v2',common=common,milestones=milestones,
                  threads=args.threads,replay_every=args.replay_every,top_replays=args.top_replays,
                  arms=['baseline','identity'])
    manifest_path=root/'pair.json'
    source_path=root/'source_hashes.json'
    source_root=Path(__file__).resolve().parent
    names=('train_clean_pair.py','train_ppo.py','ppo_trainer.py','actor_critic.py','action_interface.py',
           'public_action_mask.py','factored_environment.py','observation_encoder.py','reward_function.py',
           'score_features.py','visible_score.py','joker_rules.py','joker_rules_v2.py','investment_relations.py',
           'policy_decoding.py','replay_recording.py','counterfactual_learning.py')
    source_hashes={name:hashlib.sha256((source_root/name).read_bytes()).hexdigest() for name in names}
    if args.resume:
        if not manifest_path.is_file() or json.loads(manifest_path.read_text(encoding='utf-8'))!=manifest:
            p.error('Resume requires the exact original pair configuration')
        if source_path.exists() and json.loads(source_path.read_text(encoding='utf-8'))!=source_hashes:
            p.error('Training source changed since the pair started; preserve the original experiment')
        if args.steps>=100_000 and not source_path.is_file():
            p.error('Missing original source fingerprint; cannot certify clean-pair resume')
    else:
        if root.exists(): p.error('Pair directory already exists; use --resume or choose a new directory')
        root.mkdir(parents=True,exist_ok=False)
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        source_path.write_text(json.dumps(source_hashes,indent=2)+'\n',encoding='utf-8')
    plans=[]
    for arm in ('baseline','identity'):
        run=root/arm
        latest=run/'latest.pt'
        if (run/'STOP').exists():
            p.error(f'{run / "STOP"} exists; inspect logs and remove marker before resuming')
        done=0
        if latest.is_file():
            if not args.resume: p.error('Unexpected existing checkpoint')
            import torch
            cp=torch.load(latest,map_location='cpu',weights_only=True)
            cfg=cp['config']; mc=cp['model_config']
            if (cp.get('information_contract')!='public-derived-v2' or cfg.get('information_mode')!='public-v2'
                or cfg['seed']!=args.seed or cfg['counterfactual_coef']!=0 or mc.get('joker_rules',False)!=(arm=='identity')
                or (arm=='identity' and mc.get('joker_rule_mode')!='v2-identity')):
                p.error(f'Mismatched checkpoint ancestry/config: {latest}')
            done=int(cp['global_step'])
        elif run.exists() and any(run.iterdir()):
            p.error(f'Incomplete run without a saved update: {run}; preserve it and choose a new pair directory')
        if not 0<=done<=args.steps: p.error(f'Invalid step counter in {run}')
        if done==args.steps:
            print(f'{arm}: already completed {done:,}',flush=True)
            continue
        cmd=[sys.executable,str(Path(__file__).with_name('train_ppo.py')),'--steps',str(args.steps-done),
             '--run-dir',str(run),'--threads',str(args.threads),'--checkpoint-every','1000000',
             '--checkpoint-at',*map(str,milestones),'--replay-every',str(args.replay_every),
             '--top-replays',str(args.top_replays),*common]
        if latest.is_file(): cmd+=['--resume',str(latest)]
        else: cmd+=['--variant',VARIANT,'--separate-grad-clip']+(['--identity'] if arm=='identity' else [])
        plans.append((arm,run,cmd))
    children={}
    def last_metric(run):
        path=run/'metrics.jsonl'
        if not path.exists(): return None
        # Read completed lines only; child may be appending a new update.
        with path.open('rb') as f:
            f.seek(0,2); f.seek(max(0,f.tell()-16384)); raw=f.read()
        for line in reversed(raw.splitlines()):
            try: return json.loads(line)
            except (ValueError,UnicodeDecodeError): pass
        return None
    def stop_running():
        for arm,(proc,run) in children.items():
            if proc.poll() is None:
                run.mkdir(parents=True,exist_ok=True)
                (run/'STOP').touch(exist_ok=True)
                print(f'{arm}: requested stop after completed PPO update',flush=True)
    failed=False
    try:
        for arm,run,cmd in plans:
            log=root/f'{arm}_console.log'
            with log.open('ab') as output:
                proc=subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT,
                                      creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform=='win32' else 0)
            children[arm]=(proc,run)
            print(f'Started {arm}, PID {proc.pid}, log {log}',flush=True)
        while children:
            active=False
            for arm,(proc,run) in children.items():
                code=proc.poll(); metric=last_metric(run)
                done=metric.get('global_step',0) if metric else 0
                text=f'{arm}: {done:,}/{args.steps:,}'
                if metric: text+=f" | {metric.get('steps_per_sec',0):.1f} steps/s | blind TB {metric.get('mean_blinds') or 0:.2f}"
                print(text+(f' | exit={code}' if code is not None else ''),flush=True)
                if code is None: active=True
                elif code!=0 or done!=args.steps: failed=True
            if failed:
                stop_running()
            if not active: break
            time.sleep(30)
    except KeyboardInterrupt:
        print('Interrupted; preserving completed updates of both arms.',flush=True)
        stop_running()
        failed=True
    except BaseException:
        stop_running()
        raise
    finally:
        for proc,_ in children.values(): proc.wait()
    if failed:
        print('Pair incomplete. Inspect console logs and STOP markers; resume with --resume.',flush=True)
        return 1
    print(f'Both arms completed {args.steps:,} steps. No test seeds consumed.',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
