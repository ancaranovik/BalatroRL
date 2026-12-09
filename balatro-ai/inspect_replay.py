"""Read a recorded run or reproduce its actions in Jackdaw, without a model."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from jackdaw.env import ActionType

from factored_environment import FactoredEnvironment
from ppo_trainer import VERSIONS, model_versions
from actor_critic import MODEL_VERSION, ATTENTION_MODEL_VERSION, REORDER_MODEL_VERSION, INVESTMENT_MODEL_VERSION, ModelConfig
from replay_recording import read_replay, observation_digest
from reward_function import RewardConfig, make_reward


def verify_replay(data):
    meta=data["metadata"]
    versions = meta["versions"]
    regular = versions.get("model") in {MODEL_VERSION, ATTENTION_MODEL_VERSION, REORDER_MODEL_VERSION, INVESTMENT_MODEL_VERSION} and {**versions, "model": MODEL_VERSION} == VERSIONS
    rules = any(versions==model_versions(ModelConfig(score_features=True,score_jokers=True,relation_attention=True,reorder_memory=True,
                                                      investment_relations=True,joker_rules=True,joker_rule_mode=mode))
                for mode in ("v1","v2-facts","v2-identity")) if not regular else False
    if not (regular or rules):
        raise ValueError("Replay requires the matching engine, action and observation versions")
    env=FactoredEnvironment(back_keys=[meta["deck"]],stakes=[meta["stake"]],information_mode=meta.get("information_mode", "legacy"),
                            max_steps=meta["max_steps"],
                            reward_fn=make_reward(meta["reward_profile"],RewardConfig(**meta["reward_config"])))
    state=env.reset(seed=data["seed"])
    env.enable_scoring_trace()
    def matches(observation, recorded):
        history = recorded.get("reorder_context")
        return (observation_digest(observation)==recorded["observation_sha256"]
                and (tuple(history)==observation.reorder_context if history is not None
                     else versions["model"] not in {REORDER_MODEL_VERSION, INVESTMENT_MODEL_VERSION} and not rules))
    if not matches(state.observation, data["initial"]):
        raise ValueError("Initial observation differs")
    for step in data["steps"]:
        a=step["action"]
        d=state.actions.make_decision(ActionType[a["type"]],entity_target=a["entity_target"],card_target=a["card_target"])
        r=env.step(d)
        if r.error or not matches(r.state.observation, step["after"]):
            raise ValueError(f"Observation mismatch at step {step['step']}")
        if not math.isclose(r.reward,step["reward"],abs_tol=1e-9):
            raise ValueError(f"Reward mismatch at step {step['step']}")
        actual=(r.terminated,r.truncated,r.ante,r.blinds_beaten,r.bosses_beaten,r.won)
        expected=tuple(step["result"][k] for k in ("terminated","truncated","ante","blinds","bosses","won"))
        if actual!=expected:
            raise ValueError(f"Result mismatch at step {step['step']}")
        state=r.state
    if not data["steps"] or not (r.terminated or r.truncated):
        raise ValueError("Incomplete replay")
    return len(data["steps"])


def card_name(card):
    if card.get("face_down"):
        return "?"
    if card.get("rank"):
        symbol={"Spades":"S","Hearts":"H","Diamonds":"D","Clubs":"C"}.get(card.get("suit"),"?")
        rank={"Ace":"A","King":"K","Queen":"Q","Jack":"J"}.get(card["rank"],card["rank"])
        details=[card.get(k) for k in ("key","edition","seal") if card.get(k) not in (None,"c_base")]
        return f"{rank}{symbol}"+("["+",".join(details)+"]" if details else "")
    return card.get("key") or "?"


def print_timeline(data):
    s=data["summary"]
    print(f"{data['agent']} | {data['seed']} | Ante {s['ante']} | {s['blinds']} blinds | won={s['won']}")
    print(f"{len(data['steps'])} steps | return={s['episode_return']:.4f}")
    if "total_score" in s:
        print(f"Total score={s['total_score']:.0f} | peak hand={s['peak_hand_score']:.0f}")
    print("Actions:",dict(Counter(x["action"]["type"] for x in data["steps"])))
    before=data["initial"]["view"]
    for row in data["steps"]:
        a=row["action"]
        cards=" ".join(card_name(c) for c in a["selected_cards"])
        target=card_name(a["selected_entity"]) if a["selected_entity"] else ""
        after=row["after"]["view"]
        last=after.get("last_score") or {}
        score=f" | {last.get('hand_type')}: {last.get('total')}" if a["type"]=="PlayHand" and last else ""
        repeat=" | REPEAT" if row["result"]["repeated_reorder"] else ""
        clear=f" | CLEAR ({row['result']['hands_used_on_clear']} hands)" if row["result"]["hands_used_on_clear"] is not None else ""
        print(f"{row['step']:4} {before['phase']:15} {a['type']:18} {cards or target:24} "
              f"reward={row['reward']:+.4f}{score}{repeat}{clear}")
        before=after


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay",type=Path)
    p.add_argument("--verify",action="store_true",help="re-run every action and compare observations and rewards")
    p.add_argument("--step",type=int,help="show complete visible state before/after this 1-based step")
    args=p.parse_args()
    if args.replay.name=="top_replays.json":
        if args.verify or args.step is not None:
            p.error("Select an individual replay file to verify or inspect steps")
        board=json.loads(args.replay.read_text(encoding="utf-8"))
        for name,rows in board["boards"].items():
            print(f"\n{name.upper()} (top {board['top_k']})")
            for rank,row in enumerate(rows,1):
                print(f"{rank:2}. {row['seed']} | Ante {row['ante']} | {row['blinds']} blinds | "
                      f"total={row['total_score']:.0f} | peak={row['peak_hand_score']:.0f} | "
                      f"policy step={row.get('last_policy_step')} | {row['replay']}")
        return
    data=read_replay(args.replay)
    if args.verify:
        print(f"Verified {verify_replay(data)} steps against Jackdaw")
    if args.step is not None:
        if not 1<=args.step<=len(data["steps"]):
            p.error("Step out of range")
        row=data["steps"][args.step-1]
        before=data["initial"] if args.step==1 else data["steps"][args.step-2]["after"]
        print(json.dumps({"before":before,**row},indent=2,ensure_ascii=False))
    else:
        print_timeline(data)


if __name__=="__main__":
    main()
