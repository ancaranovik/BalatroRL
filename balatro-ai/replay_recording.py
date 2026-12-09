"""Analysis-only replay format: visible states, decisions, outcomes and policy stats."""
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from jackdaw.env import ActionType

REPLAY_FORMAT = "balatro-visible-replay-v1"


def observation_digest(observation):
    """Stable across view keys: compare the exact encoded policy input."""
    h = hashlib.sha256()
    for name, a in sorted(observation.arrays.items()):
        h.update(name.encode())
        h.update(str(a.shape).encode())
        h.update(a.dtype.str.encode())
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def safe_json(x):
    """Preserve normal numbers; represent rare non-finite game scores as strings."""
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k:safe_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [safe_json(v) for v in x]
    return x


def snapshot(env, state):
    return {"view":env.player_view, "observation_sha256":observation_digest(state.observation),
            "reorder_context":state.observation.reorder_context}


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(s)).strip(".") or "episode"


def scored_points(action_type, view):
    """Actual points on this play only; never count stale scores on other actions."""
    if action_type != ActionType.PlayHand:
        return 0.0
    score = (view.get("last_score") or {}).get("total", 0)
    if not isinstance(score,(int,float)) or math.isnan(score):
        return 0.0
    return max(0.,min(float(score),1e300))


def add_score(total, points):
    return min(1e300,total+points)


class EpisodeReplay:
    def __init__(self, directory, *, seed, agent, env, state, metadata):
        self.directory = Path(directory)
        self.seed = seed
        self.agent = agent
        self.env = env
        self.initial = snapshot(env,state)
        self.metadata = metadata
        self.steps = []
        self.total_score = self.peak_score = 0.
        env.enable_scoring_trace()

    def record(self, before, decision, result, *, log_probability=None, value=None,
               path_entropy=None, policy_step=None):
        if result.error:
            raise ValueError("Engine-failure transitions are not valid replays")
        view = self.initial["view"] if not self.steps else self.steps[-1]["after"]["view"]
        # Record display identities as well as the exact numeric positions.
        selected = [] if decision.card_target is None else [view["hand"][i] for i in decision.card_target]
        area = before.actions.entity_area(decision.action_type)
        target = None
        if area is not None and decision.entity_target is not None:
            if area.startswith("shop_"):
                rows = (view.get("shop") or {}).get(area.removeprefix("shop_"), [])
            elif area == "pack":
                rows = (view.get("pack") or {}).get("cards", [])
            else:
                rows = view[area]
            target = rows[decision.entity_target]
        self.steps.append({
            "step":len(self.steps)+1,
            "action":{"type":decision.action_type.name, "entity_target":decision.entity_target,
                      "card_target":decision.card_target, "entity_area":area,
                      "selected_cards":selected, "selected_entity":target},
            "legal_action_types":[ActionType(i).name for i,valid in enumerate(before.actions.type_mask) if valid],
            "policy":{"joint_log_probability":log_probability,
                      "joint_probability":math.exp(log_probability) if log_probability is not None else None,
                      "critic_value":value, "path_entropy":path_entropy, "policy_step":policy_step},
            "reward":result.reward, "reward_breakdown":asdict(result.reward_breakdown),
            "result":{"episode_return":result.episode_return, "ante":result.ante,
                      "blinds":result.blinds_beaten,"bosses":result.bosses_beaten,
                      "won":result.won,"terminated":result.terminated,"truncated":result.truncated,
                      "repeated_reorder":result.repeated_reorder,
                      "hands_used_on_clear":result.hands_used_on_clear,
                      "hands_left_on_clear":result.hands_left_on_clear},
            "after":snapshot(self.env,result.state)})
        points = scored_points(decision.action_type,self.env.player_view)
        self.total_score = add_score(self.total_score,points)
        self.peak_score = max(self.peak_score,points)

    def finish(self):
        if not self.steps or not (self.steps[-1]["result"]["terminated"] or self.steps[-1]["result"]["truncated"]):
            raise ValueError("Only completed episodes are saved")
        directory = self.directory / safe_name(self.agent)
        directory.mkdir(parents=True,exist_ok=True)
        path = directory / (safe_name(self.seed)+".json.gz")
        # A crash may leave a completed trace ahead of the last checkpoint.
        # Preserve it if those seeds are encountered again on resume.
        attempt = 1
        while path.exists():
            path = directory / (safe_name(self.seed)+f"_retry{attempt}.json.gz")
            attempt += 1
        summary={**self.steps[-1]["result"],"total_score":self.total_score,"peak_hand_score":self.peak_score}
        data={"format":REPLAY_FORMAT,"agent":self.agent,"seed":self.seed,"metadata":self.metadata,
              "initial":self.initial,"steps":self.steps,"summary":summary}
        temporary=path.with_suffix(".gz.tmp")
        with gzip.open(temporary,"wt",encoding="utf-8",compresslevel=3) as f:
            json.dump(safe_json(data),f,ensure_ascii=False,allow_nan=False,separators=(",",":"))
        temporary.replace(path)
        return path


def read_replay(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        data=json.load(f)
    if data.get("format")!=REPLAY_FORMAT:
        raise ValueError("Unknown replay format")
    return data


class CompactEpisode:
    """Cheap action-only trace for every candidate; expand only leaderboard entrants."""
    def __init__(self, *, seed, state, metadata):
        self.seed=seed
        self.metadata=metadata
        self.initial_digest=observation_digest(state.observation)
        self.initial_reorder_context=state.observation.reorder_context
        self.steps=[]
        self.total_score=self.peak_score=0.

    def record(self, env, decision, result, *, log_probability, value, path_entropy, policy_step):
        points=scored_points(decision.action_type,env.player_view)
        self.total_score=add_score(self.total_score,points)
        self.peak_score=max(self.peak_score,points)
        self.steps.append((decision.action_type,decision.entity_target,decision.card_target,
                           result.reward,points,log_probability,value,path_entropy,policy_step))

    def summary(self, result):
        return {"seed":self.seed,"won":result.won,"ante":result.ante,
                "blinds":result.blinds_beaten,"bosses":result.bosses_beaten,
                "steps":len(self.steps),"total_score":self.total_score,
                "peak_hand_score":self.peak_score,
                "first_policy_step":self.steps[0][-1],"last_policy_step":self.steps[-1][-1]}

    def expand(self, directory, agent, result):
        # Local imports avoid coupling the policy or environment to replay code.
        from factored_environment import FactoredEnvironment
        from reward_function import RewardConfig, make_reward
        m=self.metadata
        env=FactoredEnvironment(back_keys=[m["deck"]],stakes=[m["stake"]],max_steps=m["max_steps"],information_mode=m.get("information_mode", "legacy"),
                                reward_fn=make_reward(m["reward_profile"],RewardConfig(**m["reward_config"])))
        state=env.reset(seed=self.seed)
        if (observation_digest(state.observation)!=self.initial_digest
                or state.observation.reorder_context!=self.initial_reorder_context):
            raise ValueError("Leaderboard replay initial state mismatch")
        recorder=EpisodeReplay(directory,seed=self.seed,agent=agent,env=env,state=state,metadata=m)
        for index,(kind,entity,cards,reward,score,logp,value,entropy,policy_step) in enumerate(self.steps):
            decision=state.actions.make_decision(kind,entity_target=entity,card_target=cards)
            outcome=env.step(decision)
            if (outcome.error or not math.isclose(outcome.reward,reward,abs_tol=1e-9)
                    or scored_points(kind,env.player_view)!=score):
                raise ValueError(f"Leaderboard replay mismatch at step {index+1}")
            recorder.record(state,decision,outcome,log_probability=logp,value=value,
                            path_entropy=entropy,policy_step=policy_step)
            state=outcome.state
        if (observation_digest(state.observation)!=observation_digest(result.state.observation)
                or state.observation.reorder_context!=result.state.observation.reorder_context
                or (outcome.terminated,outcome.truncated,outcome.ante,outcome.blinds_beaten,outcome.won)
                != (result.terminated,result.truncated,result.ante,result.blinds_beaten,result.won)):
            raise ValueError("Leaderboard replay final state mismatch")
        return recorder.finish()


class TopReplayArchive:
    """Persistent two-board ranking. Historical entrants are retained, never overwritten."""
    FORMAT="balatro-replay-leaderboard-v1"

    def __init__(self, directory, k=10):
        if k<1:
            raise ValueError("Top replay count must be positive")
        self.directory=Path(directory)
        self.k=k
        self.path=self.directory/"top_replays.json"
        self.boards={"top_progress":[],"top_score":[]}
        if self.path.exists():
            data=json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("format")!=self.FORMAT:
                raise ValueError("Unknown replay leaderboard format")
            # Retain size changes and rank by the same criteria across resumes.
            self.boards={name: data["boards"][name][:k] for name in self.boards}

    @staticmethod
    def rank(board, entry):
        progress=(int(entry["won"]),entry["blinds"],entry["ante"],entry["bosses"])
        score=(entry["total_score"],entry["peak_hand_score"])
        return (*progress,*score,-entry["steps"]) if board=="top_progress" else (*score,*progress,-entry["steps"])

    def consider(self, entry, save):
        """Save lazily only if candidate enters either board."""
        admitted=[name for name,rows in self.boards.items()
                  if len(rows)<self.k or self.rank(name,entry)>self.rank(name,rows[-1])]
        if not admitted:
            return False
        path=save()
        row={**entry,"replay":Path(path).relative_to(self.directory).as_posix()}
        # One replay can belong to both boards; do not duplicate files.
        for name in admitted:
            rows=self.boards[name]
            rows.append(row)
            rows.sort(key=lambda e:self.rank(name,e),reverse=True)
            self.boards[name]=rows[:self.k]
        self.directory.mkdir(parents=True,exist_ok=True)
        temporary=self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"format":self.FORMAT,"top_k":self.k,"boards":self.boards},
                                        indent=2,allow_nan=False),encoding="utf-8")
        temporary.replace(self.path)
        with (self.directory/"top_replay_history.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps({"entered":admitted,**row},allow_nan=False)+"\n")
        return True
