"""Replay recording must not alter policy behavior; verify exact re-execution."""
import tempfile
from pathlib import Path
import unittest
import torch

from actor_critic import FactoredActorCritic, ModelConfig
from evaluate_ppo import evaluate, evaluation_seeds
from inspect_replay import verify_replay
from ppo_trainer import PPOConfig, PPOTrainer
from replay_recording import TopReplayArchive, read_replay


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_eval_recording_and_verify(self):
        with tempfile.TemporaryDirectory() as d:
            model=FactoredActorCritic().eval()
            seeds=evaluation_seeds("validation",3)
            a=evaluate("same",seeds,model=model,batch_size=2,max_steps=12)
            b=evaluate("same",seeds,model=model,batch_size=2,max_steps=12,replay_dir=Path(d),checkpoint_step=0)
            self.assertEqual(a.episodes,b.episodes)
            self.assertEqual(a.actions,b.actions)
            files=list(Path(d).rglob("*.json.gz"))
            self.assertEqual(len(files),3)
            for file in files:
                data=read_replay(file)
                self.assertEqual(verify_replay(data),len(data["steps"]))
                self.assertEqual(data["steps"][0]["policy"]["policy_step"],0)
                self.assertIsNotNone(data["steps"][0]["policy"]["joint_log_probability"])

    def test_scoring_trace_and_heuristic(self):
        with tempfile.TemporaryDirectory() as d:
            evaluate("heuristic",evaluation_seeds("validation",1),heuristic=True,
                     max_steps=30,replay_dir=Path(d))
            data=read_replay(next(Path(d).rglob("*.json.gz")))
            self.assertEqual(verify_replay(data),len(data["steps"]))
            play=next(s for s in data["steps"] if s["action"]["type"]=="PlayHand")
            self.assertTrue(play["action"]["selected_cards"])
            self.assertTrue(play["after"]["view"].get("last_play"))
            self.assertIsNone(play["policy"]["joint_probability"])

    def test_public_v2_identity_replay(self):
        with tempfile.TemporaryDirectory() as d:
            model=FactoredActorCritic(ModelConfig(score_features=True,score_jokers=True,
                relation_attention=True,reorder_memory=True,investment_relations=True,
                joker_rules=True,joker_rule_mode='v2-identity')).eval()
            evaluate('public-identity',['PUB2_REPLAY_TEST'],model=model,deterministic=True,
                     max_steps=8,information_mode='public-v2',replay_dir=Path(d))
            data=read_replay(next(Path(d).rglob('*.json.gz')))
            self.assertEqual(data['metadata']['information_mode'],'public-v2')
            self.assertEqual(verify_replay(data),len(data['steps']))

    def test_training_sampling_and_update_steps(self):
        with tempfile.TemporaryDirectory() as d:
            trainer=PPOTrainer(PPOConfig(num_envs=2,rollout_steps=2,minibatch_size=4,epochs=1,max_steps=3,
                                        reward_profile="progress-efficient"))
            trainer.collector.configure_replays(Path(d),1)
            trainer.train_update()
            stats=trainer.train_update()
            self.assertEqual(stats["replays_saved_this_session"],2)
            files=list(Path(d).rglob("*.json.gz"))
            self.assertEqual(len(files),2)
            for path in files:
                data=read_replay(path)
                self.assertEqual(verify_replay(data),3)
                self.assertEqual([step["policy"]["policy_step"] for step in data["steps"]],[0,0,4])
                self.assertEqual(data["metadata"]["reward_profile"],"progress-efficient")

    def test_top_boards_rank_persist_and_save_only_entrants(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            archive=TopReplayArchive(root,2)
            saved=[]
            def add(seed,blinds,score,won=False):
                entry={"seed":seed,"won":won,"ante":1+blinds//3,"blinds":blinds,
                       "bosses":blinds//3,"steps":5,"total_score":score,"peak_hand_score":score}
                def save():
                    saved.append(seed)
                    p=root/(seed+".json.gz")
                    p.touch()
                    return p
                return archive.consider(entry,save)
            self.assertTrue(add("a",3,100))
            self.assertTrue(add("b",1,500))
            self.assertTrue(add("c",2,200))
            self.assertFalse(add("d",0,1))
            self.assertEqual(saved,["a","b","c"])
            resumed=TopReplayArchive(root,2)
            self.assertEqual([e["seed"] for e in resumed.boards["top_progress"]],["a","c"])
            self.assertEqual([e["seed"] for e in resumed.boards["top_score"]],["b","c"])
            self.assertTrue((root/"a.json.gz").exists())

    def test_top_training_reconstructs_unsampled_episodes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            trainer=PPOTrainer(PPOConfig(num_envs=2,rollout_steps=8,minibatch_size=8,
                                        epochs=1,max_steps=4,reward_profile="progress-efficient"))
            trainer.collector.configure_replays(root,0,top_k=2)
            stats=trainer.train_update()
            self.assertEqual(stats["replays_saved_this_session"],0)
            self.assertGreaterEqual(stats["top_replay_admissions_this_session"],2)
            archive=TopReplayArchive(root,2)
            for rows in archive.boards.values():
                self.assertEqual(len(rows),2)
                for row in rows:
                    data=read_replay(root/row["replay"])
                    self.assertEqual(verify_replay(data),4)
                    self.assertEqual(data["summary"]["total_score"],row["total_score"])
                    self.assertEqual(data["summary"]["peak_hand_score"],row["peak_hand_score"])
                    self.assertEqual(data["steps"][0]["policy"]["policy_step"],0)


if __name__=="__main__":
    unittest.main(verbosity=2)
