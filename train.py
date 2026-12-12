import json, os, time
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import MaskablePPO
from tsp_env import TSPEnv, make_test_set, nearest_neighbor_length, random_length

# SB3 defaults, with gamma=1 (finite horizon, so the end-of-tour reward is not discounted)
DEFAULTS = dict(n_cities=10, reward_mode="final", timesteps=100_000, eval_freq=5_000,
                learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
                gamma=1.0, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                normalize=False, net_arch=[128, 128])


def evaluate(model, test_set):
    """Greedy (deterministic) tours on a fixed test set. Returns mean tour length."""
    env = TSPEnv(test_set.shape[1])
    lengths = []
    for coords in test_set:
        obs, _ = env.reset(options={"coords": coords})
        done = False
        while not done:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, done, _, info = env.step(a)
        lengths.append(info["tour_length"])
    return float(np.mean(lengths))


class EvalCallback(BaseCallback):
    def __init__(self, test_set, eval_freq):
        super().__init__()
        self.test_set, self.eval_freq, self.curve = test_set, eval_freq, []

    def _record(self):
        self.curve.append((self.num_timesteps, evaluate(self.model, self.test_set)))

    def _on_training_start(self):
        self._record()

    def _on_step(self):
        if self.num_timesteps % self.eval_freq == 0:
            self._record()
        return True


def run(cfg, seed, out_dir=None):
    c = {**DEFAULTS, **cfg}
    torch.set_num_threads(1)
    test_set = make_test_set(c["n_cities"])
    nn_mean = float(np.mean([nearest_neighbor_length(x) for x in test_set]))
    rnd_mean = float(np.mean([random_length(x, np.random.default_rng(i)) for i, x in enumerate(test_set)]))

    env = DummyVecEnv([lambda: Monitor(TSPEnv(c["n_cities"], c["reward_mode"]))])
    env.seed(seed)
    if c["normalize"]:
        env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=c["gamma"])
    model = MaskablePPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu",
                        learning_rate=c["learning_rate"], n_steps=c["n_steps"],
                        batch_size=c["batch_size"], n_epochs=c["n_epochs"], gamma=c["gamma"],
                        gae_lambda=c["gae_lambda"], clip_range=c["clip_range"], ent_coef=c["ent_coef"],
                        policy_kwargs=dict(net_arch=c["net_arch"]))
    cb = EvalCallback(test_set, c["eval_freq"])
    t0 = time.time()
    model.learn(c["timesteps"], callback=cb)
    train_time = time.time() - t0

    steps = [s for s, l in cb.curve]
    lens = [l for s, l in cb.curve]
    hit = next((s for s, l in cb.curve if l <= nn_mean), None)  # first eval below NN threshold
    res = dict(config=c, seed=seed, curve=cb.curve, final_length=lens[-1],
               nn_mean=nn_mean, random_mean=rnd_mean, steps_to_nn=hit, train_time=train_time)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"seed{seed}.json"), "w") as f:
            json.dump(res, f)
    return res


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-cities", type=int, default=10)
    p.add_argument("--reward-mode", default="final", choices=["final", "step"])
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    r = run(dict(n_cities=a.n_cities, reward_mode=a.reward_mode, timesteps=a.timesteps), a.seed)
    print(f"PPO final: {r['final_length']:.3f} | NN: {r['nn_mean']:.3f} | random: {r['random_mean']:.3f} "
          f"| steps to beat NN: {r['steps_to_nn']} | time: {r['train_time']:.0f}s")
