import numpy as np
import gymnasium as gym
from gymnasium import spaces


class TSPEnv(gym.Env):
    """TSP construction env. Start/end city = city 0. Actions: next city (visited ones are masked).

    reward_mode="final": reward 0 until the end, then -(total tour length incl. return to city 0).
    reward_mode="step" : -(distance of each move); the last step also pays the return leg.
    Both modes have the same total return; only the credit assignment differs.
    """

    def __init__(self, n_cities=10, reward_mode="final"):
        super().__init__()
        assert reward_mode in ("final", "step")
        self.n, self.reward_mode = n_cities, reward_mode
        self.action_space = spaces.Discrete(n_cities)
        # per city: x, y, visited, is_current, distance to current city
        self.observation_space = spaces.Box(0.0, 2.0, shape=(5 * n_cities,), dtype=np.float32)
        self._rng = np.random.default_rng()

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options is not None and "coords" in options:
            self.coords = np.asarray(options["coords"], dtype=np.float32)
        else:
            self.coords = self._rng.random((self.n, 2)).astype(np.float32)
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        self.dist = np.sqrt((diff ** 2).sum(-1))
        self.visited = np.zeros(self.n, dtype=bool)
        self.cur, self.visited[0] = 0, True
        self.length = 0.0
        return self._obs(), {}

    def _obs(self):
        cur = np.zeros(self.n, dtype=np.float32)
        cur[self.cur] = 1.0
        return np.concatenate([self.coords.ravel(), self.visited.astype(np.float32),
                               cur, self.dist[self.cur]]).astype(np.float32)

    def action_masks(self):
        return ~self.visited

    def step(self, action):
        action = int(action)
        assert not self.visited[action], "invalid action (should be masked)"
        d = float(self.dist[self.cur, action])
        self.cur, self.visited[action] = action, True
        self.length += d
        done = bool(self.visited.all())
        if done:
            back = float(self.dist[self.cur, 0])
            self.length += back
            d += back
        if self.reward_mode == "step":
            reward = -d
        else:
            reward = -self.length if done else 0.0
        return self._obs(), reward, done, False, ({"tour_length": self.length} if done else {})


def make_test_set(n_cities, n_instances=100, seed=12345):
    return np.random.default_rng(seed).random((n_instances, n_cities, 2)).astype(np.float32)


def nearest_neighbor_length(coords):
    n = len(coords)
    dist = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    visited, cur, total = np.zeros(n, bool), 0, 0.0
    visited[0] = True
    for _ in range(n - 1):
        d = np.where(visited, np.inf, dist[cur])
        nxt = int(d.argmin())
        total += dist[cur, nxt]
        visited[nxt], cur = True, nxt
    return total + dist[cur, 0]


def random_length(coords, rng):
    n = len(coords)
    perm = np.concatenate([[0], rng.permutation(np.arange(1, n))])
    pts = coords[perm]
    return float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).sum())
