"""Starter agent for the Snake reinforcement learning challenge.

The provided RandomAgent is intentionally simple. Candidates should replace it
with their own RL agent, such as Q-learning, DQN, or PPO.
PPO agent for the Snake reinforcement learning challenge.

This replaces the RandomAgent baseline with an on-policy Proximal Policy
Optimization (PPO) agent (Schulman et al., 2017, "Proximal Policy
Optimization Algorithms"). The clipped-surrogate objective and the overall
rollout -> GAE -> multi-epoch-minibatch-update loop follow the structure
described in that paper (and mirrored in common reference implementations
such as OpenAI's Spinning Up and Stable-Baselines3); the code here is a
from-scratch, dependency-light reimplementation on top of PyTorch, written to
match the fixed `agent.py` interface used by `train.py` / `evaluate.py`
(`act`, `observe`, `train_step`, `save`, `load`).

Since `train.py` calls `agent.observe()` and `agent.train_step()` once per
environment step (not once per episode), the agent buffers transitions
internally and only performs a PPO update once it has collected
`rollout_length` steps -- exactly the same as calling a PPO `learn()` loop
every N steps in a standard implementation, just spread across many
`train_step()` calls instead of one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

# ---------------------------------------------------------------------------
# State encoding
# ---------------------------------------------------------------------------
""" Encoding the raw grid+scalars into an 11-dimensional hand-crafted feature
 vector rather than feeding a CNN the raw grid. Snake is small and the
 relevant information (immediate danger + heading + food direction) is
 local, so a compact vector trains a PPO MLP far faster than a CNN over a
 mostly-empty 10x10 grid and is easy to sanity-check by hand:

   [0] danger_straight   -- moving straight would hit a wall/body
   [1] danger_right      -- turning right then moving would hit wall/body
   [2] danger_left       -- turning left then moving would hit wall/body
   [3] heading_up
   [4] heading_right
   [5] heading_down
   [6] heading_left
   [7] food_left
   [8] food_right
   [9] food_up
   [10] food_down

 This is a well-known representation for small grid-based Snake agents and
 generalizes across grid sizes since nothing here is scaled by grid_size.

STATE_SIZE = 11
ACTION_SIZE = 3

Mirrors snake_env.DIRECTIONS: 0=up (dy-1), 1=right (dx+1), 2=down (dy+1), 3=left (dx-1)
"""
_DELTAS = np.array([[0, -1], [1, 0], [0, 1], [-1, 0]], dtype=np.int16)
_SNAKE_BODY = 1


def _turn(direction: int, action: int) -> int:
    if action == 1:  # turn right
        return (direction + 1) % 4
    if action == 2:  # turn left
        return (direction - 1) % 4
    return direction  # straight


def _is_blocked(grid: np.ndarray, cell: tuple[int, int]) -> bool:
    x, y = cell
    size = grid.shape[0]
    if x < 0 or x >= size or y < 0 or y >= size:
        return True
    return bool(grid[x, y] == _SNAKE_BODY)


def encode_observation(observation: dict[str, Any]) -> np.ndarray:
    """Turn a raw SnakeEnv observation into an 11-dim feature vector."""
    grid = observation["grid"]
    head_x, head_y = int(observation["head"][0]), int(observation["head"][1])
    food_x, food_y = int(observation["food"][0]), int(observation["food"][1])
    direction = int(observation["direction"])

    danger = np.zeros(3, dtype=np.float32)
    for action in (0, 1, 2):  # straight, right, left
        new_direction = _turn(direction, action)
        dx, dy = _DELTAS[new_direction]
        next_cell = (head_x + int(dx), head_y + int(dy))
        danger[action] = float(_is_blocked(grid, next_cell))

    heading = np.zeros(4, dtype=np.float32)
    heading[direction] = 1.0

    food = np.array(
        [
            float(food_x < head_x),  # left
            float(food_x > head_x),  # right
            float(food_y < head_y),  # up
            float(food_y > head_y),  # down
        ],
        dtype=np.float32,
    )

    return np.concatenate([danger, heading, food]).astype(np.float32)


# ---------------------------------------------------------------------------
# Actor-critic network
# ---------------------------------------------------------------------------


class ActorCritic(nn.Module):
    def __init__(self, state_size: int = STATE_SIZE, action_size: int = ACTION_SIZE, hidden_size: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden_size, action_size)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(x)
        logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)
        return logits, value


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------


class RolloutBuffer:
    def __init__(self) -> None:
        self.states: list[np.ndarray] = []
        self.actions: list[int] = []
        self.logprobs: list[float] = []
        self.values: list[float] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []

    def __len__(self) -> int:
        return len(self.states)

    def add(self, state, action, logprob, value, reward, done) -> None:
        self.states.append(state)
        self.actions.append(action)
        self.logprobs.append(logprob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def clear(self) -> None:
        self.__init__()


# ---------------------------------------------------------------------------
# PPO agent
# ---------------------------------------------------------------------------


class PPOAgent:
    """On-policy PPO agent with clipped surrogate objective + GAE."""

    def __init__(
        self,
        state_size: int = STATE_SIZE,
        action_size: int = ACTION_SIZE,
        seed: int | None = None,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        rollout_length: int = 2048,
        epochs: int = 4,
        minibatch_size: int = 64,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
    ) -> None:
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.rollout_length = rollout_length
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        self.device = torch.device("cpu")
        if seed is not None:
            torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.network = ActorCritic(state_size, action_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)

        self.buffer = RolloutBuffer()
        self._pending: dict[str, Any] | None = None  # cache between act() and observe()
        self._bootstrap_value = 0.0
        self._bootstrap_done = True

        self.total_steps = 0
        self.total_updates = 0

    # -- interface required by train.py / evaluate.py -----------------

    def act(self, observation: dict[str, Any], training: bool = True) -> int:
        state = encode_observation(observation)
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            logits, value = self.network(state_tensor)
            dist = Categorical(logits=logits)

            if training:
                action_tensor = dist.sample()
            else:
                # Deterministic (greedy) action at evaluation time.
                action_tensor = torch.argmax(logits, dim=-1)

            logprob_tensor = dist.log_prob(action_tensor)

        action = int(action_tensor.item())

        if training:
            self._pending = {
                "state": state,
                "action": action,
                "logprob": float(logprob_tensor.item()),
                "value": float(value.item()),
            }

        return action

    def observe(
        self,
        observation: dict[str, Any],
        action: int,
        reward: float,
        next_observation: dict[str, Any],
        done: bool,
    ) -> None:
        if self._pending is None:
            # observe() called without a matching training act(); nothing to store.
            return

        self.buffer.add(
            state=self._pending["state"],
            action=self._pending["action"],
            logprob=self._pending["logprob"],
            value=self._pending["value"],
            reward=float(reward),
            done=bool(done),
        )
        self._pending = None
        self.total_steps += 1

        # Cache a bootstrap value estimate for GAE in case the rollout buffer
        # fills up mid-episode (train_step() is called once per env step, so
        # an update may need to trigger before the episode terminates).
        if done:
            self._bootstrap_value = 0.0
            self._bootstrap_done = True
        else:
            next_state = encode_observation(next_observation)
            with torch.no_grad():
                next_state_tensor = torch.as_tensor(
                    next_state, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                _, next_value = self.network(next_state_tensor)
            self._bootstrap_value = float(next_value.item())
            self._bootstrap_done = False

    def train_step(self) -> dict[str, float]:
        if len(self.buffer) < self.rollout_length:
            return {}
        return self._update()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_type": "ppo",
            "state_size": self.state_size,
            "action_size": self.action_size,
            "model_state_dict": self.network.state_dict(),
            "total_steps": self.total_steps,
            "total_updates": self.total_updates,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, seed: int | None = None) -> "PPOAgent":
        path = Path(path)
        if not path.exists():
            return cls(seed=seed)

        payload = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(
            state_size=int(payload.get("state_size", STATE_SIZE)),
            action_size=int(payload.get("action_size", ACTION_SIZE)),
            seed=seed,
        )
        agent.network.load_state_dict(payload["model_state_dict"])
        agent.total_steps = int(payload.get("total_steps", 0))
        agent.total_updates = int(payload.get("total_updates", 0))
        agent.network.eval()
        return agent

    # -- PPO update -----------------------------------------------------

    def _compute_gae(self) -> tuple[np.ndarray, np.ndarray]:
        rewards = np.asarray(self.buffer.rewards, dtype=np.float32)
        values = np.asarray(self.buffer.values, dtype=np.float32)
        dones = np.asarray(self.buffer.dones, dtype=np.float32)

        n = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        next_value = 0.0 if self._bootstrap_done else self._bootstrap_value

        for t in reversed(range(n)):
            if t == n - 1:
                next_non_terminal = 1.0 - float(self._bootstrap_done)
                next_val = next_value
            else:
                next_non_terminal = 1.0 - dones[t]
                next_val = values[t + 1]

            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        return advantages, returns

    def _update(self) -> dict[str, float]:
        advantages, returns = self._compute_gae()

        states = torch.as_tensor(np.asarray(self.buffer.states), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.asarray(self.buffer.actions), dtype=torch.long, device=self.device)
        old_logprobs = torch.as_tensor(np.asarray(self.buffer.logprobs), dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        n = len(self.buffer)
        indices = np.arange(n)

        policy_losses, value_losses, entropy_losses = [], [], []

        for _ in range(self.epochs):
            self.rng.shuffle(indices)
            for start in range(0, n, self.minibatch_size):
                batch_idx = indices[start : start + self.minibatch_size]
                batch_idx_t = torch.as_tensor(batch_idx, dtype=torch.long, device=self.device)

                batch_states = states[batch_idx_t]
                batch_actions = actions[batch_idx_t]
                batch_old_logprobs = old_logprobs[batch_idx_t]
                batch_advantages = advantages_t[batch_idx_t]
                batch_returns = returns_t[batch_idx_t]

                logits, values = self.network(batch_states)
                dist = Categorical(logits=logits)
                new_logprobs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logprobs - batch_old_logprobs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = nn.functional.mse_loss(values, batch_returns)

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy.item())

        self.total_updates += 1
        self.buffer.clear()

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropy_losses)),
        }


# ---------------------------------------------------------------------------
# Random baseline (kept for reference / fallback)
# ---------------------------------------------------------------------------


class RandomAgent:
    """A runnable baseline that chooses uniformly random actions."""

    def __init__(self, action_size: int = 3, seed: int | None = None) -> None:
        self.action_size = action_size
        self.rng = np.random.default_rng(seed)

    def act(self, observation: dict[str, Any], training: bool = True) -> int:
        del observation, training
        return int(self.rng.integers(self.action_size))

    def observe(
        self,
        observation: dict[str, Any],
        action: int,
        reward: float,
        next_observation: dict[str, Any],
        done: bool,
    ) -> None:
        del observation, action, reward, next_observation, done

    def train_step(self) -> dict[str, float]:
        return {}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"agent_type": "random", "action_size": self.action_size}
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, seed: int | None = None) -> "RandomAgent":
        path = Path(path)
        if not path.exists():
            return cls(seed=seed)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return cls(action_size=int(payload.get("action_size", 3)), seed=seed)


# ---------------------------------------------------------------------------
# Factory functions used by train.py / evaluate.py
# ---------------------------------------------------------------------------


def build_agent(seed: int | None = None) -> PPOAgent:
    """Factory used by train.py."""
    return PPOAgent(seed=seed)


def load_agent(path: str | Path, seed: int | None = None) -> PPOAgent:
    """Load a trained agent for evaluation."""
    return PPOAgent.load(path, seed=seed)
