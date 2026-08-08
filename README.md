# Snake RL Challenge — PPO Agent
 Name: Vishal Bhat
 Email: vishal123run@gmail.com Phone Number: 437-799-4847 

# Setup

```bash
py -m venv .venv
source .venv/bin/activate
py -m pip install -r requirements.txt
```

Train:

```bash
py train.py --episodes 4000 --seed 42 --log-every 200 --model-path artifacts/model.pt
```

Evaluate:

```bash
py evaluate.py --episodes 100 --model-path artifacts/my_model.pt
```

`train.py`, `evaluate.py`, and `snake_env.py` are unchanged from the starter
kit. All the RL logic lives in `agent.py`.

# Algorithm

**Proximal Policy Optimization (PPO)**, the clipped-surrogate variant from
Schulman et al.'s 2017 paper *"Proximal Policy Optimization Algorithms."*
PPO was chosen over tabular Q-learning or vanilla DQN for a few reasons
specific to this task:

- The action space is tiny (3 actions) and the state I engineered is a short
  hand-crafted vector, so a small on-policy actor-critic MLP trains quickly
  without needing a replay buffer or target network.
- PPO's clipped objective keeps policy updates stable, which matters here
  because Snake's reward signal is a mix of dense shaping (distance-based)
  and sparse terminal signals (food / collision) — large policy jumps from
  an unclipped policy-gradient method tend to destabilize on that mixture.
- On-policy learning also sidesteps some of the reward-hacking risk from
  distance shaping (see "Reward Design" below): because the policy is
  re-collected under its own recent behavior every rollout, an emerging
  "loop forever near the food without eating" degenerate strategy shows up
  immediately in the return signal and gets corrected within the next couple
  of updates, rather than sitting in a replay buffer being reinforced by
  stale transitions.

`agent.py` implements PPO from scratch on top of PyTorch (actor-critic
network, GAE advantage estimation, clipped surrogate loss, multiple epochs
over shuffled minibatches). The overall structure follows the standard PPO
recipe as described in the original paper and mirrored in reference
implementations such as OpenAI's Spinning Up docs and Stable-Baselines3;
no code was copied from either, this is a from-scratch reimplementation.

One integration detail worth calling out: `train.py` calls `agent.observe()`
and `agent.train_step()` once per environment step rather than once per
rollout, so `PPOAgent` buffers transitions internally and only fires an
actual PPO update once `rollout_length` (default 2048) steps have
accumulated — `train_step()` is a no-op otherwise. This preserves the fixed
`agent.py` interface (`act` / `observe` / `train_step` / `save` / `load`)
without needing to touch `train.py`.

## State / Observation Design

Rather than feeding the raw 10x10 grid into a CNN, I hand-engineered an
11-dimensional feature vector per step (`encode_observation` in
`agent.py`):

| Index | Feature | Meaning |
|---|---|---|
| 0–2 | `danger_straight`, `danger_right`, `danger_left` | Would taking this action hit a wall or the snake's own body next step? |
| 3–6 | `heading_up/right/down/left` | One-hot current heading |
| 7–10 | `food_left/right/up/down` | Is the food to the left/right/above/below the head? |


I chose it over the raw grid for two reasons: (1) the grid is 10x10 and
mostly empty, so a CNN would need many more samples to learn what the danger
features hand it directly; (2) the features generalize across grid sizes
since nothing is scaled by `grid_size`, which matters for the "random map
size" follow-up variant. The trade-off is that the agent has no memory of
where the rest of its body is beyond the immediate 3-cell danger check —
this is the main source of the collisions that remain at longer snake
lengths (see "Problems Encountered" below).

## Reward Design

I kept the environment's default shaped reward (`SnakeConfig` defaults):
food `+10`, collision `-10`, small per-step survival reward `+0.01`, moving
closer to food `+0.1`, moving farther `-0.1`, and a `-2` penalty plus
truncation if `max_steps_without_food` (100) is exceeded.

In training, I did not observe the agent converging to a hovering policy — success rate reached 99% by the
final evaluation — but I'd watch for it if the food reward were reduced or
the timeout were relaxed.

## Training Duration and Compute

- 4000 episodes, single seed (42), CPU only (no GPU used or needed given
  the network size).
- PPO hyperparameters: `rollout_length=2048`, `epochs=4`,
  `minibatch_size=64`, `gamma=0.99`, `gae_lambda=0.95`, `clip_eps=0.2`,
  `lr=3e-4`, `entropy_coef=0.01`, `value_coef=0.5`, hidden size 128
  (2-layer MLP, tanh activations, shared trunk with separate policy/value
  heads).
- Wall-clock time: roughly 8 minutes on the CPU-only sandbox this was
  developed in.
- Training log (from `train.py`'s periodic logging, window = 200 episodes):
  the moving-average score climbed steadily from ~0.1 in the first 200
  episodes to ~1.1 by episode 2000, ~5.9 by episode 3000, and ~8.9 by the
  final window (episodes 3800–4000), with average episode length growing
  from ~15 steps early on (snake dies almost immediately) to ~140 steps
  once it reliably survives and hunts food.

## Final Evaluation Metrics

Run with `python evaluate.py --episodes 100 --model-path artifacts/model.pt --seed 123`:

| Metric | Value |
|---|---|
| Average score | 9.39 |
| Average survival steps | 186.1 |
| Success rate (ate ≥1 food) | 98.00% |
| Best score | 35 |

## Problems Encountered

- **Interface mismatch between per-step training loop and PPO's batch
  nature.** PPO is normally written as "collect a rollout, then update,"
  but the given `train.py` calls `observe()`/`train_step()` every single
  env step across variable-length episodes. Solved by having `PPOAgent`
  buffer transitions internally and self-trigger an update once
  `rollout_length` steps have accumulated, using a cached bootstrap value
  from `observe()`'s `next_observation` for GAE when the rollout is cut off
  mid-episode.
- **Reward scale mismatch across shaping terms.** Early on I mis-estimated
  how much the `+0.1`/`-0.1` distance shaping would matter relative to the
  `+10` food reward; because the gap is large by construction in this
  environment's defaults, no rebalancing was needed, but this is the first
  thing I'd re-check if the follow-up modifications alter reward scale
  (e.g. sparse-rewards-only mode, see below).
- **Collisions with the snake's own body at longer lengths.** The
  hand-crafted state only checks the 3 cells immediately adjacent to the
  head, so the agent has no signal about its own body a few cells further
  away. This shows up as the agent occasionally trapping itself once the
  snake gets long (visible in the gap between the 98% success rate and the
  average score being well below the theoretical maximum for a 10x10
  grid).

## Future Improvements

- Add longer-range self-awareness to the state (e.g. a small local window
  or ray-casting distances in each of the 4 directions to the nearest
  body/wall) to reduce self-collisions at length.
- Try a CNN over the raw grid as an alternative to the hand-crafted vector,
  which would likely become worth the extra sample complexity once
  obstacles or partial observability are introduced (see below).
- Add a learning-rate schedule and evaluate variance across multiple
  training seeds, not just multiple evaluation seeds — training curves in
  RL are seed-sensitive and single-seed results (as reported above) can
  overstate reliability.
- Track a KL-divergence or clip-fraction diagnostic during training to
  catch policy updates that are too aggressive despite the clip, which
  would otherwise be invisible in the score/steps logging `train.py`
  already prints.

## Follow-Up Modification Notes

Brief notes on how I'd adapt this solution if asked, without having
implemented them:

- **Two food types (positive/negative):** extend the state's food features
  to distinguish food type (e.g. separate one-hot blocks per food type) and
  make the reward negative for eating the bad type; PPO's structure doesn't
  need to change.
- **Random map size:** the state encoding already avoids scaling by
  `grid_size`, so it should transfer with more training episodes and
  possibly domain-randomizing `grid_size` per episode during training so
  the policy doesn't overfit to one board size.
- **Obstacles:** add an `obstacle` category to the danger checks the same
  way body cells are checked today.
- **Partial observability:** would require adding recurrence (e.g. a GRU in
  the actor-critic trunk) or frame-stacking, since the current state is a
  fully-observed snapshot; this would need a design change beyond
  `encode_observation`.
- **Sparse rewards only when food is eaten:** removing the distance shaping
  would make credit assignment much harder over 100+ step episodes; I'd
  expect to need either a higher `gamma`/`gae_lambda`, many more training
  episodes, or an auxiliary exploration bonus to get comparable results.

## External Sources

- Schulman, J. et al., *"Proximal Policy Optimization Algorithms"* (2017) —
  source of the clipped-surrogate objective and the overall PPO update
  structure implemented in `agent.py`.
- OpenAI Spinning Up docs and Stable-Baselines3 were used as general
  reference for standard PPO implementation conventions (GAE formulation,
  minibatch/epoch structure). No code was copied from either; `agent.py` is
  a from-scratch implementation.
