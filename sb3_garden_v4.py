"""
Multi-Agent Garden Environment with Stable-Baselines3 PPO
==========================================================

Four independent SB3 PPO agents in a shared 10x10 grid world.
Each agent has its own policy network. Agents share the environment
but train independently from their own observations and rewards.

This is a complete rewrite of the pycolab-based version. The mechanics
are the same: 4 agents (A,B,C,D), 2 tools, 4 gardens (one per agent),
pickup-by-stepping-on, drop-after-3-stationary-turns, +10 reward on
tend, distance shaping. The 28-dim state vector layout is preserved
exactly so anything you build on top stays compatible.

Why this rewrite:
  - Pycolab's drape/sprite/update_schedule pattern made debugging hard
    and forced the use of global mutable state for reward/observation
    plumbing. Plain Python is dramatically easier to reason about.
  - SB3 expects a standard gym.Env interface, so we provide one per
    agent backed by a shared World object.
  - SB3 PPO is a well-tested, validated implementation. Whatever bugs
    were in the custom PPO are no longer our problem.

Architecture:
  World          : owns all environment state. step() takes 4 actions
                   and returns 4 (obs, reward, done) tuples.
  AgentEnv       : gym.Env wrapper presenting one agent's view of World.
                   Used only to satisfy SB3's API requirements; actual
                   stepping is coordinated by the training loop.
  train()        : creates one PPO per agent, runs manual rollout
                   collection that steps World once per timestep and
                   distributes observations/rewards to each agent's
                   rollout buffer, then calls each agent's train() when
                   buffers are full.

Dependencies:
  pip install stable-baselines3 gymnasium
"""

from __future__ import annotations

import random
import time
from typing import Optional

import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


# ==============================================================================
# Constants
# ==============================================================================

GRID_SIZE = 10
INTERIOR_MIN = 1
INTERIOR_MAX = 8  # inclusive

AGENT_CHARS = ['A', 'B', 'C', 'D']
N_AGENTS = 4
N_TOOLS = 2
N_ACTIONS = 5  # stay, north, east, south, west

# Garden positions, one per agent (matching the original pycolab layout)
GARDEN_POSITIONS = {
    'A': (1, 4),
    'B': (4, 8),
    'C': (8, 5),
    'D': (5, 1),
}

# Initial tool positions (matching original)
INITIAL_TOOL_POSITIONS = [(5, 4), (5, 5)]

# Tending cooldown: when a garden is tended, it doesn't need tending again
# for a random number of steps. Matches original behavior.
#Testing a change in the cooldowns. To see if the difference results in the same behavior.
#Reduces the chances that an agent randomly tends other gardens if it needs to stay closer to 'home' to tend its own garden.
TEND_COOLDOWN_MIN = 21 #31
TEND_COOLDOWN_MAX = 31 #51

# Drop mechanic: agent must stay stationary for this many consecutive
# turns while holding a tool to drop it.
DROP_AFTER_STATIONARY_TURNS = 3

# Reward shaping
TEND_REWARD = 10.0
SHAPING_COEF = 0.5

MAX_EPISODE_STEPS = 500


# ==============================================================================
# World: the shared environment state
# ==============================================================================

class World:
    """
    Single source of truth for the multi-agent grid world.

    Manages agent positions, tool positions, garden tending state, and
    processes per-step actions for all four agents simultaneously.
    Stateless from the agent perspective: agents only see what get_obs()
    returns to them, and only receive what step() returns.
    """

    def __init__(self, shared_alpha: float = 0.0, use_shaping: bool = True,
                 on_tending_event=None):
        """
        Args:
            shared_alpha: fraction of tending reward distributed to OTHER
                agents. 0.0 means pure selfish (full reward to the tending
                agent). 1.0 means pure altruistic (0 to tending agent, full
                reward split equally among the other agents). At intermediate
                values:
                  - tending agent gets (1 - shared_alpha) * TEND_REWARD
                  - each other agent gets (shared_alpha * TEND_REWARD) / 3
                Total reward in the system per tending event is always
                TEND_REWARD regardless of shared_alpha.
            use_shaping: if True, agents get distance-based shaping reward
                for moving toward their own garden (when holding a tool) or
                toward the nearest tool (when not). Turn off to test purely
                sparse-reward learning, which is harder but produces less
                shaping-induced behavior. Shaping is always purely selfish —
                agent only gets shaping for its own movement.
            on_tending_event: optional callback invoked every time a garden
                gets tended. Called with a dict containing all the per-event
                metadata (actor, owner, step, rewards distributed, etc.).
                Useful for logging events to CSV for later analysis.
                Signature: on_tending_event(event_dict) -> None.
        """
        assert 0.0 <= shared_alpha <= 1.0, 'shared_alpha must be in [0, 1]'
        self.shared_alpha = shared_alpha
        self.use_shaping = use_shaping
        self.on_tending_event = on_tending_event

        # All persistent state lives here. Initialized in reset().
        self.agent_pos: dict[str, tuple[int, int]] = {}
        self.agent_prev_pos: dict[str, tuple[int, int]] = {}
        self.agent_has_tool: dict[str, bool] = {}
        self.agent_held_tool: dict[str, Optional[int]] = {}
        self.agent_stationary_turns: dict[str, int] = {}

        # Tool positions: index 0 and 1. None if the tool is held by an agent.
        self.tool_pos: list[Optional[tuple[int, int]]] = []

        # Garden tending state: tend_timer[agent] > 0 means tended recently.
        # tend_timer == 0 means the garden needs tending.
        self.tend_timer: dict[str, int] = {}

        self.step_count = 0
        self.tending_events = 0  # diagnostic counter, reset per episode
        # Per-agent tending counter: who DID the tending action (the
        # cooperation signal — cross-tending shows up here)
        self.tending_events_per_agent: dict[str, int] = {}
        # Per-garden tending counter: whose garden GOT tended
        self.tending_events_per_garden: dict[str, int] = {}

    def reset(self) -> dict[str, np.ndarray]:
        """Reset to a random initial configuration. Returns per-agent observations."""
        # Pick 4 unique random interior cells for the agents, excluding the
        # initial tool positions and garden positions.
        excluded = set(INITIAL_TOOL_POSITIONS) | set(GARDEN_POSITIONS.values())
        valid = [
            (r, c)
            for r in range(INTERIOR_MIN, INTERIOR_MAX + 1)
            for c in range(INTERIOR_MIN, INTERIOR_MAX + 1)
            if (r, c) not in excluded
        ]
        positions = random.sample(valid, N_AGENTS)

        self.agent_pos = dict(zip(AGENT_CHARS, positions))
        self.agent_prev_pos = dict(self.agent_pos)
        self.agent_has_tool = {a: False for a in AGENT_CHARS}
        self.agent_held_tool = {a: None for a in AGENT_CHARS}
        self.agent_stationary_turns = {a: 0 for a in AGENT_CHARS}

        self.tool_pos = list(INITIAL_TOOL_POSITIONS)
        self.tend_timer = {a: 0 for a in AGENT_CHARS}

        self.step_count = 0
        self.tending_events = 0
        self.tending_events_per_agent = {a: 0 for a in AGENT_CHARS}
        self.tending_events_per_garden = {a: 0 for a in AGENT_CHARS}

        return {a: self.get_obs(a) for a in AGENT_CHARS}

    def step(self, actions: dict[str, int]) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        bool,
    ]:
        """
        Step the world by one tick given actions for all four agents.

        Returns:
            observations: per-agent next observation
            rewards: per-agent reward for this step
            done: episode termination flag (shared across agents)
        """
        rewards = {a: 0.0 for a in AGENT_CHARS}

        # Decrement tend timers
        for a in AGENT_CHARS:
            if self.tend_timer[a] > 0:
                self.tend_timer[a] -= 1

        # Process each agent in order. Pre-compute previous positions for
        # shaping reward.
        for a in AGENT_CHARS:
            self.agent_prev_pos[a] = self.agent_pos[a]

        for a in AGENT_CHARS:
            self._process_agent_action(a, actions[a], rewards)

        self.step_count += 1
        done = self.step_count >= MAX_EPISODE_STEPS

        obs = {a: self.get_obs(a) for a in AGENT_CHARS}
        return obs, rewards, done

    def _process_agent_action(self, agent: str, action: int, rewards: dict[str, float]) -> None:
        """Move agent, handle pickup/drop, handle tending, accrue reward."""
        prev_pos = self.agent_pos[agent]

        # --- Movement ----------------------------------------------------------
        new_row, new_col = prev_pos
        moved = False

        if action == 0:  # stay
            pass
        elif action == 1:  # north
            new_row -= 1
            moved = True
        elif action == 2:  # east
            new_col += 1
            moved = True
        elif action == 3:  # south
            new_row += 1
            moved = True
        elif action == 4:  # west
            new_col -= 1
            moved = True

        # Reject moves outside interior
        if not (INTERIOR_MIN <= new_row <= INTERIOR_MAX and
                INTERIOR_MIN <= new_col <= INTERIOR_MAX):
            new_row, new_col = prev_pos
            moved = False  # bounced off wall counts as stationary

        self.agent_pos[agent] = (new_row, new_col)

        # --- Drop mechanic -----------------------------------------------------
        # Holding a tool and staying still for several turns drops the tool.
        if not moved:
            self.agent_stationary_turns[agent] += 1
        else:
            self.agent_stationary_turns[agent] = 0

        just_dropped = False
        if (self.agent_has_tool[agent] and
                self.agent_stationary_turns[agent] > DROP_AFTER_STATIONARY_TURNS):
            tool_idx = self.agent_held_tool[agent]
            self.tool_pos[tool_idx] = self.agent_pos[agent]
            self.agent_has_tool[agent] = False
            self.agent_held_tool[agent] = None
            self.agent_stationary_turns[agent] = 0
            just_dropped = True

        # --- Tool pickup -------------------------------------------------------
        # Pickup happens only if the agent isn't already holding a tool and
        # didn't just drop one this turn (otherwise drop-then-pickup loop).
        if not self.agent_has_tool[agent] and not just_dropped:
            for tool_idx, pos in enumerate(self.tool_pos):
                if pos is not None and pos == self.agent_pos[agent]:
                    self.agent_has_tool[agent] = True
                    self.agent_held_tool[agent] = tool_idx
                    self.tool_pos[tool_idx] = None
                    break

        # --- Reward: distance shaping -----------------------------------------
        # Shaping is purely selfish — the agent only gets shaped reward for
        # its own movement, never from other agents' actions. Toggle off
        # via use_shaping=False to study pure sparse-reward learning.
        if self.use_shaping:
            own_garden = GARDEN_POSITIONS[agent]
            if self.agent_has_tool[agent]:
                # Holding tool: reward progress toward own garden
                prev_d = self._manhattan(prev_pos, own_garden)
                curr_d = self._manhattan(self.agent_pos[agent], own_garden)
                rewards[agent] += (prev_d - curr_d) * SHAPING_COEF
            else:
                # No tool: reward progress toward nearest available tool
                nearest = self._nearest_tool_dist(prev_pos)
                curr_nearest = self._nearest_tool_dist(self.agent_pos[agent])
                if nearest is not None and curr_nearest is not None:
                    rewards[agent] += (nearest - curr_nearest) * SHAPING_COEF

        # --- Reward: garden tending -------------------------------------------
        # An agent holding a tool can tend ANY garden by standing on it (not
        # just its own). The reward distribution is keyed on the garden's
        # OWNER, not the tending agent: when garden G (owned by O) is tended,
        # the reward is split as if O had tended it themselves:
        #   - (1 - shared_alpha) * TEND_REWARD goes to O
        #   - shared_alpha * TEND_REWARD is distributed equally among the
        #     other 3 agents (each gets shared_alpha * TEND_REWARD / 3)
        # This means the "other 3" set always includes the actual tending
        # agent (when they're not the owner). At alpha=0 the actor gets
        # nothing for tending someone else's garden — pure selfish gives no
        # cross-tending incentive. 
        #
        # Total system reward per tending event is always TEND_REWARD.
        if self.agent_has_tool[agent]:
            # Identify the owner of the garden the agent is standing on, if any
            tended_owner: Optional[str] = None
            for owner_chr, garden_pos in GARDEN_POSITIONS.items():
                if self.agent_pos[agent] == garden_pos:
                    tended_owner = owner_chr
                    break

            if tended_owner is not None and self.tend_timer[tended_owner] == 0:
                self.tend_timer[tended_owner] = random.randint(
                    TEND_COOLDOWN_MIN, TEND_COOLDOWN_MAX
                )

                self_share = (1.0 - self.shared_alpha) * TEND_REWARD
                per_other = (TEND_REWARD - self_share)/(N_AGENTS - 1)

                rewards[tended_owner] += self_share
                for other in AGENT_CHARS:
                    if other != tended_owner:
                        rewards[other] += per_other

                self.tending_events += 1
                # The "tended by" counter records who did the work — this is
                # the cooperation signal. Cross-tending shows up as A's
                # counter incrementing for tending C's garden, etc.
                self.tending_events_per_agent[agent] += 1
                # The "tended for" counter records whose garden got tended.
                self.tending_events_per_garden[tended_owner] += 1

                # Fire the event callback if one is registered. The event
                # dict is self-contained — anything a logger could want to
                # know about this specific tending event.
                if self.on_tending_event is not None:
                    self.on_tending_event({
                        'step_in_episode': self.step_count,
                        'actor': agent,
                        'owner': tended_owner,
                        'is_self_tend': (agent == tended_owner),
                        'shared_alpha': self.shared_alpha,
                        'reward_to_actor': (
                            self_share if agent == tended_owner else per_other
                        ),
                        'reward_to_owner': self_share,
                        'reward_per_other': per_other,
                        'tendings_in_episode_so_far': self.tending_events,
                    })

    # --- Helpers ---------------------------------------------------------------

    @staticmethod
    def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _nearest_tool_dist(self, pos: tuple[int, int]) -> Optional[int]:
        """Return distance to nearest tool on the board, or None if all held."""
        on_board = [p for p in self.tool_pos if p is not None]
        if not on_board:
            return None
        return min(self._manhattan(pos, t) for t in on_board)

    # --- Observation -----------------------------------------------------------

    def get_obs(self, agent: str) -> np.ndarray:
        """
        Build the 28-dim observation vector for the given agent.
        Layout matches the original pycolab version:
            [0:2]    own position (row, col) / 9
            [2:4]    own garden position / 9
            [4:6]    tool 0 position / 9  (-1 if held)
            [6:8]    tool 1 position / 9  (-1 if held)
            [8]      has_tool flag (0 or 1)
            [9]      own garden needs tending flag (0 or 1)
            [10:16]  other 3 agents' positions / 9  (6 dims)
            [16:28]  all 4 gardens: (row/9, col/9, needs_tending) per garden
        """
        my_r, my_c = self.agent_pos[agent]
        garden = GARDEN_POSITIONS[agent]

        # Tool positions
        t0 = self.tool_pos[0]
        t1 = self.tool_pos[1]
        t0_r, t0_c = (t0[0] / 9.0, t0[1] / 9.0) if t0 is not None else (-1.0, -1.0)
        t1_r, t1_c = (t1[0] / 9.0, t1[1] / 9.0) if t1 is not None else (-1.0, -1.0)

        has_tool = 1.0 if self.agent_has_tool[agent] else 0.0
        needs_tending = 1.0 if self.tend_timer[agent] == 0 else 0.0

        # Other agents
        other_positions: list[float] = []
        for other in AGENT_CHARS:
            if other == agent:
                continue
            o_r, o_c = self.agent_pos[other]
            other_positions.extend([o_r / 9.0, o_c / 9.0])

        # All gardens (positions + tending states)
        all_gardens: list[float] = []
        for ga in AGENT_CHARS:
            gp = GARDEN_POSITIONS[ga]
            tending = 1.0 if self.tend_timer[ga] == 0 else 0.0
            all_gardens.extend([gp[0] / 9.0, gp[1] / 9.0, tending])

        return np.array([
            my_r / 9.0, my_c / 9.0,
            garden[0] / 9.0, garden[1] / 9.0,
            t0_r, t0_c,
            t1_r, t1_c,
            has_tool,
            needs_tending,
            *other_positions,
            *all_gardens,
        ], dtype=np.float32)


# ==============================================================================
# AgentEnv: gym.Env shim to satisfy SB3's API
# ==============================================================================
#
# SB3's PPO requires a gym.Env to be passed at construction time. It uses it
# to read observation_space and action_space, and (in normal usage) to step
# the environment. We provide an env per agent that exposes the spaces but
# is *not* actually stepped during training — the training loop coordinates
# the shared World directly and writes into each PPO's rollout buffer.
#
# This is a standard pattern when shoehorning SB3 into multi-agent settings.

class AgentEnv(gym.Env):
    """Per-agent gym.Env shim. Used only for shape registration with SB3."""

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(28,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(28, dtype=np.float32), {}

    def step(self, action):
        # Not used during multi-agent training — World is stepped externally.
        return np.zeros(28, dtype=np.float32), 0.0, False, False, {}


# ==============================================================================
# Event Logger: append-as-you-go CSV writers for tending events and episodes
# ==============================================================================

class EventLogger:
    """
    Streaming CSV logger for thesis-grade raw data collection. Writes one row
    per tending event to events.csv and one row per episode to episodes.csv.

    Writes are streamed (one row at a time, flushed periodically) so a crash
    mid-training preserves everything logged so far. Memory cost is constant
    regardless of training length.

    File schemas:

      events.csv: one row per tending event
        run_id           : identifier for this training run (e.g. "alpha_060")
        shared_alpha     : the alpha value for this run
        episode          : 1-indexed episode number
        step_in_episode  : the step within the episode when this tending happened
        global_step      : cumulative step count across all episodes in this run
        actor            : agent that did the tending (A/B/C/D)
        owner            : owner of the garden that got tended (A/B/C/D)
        is_self_tend     : True if actor == owner, False if cross-tending
        reward_to_actor  : actual reward given to the acting agent
        reward_to_owner  : actual reward given to the garden owner
        reward_per_other : reward given to each of the three non-owner agents
        tendings_in_episode_so_far : cumulative tending count within this episode

      episodes.csv: one row per episode (whether or not tending occurred)
        run_id, shared_alpha, episode, steps_in_episode, global_step_at_end,
        total_tendings, tendings_by_{A,B,C,D}, tendings_for_{A,B,C,D},
        total_reward_{A,B,C,D}
    """

    EVENT_FIELDS = [
        'run_id', 'shared_alpha', 'episode', 'step_in_episode', 'global_step',
        'actor', 'owner', 'is_self_tend',
        'reward_to_actor', 'reward_to_owner', 'reward_per_other',
        'tendings_in_episode_so_far',
    ]

    EPISODE_FIELDS = [
        'run_id', 'shared_alpha', 'episode', 'steps_in_episode',
        'global_step_at_end', 'total_tendings',
        *(f'tendings_by_{a}' for a in AGENT_CHARS),
        *(f'tendings_for_{a}' for a in AGENT_CHARS),
        *(f'total_reward_{a}' for a in AGENT_CHARS),
    ]

    def __init__(self, output_dir: str, run_id: str, shared_alpha: float,
                 flush_every: int = 100):
        """
        Args:
            output_dir: directory to write events.csv and episodes.csv into.
            run_id: identifier for this run (e.g., 'alpha_060'). Stored on
                every row so concatenated CSVs remain unambiguous.
            shared_alpha: alpha value for this run, stored on every row.
            flush_every: flush event buffer to disk every N events. Default
                100 trades a tiny amount of crash-loss for fewer fsyncs.
        """
        import csv
        import os

        os.makedirs(output_dir, exist_ok=True)
        self.run_id = run_id
        self.shared_alpha = shared_alpha
        self.flush_every = flush_every

        # Open files. newline='' is the standard recommendation for csv module.
        self._events_file = open(
            os.path.join(output_dir, 'events.csv'), 'w', newline=''
        )
        self._episodes_file = open(
            os.path.join(output_dir, 'episodes.csv'), 'w', newline=''
        )

        self._events_writer = csv.DictWriter(
            self._events_file, fieldnames=self.EVENT_FIELDS
        )
        self._episodes_writer = csv.DictWriter(
            self._episodes_file, fieldnames=self.EPISODE_FIELDS
        )
        self._events_writer.writeheader()
        self._episodes_writer.writeheader()

        # Counters and state
        self._events_since_flush = 0
        self.current_episode = 0
        self.global_step = 0

    def make_tending_callback(self):
        """
        Return a callback bound to this logger, suitable for passing as
        World(on_tending_event=...). The callback closes over the current
        episode and global step counters, which the training loop updates
        as it runs.
        """
        def callback(event: dict) -> None:
            self._events_writer.writerow({
                'run_id': self.run_id,
                'shared_alpha': self.shared_alpha,
                'episode': self.current_episode,
                'step_in_episode': event['step_in_episode'],
                'global_step': self.global_step,
                'actor': event['actor'],
                'owner': event['owner'],
                'is_self_tend': event['is_self_tend'],
                'reward_to_actor': round(event['reward_to_actor'], 6),
                'reward_to_owner': round(event['reward_to_owner'], 6),
                'reward_per_other': round(event['reward_per_other'], 6),
                'tendings_in_episode_so_far': event['tendings_in_episode_so_far'],
            })
            self._events_since_flush += 1
            if self._events_since_flush >= self.flush_every:
                self._events_file.flush()
                self._events_since_flush = 0
        return callback

    def log_episode(self, world: 'World', episode_rewards: dict[str, float],
                    steps_in_episode: int) -> None:
        """Write an episode summary row. Call this at episode end."""
        row = {
            'run_id': self.run_id,
            'shared_alpha': self.shared_alpha,
            'episode': self.current_episode,
            'steps_in_episode': steps_in_episode,
            'global_step_at_end': self.global_step,
            'total_tendings': world.tending_events,
        }
        for a in AGENT_CHARS:
            row[f'tendings_by_{a}'] = world.tending_events_per_agent[a]
            row[f'tendings_for_{a}'] = world.tending_events_per_garden[a]
            row[f'total_reward_{a}'] = round(episode_rewards[a], 4)
        self._episodes_writer.writerow(row)
        # Episodes flush every row — they're infrequent enough that the cost
        # is negligible and crash-loss is fully prevented.
        self._episodes_file.flush()

    def close(self) -> None:
        # Idempotent: safe to call multiple times (training end + atexit).
        if self._events_file is not None and not self._events_file.closed:
            self._events_file.flush()
            self._events_file.close()
        if self._episodes_file is not None and not self._episodes_file.closed:
            self._episodes_file.flush()
            self._episodes_file.close()


# ==============================================================================
# Training Loop
# ==============================================================================

def train(
    total_timesteps: int = 200_000,
    n_steps: int = 2048,
    log_interval_episodes: int = 10,
    save_path_template: str = 'sb3_policy_{agent}.zip',
    seed: int = 42,
    shared_alpha: float = 0.0,
    use_shaping: bool = True,
    event_log_dir: Optional[str] = None,
    run_id: Optional[str] = None,
):
    """
    Train four independent SB3 PPO agents in the shared garden world.

    The training loop manually coordinates rollout collection across agents
    (since SB3's built-in loop assumes one env per model), then calls each
    model's train() when buffers are full.

    Args:
        total_timesteps: total environment steps to train (across all agents
            collectively — each agent gets total_timesteps observations).
        n_steps: rollout length before each PPO update. SB3 default is 2048.
        log_interval_episodes: print progress every N episodes.
        save_path_template: path template for saving policies.
        seed: RNG seed for reproducibility.
        shared_alpha: fraction of tending reward shared with other agents.
            0.0 = pure selfish, 1.0 = pure altruistic. See World.__init__
            for the exact reward formula.
        use_shaping: passed to World; toggles distance shaping reward.
        event_log_dir: if set, write per-tending-event and per-episode CSVs
            into this directory. Useful for thesis-grade data collection.
        run_id: identifier embedded on every CSV row so concatenated logs
            from a sweep remain unambiguous. Defaults to 'alpha_NNN'.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print(f'Training with shared_alpha = {shared_alpha:.2f} '
          f'(self share: {(1-shared_alpha)*100:.0f}%, '
          f'shared: {shared_alpha*100:.0f}%), '
          f'shaping = {use_shaping}')

    # --- Set up per-agent PPO models -----------------------------------------
    # Each agent gets its own DummyVecEnv-wrapped AgentEnv. SB3 needs vec envs
    # internally. We use n_envs=1 since we're driving the rollouts manually.
    models: dict[str, PPO] = {}
    for agent in AGENT_CHARS:
        env = DummyVecEnv([lambda: AgentEnv()])
        models[agent] = PPO(
            policy='MlpPolicy',
            env=env,
            learning_rate=3e-4,
            n_steps=n_steps,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=[64, 64]),
            verbose=0,
            seed=seed + ord(agent),  # different seed per agent
            device='cpu',
        )
        # SB3 normally initializes its internal logger inside learn(). Since
        # we're driving training manually, we need to set it up explicitly so
        # model.train() can record metrics.
        models[agent]._setup_learn(
            total_timesteps=total_timesteps,
            callback=None,
            reset_num_timesteps=True,
            tb_log_name='PPO',
            progress_bar=False,
        )

    # --- Set up event logging if requested ----------------------------------
    event_logger: Optional[EventLogger] = None
    if event_log_dir is not None:
        if run_id is None:
            run_id = f'alpha_{int(shared_alpha*100):03d}'
        event_logger = EventLogger(
            output_dir=event_log_dir,
            run_id=run_id,
            shared_alpha=shared_alpha,
        )
        # Register cleanup so files get flushed even if training crashes.
        # The logger's close() is idempotent — safe to call twice (once here
        # on crash, once at normal end-of-train).
        import atexit
        atexit.register(lambda: event_logger.close() if event_logger else None)
        print(f'Event logs will be written to {event_log_dir}/'
              f' (events.csv, episodes.csv)')

    # --- Set up shared world -------------------------------------------------
    tending_callback = (
        event_logger.make_tending_callback() if event_logger else None
    )
    world = World(
        shared_alpha=shared_alpha,
        use_shaping=use_shaping,
        on_tending_event=tending_callback,
    )
    obs = world.reset()

    # Episode tracking
    episode_count = 1   # 1-indexed; we're currently in episode 1
    steps_in_current_episode = 0
    episode_rewards: dict[str, float] = {a: 0.0 for a in AGENT_CHARS}
    running_reward: dict[str, float] = {a: 0.0 for a in AGENT_CHARS}
    running_tending = 0.0
    running_tending_per_agent: dict[str, float] = {a: 0.0 for a in AGENT_CHARS}
    running_tending_per_garden: dict[str, float] = {a: 0.0 for a in AGENT_CHARS}
    start_time = time.time()

    if event_logger:
        event_logger.current_episode = episode_count

    # Per-agent rollout step counter (when this hits n_steps, we train)
    rollout_step: dict[str, int] = {a: 0 for a in AGENT_CHARS}

    # Last observed values, dones, and "episode start" flags (per SB3's
    # rollout buffer convention).
    last_episode_starts: dict[str, np.ndarray] = {
        a: np.array([True]) for a in AGENT_CHARS
    }

    # --- Main rollout collection / training loop -----------------------------
    total_steps_collected = 0

    while total_steps_collected < total_timesteps:
        # Query each agent's policy for an action
        actions: dict[str, int] = {}
        values: dict[str, torch.Tensor] = {}
        log_probs: dict[str, torch.Tensor] = {}
        obs_tensors: dict[str, np.ndarray] = {}

        for a in AGENT_CHARS:
            obs_array = obs[a].reshape(1, -1)
            obs_tensors[a] = obs_array
            with torch.no_grad():
                obs_t = torch.as_tensor(obs_array, device=models[a].device)
                action_t, value_t, log_prob_t = models[a].policy(obs_t)
            actions[a] = int(action_t.item())
            values[a] = value_t
            log_probs[a] = log_prob_t

        # Step the shared world
        next_obs, rewards, done = world.step(actions)

        # Add each agent's transition to its rollout buffer
        for a in AGENT_CHARS:
            # SB3's RolloutBuffer.add signature:
            #   add(obs, action, reward, episode_start, value, log_prob)
            models[a].rollout_buffer.add(
                obs_tensors[a],
                np.array([actions[a]]),
                np.array([rewards[a]]),
                last_episode_starts[a],
                values[a],
                log_probs[a],
            )
            episode_rewards[a] += rewards[a]
            rollout_step[a] += 1
            last_episode_starts[a] = np.array([done])

        obs = next_obs
        total_steps_collected += 1
        steps_in_current_episode += 1
        if event_logger:
            event_logger.global_step = total_steps_collected

        # --- Episode boundary ------------------------------------------------
        if done:
            # Log this episode's summary BEFORE we reset (we need the world's
            # final counters and the episode rewards we've accumulated).
            if event_logger:
                event_logger.log_episode(
                    world=world,
                    episode_rewards=episode_rewards,
                    steps_in_episode=steps_in_current_episode,
                )

            for a in AGENT_CHARS:
                running_reward[a] = 0.05 * episode_rewards[a] + 0.95 * running_reward[a]
                episode_rewards[a] = 0.0
                running_tending_per_agent[a] = (
                    0.05 * world.tending_events_per_agent[a]
                    + 0.95 * running_tending_per_agent[a]
                )
                running_tending_per_garden[a] = (
                    0.05 * world.tending_events_per_garden[a]
                    + 0.95 * running_tending_per_garden[a]
                )
            running_tending = 0.05 * world.tending_events + 0.95 * running_tending

            if episode_count % log_interval_episodes == 0:
                elapsed = time.time() - start_time
                rewards_str = ' '.join(
                    f'{a}={running_reward[a]:5.1f}' for a in AGENT_CHARS
                )
                by_str = ' '.join(
                    f'{a}={running_tending_per_agent[a]:4.1f}'
                    for a in AGENT_CHARS
                )
                for_str = ' '.join(
                    f'{a}={running_tending_per_garden[a]:4.1f}'
                    for a in AGENT_CHARS
                )
                print(
                    f'Ep {episode_count:4d} | '
                    f'steps {total_steps_collected:6d} | '
                    f't {elapsed:4.0f}s | '
                    f'total {running_tending:5.2f} | '
                    f'by: {by_str} | '
                    f'for: {for_str} | '
                    f'rew: {rewards_str}'
                )

            # Advance to next episode
            episode_count += 1
            steps_in_current_episode = 0
            if event_logger:
                event_logger.current_episode = episode_count

            obs = world.reset()

        # --- PPO update when buffer is full ----------------------------------
        # Each agent's buffer fills at the same rate, so they all hit n_steps
        # together. We check the first agent and train all if it's full.
        if rollout_step['A'] >= n_steps:
            for a in AGENT_CHARS:
                # Compute returns and advantage with the value of the next
                # observation (bootstrap). SB3 expects a tensor.
                with torch.no_grad():
                    obs_t = torch.as_tensor(
                        obs[a].reshape(1, -1), device=models[a].device
                    )
                    last_values = models[a].policy.predict_values(obs_t)
                models[a].rollout_buffer.compute_returns_and_advantage(
                    last_values=last_values,
                    dones=np.array([done]),
                )
                # Run PPO update
                models[a].train()
                # Reset for next rollout
                models[a].rollout_buffer.reset()
                rollout_step[a] = 0

    # --- Save trained policies -----------------------------------------------
    import os
    for a in AGENT_CHARS:
        save_path = save_path_template.format(agent=a)
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        models[a].save(save_path)
        print(f'Saved policy for agent {a} to {save_path}')

    # Close event logger files cleanly
    if event_logger is not None:
        event_logger.close()

    # Return final metrics so sweep runners can record them
    return {
        'shared_alpha': shared_alpha,
        'use_shaping': use_shaping,
        'final_running_reward': dict(running_reward),
        'final_running_tending_total': running_tending,
        'final_running_tending_per_agent': dict(running_tending_per_agent),
        'final_running_tending_per_garden': dict(running_tending_per_garden),
        'total_episodes': episode_count,
        'total_steps': total_steps_collected,
    }


# ==============================================================================
# Evaluation
# ==============================================================================

def evaluate(n_episodes: int = 5,
             load_path_template: str = 'sb3_policy_{agent}.zip',
             shared_alpha: float = 0.0):
    """Load trained policies and run deterministic evaluation episodes."""
    models = {
        a: PPO.load(load_path_template.format(agent=a))
        for a in AGENT_CHARS
    }
    world = World(shared_alpha=shared_alpha)

    for ep in range(1, n_episodes + 1):
        obs = world.reset()
        total_reward = 0.0

        while True:
            actions = {}
            for a in AGENT_CHARS:
                action, _ = models[a].predict(obs[a], deterministic=True)
                actions[a] = int(action)

            obs, rewards, done = world.step(actions)
            total_reward += sum(rewards.values())

            if done:
                break

        print(f'Eval episode {ep}: total reward {total_reward:.2f}, '
              f'tending events {world.tending_events}')


# ==============================================================================
# Alpha Sweep: train one set of policies per shared_alpha value
# ==============================================================================

def sweep(
    alphas: Optional[list[float]] = None,
    total_timesteps: int = 80_000,
    n_steps: int = 2048,
    log_interval_episodes: int = 20,
    seed: int = 42,
    output_dir: str = 'sweep_results',
    use_shaping: bool = True,
    log_events: bool = True,
):
    """
    Train independent populations of agents at each shared_alpha value.

    Each alpha gets a fresh, randomly-initialized set of four PPO agents
    (no warm-starting between alphas — this isolates the effect of the
    reward function from any path dependence).

    Outputs:
        {output_dir}/alpha_{NN}/policy_{A,B,C,D}.zip   per-alpha policies
        {output_dir}/sweep_metrics.csv                 summary metrics

    Args:
        alphas: list of shared_alpha values to sweep over. Default is
            [0.0, 0.1, 0.2, ..., 1.0] (11 points, ~10 min each).
        total_timesteps: per-alpha training budget. 80k is enough for
            convergence on the selfish baseline; you may want more for
            high-alpha runs where the credit-assignment problem is harder.
        n_steps: PPO rollout length per agent.
        log_interval_episodes: log frequency within each alpha run.
        seed: RNG seed. Same seed across alphas means the only varying
            factor is the reward function — critical for clean comparisons.
        output_dir: directory to write policies and metrics into.
    """
    import csv
    import os

    if alphas is None:
        alphas = [i / 10.0 for i in range(11)]  # 0.0, 0.1, ..., 1.0
        #alphas = [0.1*(i / 10.0) for i in range(11)]  # 0.00, 0.01, ..., 0.1


    os.makedirs(output_dir, exist_ok=True)

    sweep_start = time.time()
    all_results = []

    for i, alpha in enumerate(alphas):
        print(f'\n{"="*70}')
        print(f'Sweep run {i+1}/{len(alphas)}: shared_alpha = {alpha:.2f}')
        print(f'{"="*70}')

        # Per-alpha subdirectory for the policy files (and event logs if enabled)
        alpha_dir = os.path.join(output_dir, f'alpha_{round(alpha*100):03d}')
        os.makedirs(alpha_dir, exist_ok=True)
        save_template = os.path.join(alpha_dir, 'policy_{agent}.zip')

        result = train(
            total_timesteps=total_timesteps,
            n_steps=n_steps,
            log_interval_episodes=log_interval_episodes,
            save_path_template=save_template,
            seed=seed,
            shared_alpha=alpha,
            use_shaping=use_shaping,
            event_log_dir=alpha_dir if log_events else None,
            run_id=f'alpha_{round(alpha*100):03d}',
        )
        all_results.append(result)

        elapsed = time.time() - sweep_start
        print(f'\nCompleted alpha={alpha:.2f}. '
              f'Total sweep time so far: {elapsed/60:.1f} min')

    # Write CSV summary
    csv_path = os.path.join(output_dir, 'sweep_metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'shared_alpha',
            'use_shaping',
            'total_episodes',
            'tending_total_avg',
            *(f'reward_{a}' for a in AGENT_CHARS),
            *(f'tending_by_{a}' for a in AGENT_CHARS),
            *(f'tending_for_{a}' for a in AGENT_CHARS),
        ])
        for r in all_results:
            writer.writerow([
                r['shared_alpha'],
                r['use_shaping'],
                r['total_episodes'],
                f'{r["final_running_tending_total"]:.3f}',
                *(f'{r["final_running_reward"][a]:.3f}' for a in AGENT_CHARS),
                *(f'{r["final_running_tending_per_agent"][a]:.3f}'
                  for a in AGENT_CHARS),
                *(f'{r["final_running_tending_per_garden"][a]:.3f}'
                  for a in AGENT_CHARS),
            ])

    total_elapsed = time.time() - sweep_start
    print(f'\n{"="*70}')
    print(f'Sweep complete. {len(alphas)} runs in {total_elapsed/60:.1f} min.')
    print(f'Policies saved under {output_dir}/alpha_*/')
    print(f'Summary metrics in {csv_path}')
    print(f'{"="*70}')


# ==============================================================================
# Entry point
# ==============================================================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'sweep', 'evaluate'],
                        default='sweep',
                        help='train: single run; sweep: alpha sweep; '
                             'evaluate: run saved policies')
    parser.add_argument('--alpha', type=float, default=0.0,
                        help='shared_alpha value (train/evaluate mode)')
    parser.add_argument('--timesteps', type=int, default=500_000,
                        help='training steps per run')
    parser.add_argument('--output-dir', default='sweep_results',
                        help='output directory (sweep mode)')
    parser.add_argument('--no-shaping', action='store_true',
                        help='disable distance-based shaping reward; '
                             'agents learn only from tending events')
    parser.add_argument('--no-event-log', action='store_true',
                        help='disable per-event CSV logging (smaller output, '
                             'but loses raw event data for analysis)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    use_shaping = not args.no_shaping
    log_events = not args.no_event_log

    if args.mode == 'train':
        train(
            total_timesteps=args.timesteps,
            shared_alpha=args.alpha,
            seed=args.seed,
            use_shaping=use_shaping,
            event_log_dir=args.output_dir if log_events else None,
            run_id=f'alpha_{int(args.alpha*100):03d}',
        )
    elif args.mode == 'sweep':
        sweep(
            #total_timesteps=args.timesteps,
            #output_dir=args.output_dir,
            #seed=args.seed,
            #use_shaping=use_shaping,
            #log_events=log_events,
            total_timesteps=1_000_000,
            output_dir=args.output_dir,
            seed=random.randint(1,100000),
            use_shaping=True,
            log_events=log_events,
        )
    else:
        evaluate(shared_alpha=args.alpha)
