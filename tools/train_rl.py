#!/usr/bin/env python3
"""PPO training loop for the RL-augmented agent.

Trains ThresholdNet (actor) and ValueNet (critic) using PPO with K-step
local returns. Each decision is evaluated on the REWARD_WINDOW turns
immediately following it — not the whole-game outcome — so early-game
decisions aren't penalised for mid-game collapse and vice versa.

Usage:
    python tools/train_rl.py
    python tools/train_rl.py --episodes 500 --opponent old_top_agent.py
    python tools/train_rl.py --episodes 200 --lr 3e-4 --save-every 25
"""
import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path

logging.disable(logging.INFO)

import torch
import torch.nn.functional as F
import torch.optim as optim

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from kaggle_environments import make

from failed_ml_rl.rl.features import CANDIDATE_DIM, GLOBAL_DIM
from failed_ml_rl.rl.model import MAX_CANDIDATES, save_critic, save_model
from failed_ml_rl.rl.trajectory import Trajectory, per_turn_reward

LOG_PATH = ROOT / "rl" / "training_log.jsonl"

PLAYER_ID             = 0
DEFAULT_OPPONENT      = "old_top_agent.py"
DEFAULT_EPISODES      = 300
DEFAULT_LR            = 3e-4
DEFAULT_GAMMA         = 0.99
DEFAULT_SAVE_EVERY    = 50
MAX_GRAD_NORM         = 0.5
BATCH_EPISODES        = 10
ACTOR_EPOCHS          = 4
CRITIC_EPOCHS         = 10
CLIP_EPS              = 0.2
VALUE_COEF            = 0.5
ENTROPY_WEIGHT        = 0.05
REWARD_WINDOW         = 15     # turns of lookahead for each decision's local return
REWARD_SCALE          = 10.0   # divides all rewards to keep value targets in a tractable range


def _load_agent(path):
    spec = importlib.util.spec_from_file_location("_opp", str(path))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.agent


def _fill_trajectory(trajectory, steps):
    """Record per-turn rewards. Returns outcome (+1/0/-1)."""
    for t in range(len(steps) - 1):
        prev_obs = steps[t][PLAYER_ID].observation
        curr_obs = steps[t + 1][PLAYER_ID].observation
        trajectory.record_reward(per_turn_reward(prev_obs, curr_obs, player_id=PLAYER_ID) / REWARD_SCALE)
    return float(steps[-1][PLAYER_ID].reward or 0.0)


def _ppo_update(actor, critic, actor_opt, critic_opt, batch,
                gamma, window, actor_epochs, critic_epochs,
                clip_eps, value_coef, entropy_weight):
    """Flatten batch trajectories, compute K-step local returns, run separate actor/critic loops.

    Returns a metrics dict (empty if the batch had no RL decisions).
    """
    all_gf, all_cf_padded, all_n, all_old_lp, all_action = [], [], [], [], []
    all_adv, all_vt = [], []
    all_rewards = []

    for traj in batch:
        if len(traj) == 0:
            continue
        all_rewards.extend(traj.rewards)
        gf_t = torch.stack(traj.gf_list)
        with torch.no_grad():
            values = critic(gf_t).tolist()
        advantages, value_targets = traj.compute_local_returns(values, gamma, window)
        all_gf.extend(traj.gf_list)
        all_cf_padded.extend(traj.cf_padded_list)
        all_n.extend(traj.n_cands_list)
        all_old_lp.extend(traj.log_probs)
        all_action.extend(traj.actions)
        all_adv.extend(advantages)
        all_vt.extend(value_targets)

    if not all_gf:
        return {}

    gf_b      = torch.stack(all_gf)         # (B, 14)
    cf_b      = torch.stack(all_cf_padded)  # (B, 5, 15)
    old_lp_b  = torch.stack(all_old_lp).detach()
    action_b  = torch.tensor(all_action, dtype=torch.long)
    adv_b     = torch.tensor(all_adv,    dtype=torch.float32)
    vt_b      = torch.tensor(all_vt,     dtype=torch.float32)
    reward_b  = torch.tensor(all_rewards, dtype=torch.float32) if all_rewards else torch.tensor([], dtype=torch.float32)

    adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

    B = gf_b.shape[0]

    # Per-sample masks: (B, MAX_CANDIDATES+1) — -inf for invalid slots
    masks = torch.full((B, MAX_CANDIDATES + 1), float('-inf'))
    masks[:, 0] = 0.0                        # wait always valid
    for i, n in enumerate(all_n):
        masks[i, 1:n + 1] = 0.0

    # actor loop
    for _ in range(actor_epochs):
        # Batch-score all candidate slots: reshape to (B*5, 29) then back to (B, 5)
        gf_exp   = gf_b.unsqueeze(1).expand(-1, MAX_CANDIDATES, -1).reshape(B * MAX_CANDIDATES, GLOBAL_DIM)
        cf_flat  = cf_b.reshape(B * MAX_CANDIDATES, CANDIDATE_DIM)
        scores   = actor.net(torch.cat([gf_exp, cf_flat], dim=-1)).squeeze(-1).reshape(B, MAX_CANDIDATES)

        wait_col = actor.wait_logit.expand(B, 1)
        logits   = torch.cat([wait_col, scores], dim=1) + masks   # (B, 6)
        dist     = torch.distributions.Categorical(logits=logits)
        new_lp   = dist.log_prob(action_b)
        entropy  = dist.entropy()
        ratio    = torch.exp(new_lp - old_lp_b)
        clipped  = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
        pol_loss = -torch.min(ratio * adv_b, clipped * adv_b).mean()
        actor_opt.zero_grad()
        (pol_loss - entropy_weight * entropy.mean()).backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), MAX_GRAD_NORM)
        actor_opt.step()

    # critic loop — more iterations to converge against high-variance targets
    for _ in range(critic_epochs):
        val_pred = critic(gf_b)
        val_loss = F.mse_loss(val_pred, vt_b)
        critic_opt.zero_grad()
        (value_coef * val_loss).backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), MAX_GRAD_NORM)
        critic_opt.step()

    wait_count = sum(1 for action in all_action if action == 0)
    rank_counts = {
        rank: sum(1 for action in all_action if action == rank)
        for rank in range(1, MAX_CANDIDATES + 1)
    }
    rank3plus_count = sum(
        count for rank, count in rank_counts.items()
        if rank >= 3
    )

    def _rate(count):
        return float(count / B) if B else 0.0

    def _std(tensor):
        return float(tensor.std(unbiased=False)) if tensor.numel() else 0.0

    return {
        "policy_loss":    pol_loss.item(),
        "value_loss":     val_loss.item(),
        "entropy":        entropy.mean().item(),
        "mean_advantage": float(adv_b.mean()),
        "mean_value":     float(vt_b.mean()),
        "n_samples":      len(all_gf),
        "avg_candidates":  float(sum(all_n) / len(all_n)),
        "skipped_rate":    _rate(wait_count),
        "wait_rate":       _rate(wait_count),
        "fire_rate":       _rate(B - wait_count),
        "rank1_rate":      _rate(rank_counts[1]),
        "rank2_rate":      _rate(rank_counts[2]),
        "rank3_rate":      _rate(rank_counts[3]),
        "rank4_rate":      _rate(rank_counts[4]),
        "rank5_rate":      _rate(rank_counts[5]),
        "rank3plus_rate":  _rate(rank3plus_count),
        "reward_mean":     float(reward_b.mean()) if reward_b.numel() else 0.0,
        "reward_std":      _std(reward_b),
        "reward_min":      float(reward_b.min()) if reward_b.numel() else 0.0,
        "reward_max":      float(reward_b.max()) if reward_b.numel() else 0.0,
        "value_target_mean": float(vt_b.mean()),
        "value_target_std":  _std(vt_b),
        "value_target_min":  float(vt_b.min()),
        "value_target_max":  float(vt_b.max()),
    }


def _append_log(record: dict):
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def train(episodes, opponent_path, lr, gamma, save_every, start_episode=1):
    spec    = importlib.util.spec_from_file_location("rl_model", str(ROOT / "rl_model.py"))
    rl_mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl_mod)

    actor   = rl_mod._rl_model
    critic  = rl_mod._rl_critic
    actor.train()
    critic.train()
    actor_opt  = optim.Adam(actor.parameters(),  lr=lr)
    critic_opt = optim.Adam(critic.parameters(), lr=lr * 3)

    opponent = _load_agent(ROOT / opponent_path)

    end_episode = start_episode + episodes - 1
    print(f"Training PPO: episodes {start_episode}-{end_episode}  opponent={opponent_path}")
    print(f"  lr={lr}  gamma={gamma}  batch={BATCH_EPISODES}  actor_epochs={ACTOR_EPOCHS}  critic_epochs={CRITIC_EPOCHS}")
    print(f"  clip={CLIP_EPS}  reward_window={REWARD_WINDOW}  reward_scale={REWARD_SCALE}")
    print(f"  actor params: {sum(p.numel() for p in actor.parameters())}")
    print(f"  critic params: {sum(p.numel() for p in critic.parameters())}")
    print()

    wins = losses = draws = 0
    batch_buffer = []

    for ep in range(start_episode, end_episode + 1):
        trajectory = Trajectory()
        rl_mod.reset_episode()
        rl_mod.set_training_mode(trajectory, training=True)

        env = make("orbit_wars", configuration={"seed": ep})
        env.run([rl_mod.agent, opponent])

        terminal    = _fill_trajectory(trajectory, env.steps)
        n_decisions = len(trajectory)
        game_len    = len(env.steps) - 1

        if terminal > 0:   wins   += 1
        elif terminal < 0: losses += 1
        else:              draws  += 1

        batch_buffer.append(trajectory)
        local_ep = ep - start_episode + 1

        ep_log = {
            "ep":          ep,
            "outcome":     1 if terminal > 0 else (-1 if terminal < 0 else 0),
            "n_decisions": n_decisions,
            "game_len":    game_len,
        }

        if local_ep % BATCH_EPISODES == 0 or local_ep == episodes:
            metrics = _ppo_update(
                actor, critic, actor_opt, critic_opt, batch_buffer,
                gamma, REWARD_WINDOW, ACTOR_EPOCHS, CRITIC_EPOCHS,
                CLIP_EPS, VALUE_COEF, ENTROPY_WEIGHT,
            )
            batch_buffer = []
            ep_log.update(metrics)

        _append_log(ep_log)

        if local_ep % 10 == 0:
            outcome = "W" if terminal > 0 else ("L" if terminal < 0 else "D")
            pol = ep_log.get("policy_loss", float("nan"))
            val = ep_log.get("value_loss",  float("nan"))
            action_note = ""
            if "skipped_rate" in ep_log:
                action_note = (
                    f"  skip={100 * ep_log['skipped_rate']:4.1f}%"
                    f"  r1={100 * ep_log['rank1_rate']:4.1f}%"
                    f"  r2={100 * ep_log['rank2_rate']:4.1f}%"
                    f"  r3+={100 * ep_log['rank3plus_rate']:4.1f}%"
                )
            print(f"  ep={ep:4d}  {outcome}  t={game_len:3d}  dec={n_decisions:3d}"
                  f"  pol={pol:+.4f}  val={val:.4f}{action_note}")

        if local_ep % save_every == 0:
            save_model(actor)
            save_critic(critic)
            wr = 100 * wins / local_ep
            print(f"  [ep {ep}] saved  W/L/D={wins}/{losses}/{draws}  win%={wr:.1f}%")

    save_model(actor)
    save_critic(critic)
    wr = 100 * wins / episodes if episodes else 0
    print(f"\nDone. episodes {start_episode}-{end_episode}"
          f"  W/L/D={wins}/{losses}/{draws}  win%={wr:.1f}%")
    print(f"Weights saved → rl/weights.pt, rl/critic_weights.pt")


def main():
    p = argparse.ArgumentParser(description="PPO training for RL agent")
    p.add_argument("--episodes",      type=int,   default=DEFAULT_EPISODES)
    p.add_argument("--opponent",      default=DEFAULT_OPPONENT)
    p.add_argument("--lr",            type=float, default=DEFAULT_LR)
    p.add_argument("--gamma",         type=float, default=DEFAULT_GAMMA)
    p.add_argument("--save-every",    type=int,   default=DEFAULT_SAVE_EVERY)
    p.add_argument("--start-episode", type=int,   default=1,
                   help="Seed offset for continuing a previous run (default: 1)")
    args = p.parse_args()

    train(
        episodes=args.episodes,
        opponent_path=args.opponent,
        lr=args.lr,
        gamma=args.gamma,
        save_every=args.save_every,
        start_episode=args.start_episode,
    )


if __name__ == "__main__":
    main()
