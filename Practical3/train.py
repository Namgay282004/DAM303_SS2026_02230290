"""
train.py
Task 4 & 5 — DAM303 Practical 3: Policy Network with PyTorch

Main training script. Runs the REINFORCE algorithm on CartPole-v1 for
500 episodes, logs progress, plots the learning curve, and runs all
three experiments required by Task 5.

Usage
-----
    python train.py

Output files
------------
    cartpole_reinforce.png    — default run reward curve
    experiment_A_baseline.png — Experiment A: baseline vs no baseline
    experiment_B_gamma.png    — Experiment B: gamma sweep
    experiment_C_lr.png       — Experiment C: learning rate sweep
"""

import torch
import torch.optim as optim
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from policy_network import PolicyNetwork
from reinforce import compute_returns, normalise_returns, reinforce_update


# ===========================================================================
# Helper: run one complete training session
# ===========================================================================

def run_training(n_episodes: int = 500,
                 gamma: float = 0.99,
                 lr: float = 0.001,
                 use_baseline: bool = True,
                 seed: int = 42,
                 verbose: bool = True) -> list:
    """
    Train a PolicyNetwork with REINFORCE for n_episodes on CartPole-v1.

    Parameters
    ----------
    n_episodes   : number of training episodes
    gamma        : discount factor
    lr           : Adam learning rate
    use_baseline : whether to normalise returns before the update
    seed         : random seed for reproducibility
    verbose      : print progress every 50 episodes

    Returns
    -------
    list of float — total episode reward for each episode
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = gym.make("CartPole-v1")
    policy = PolicyNetwork(state_dim=4, action_dim=2, hidden_dim=64)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    all_rewards = []

    for ep in range(n_episodes):
        state, _ = env.reset()   # gymnasium returns (obs, info)
        log_probs = []           # reset per-episode storage
        rewards = []

        # ── Collect one full episode ─────────────────────────────────────
        done = False
        while not done:
            action, log_prob = policy.select_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated   # handle both Gymnasium flags
            log_probs.append(log_prob)
            rewards.append(reward)

        # ── Compute discounted returns ────────────────────────────────────
        returns = compute_returns(rewards, gamma=gamma)
        if use_baseline:
            returns = normalise_returns(returns)

        # ── One REINFORCE gradient update ─────────────────────────────────
        loss = reinforce_update(log_probs, returns, optimizer)

        # ── Logging ──────────────────────────────────────────────────────
        ep_reward = sum(rewards)
        all_rewards.append(ep_reward)

        if verbose and (ep + 1) % 50 == 0:
            avg = np.mean(all_rewards[-50:])
            print(f"Episode {ep+1:4d} | Reward: {ep_reward:6.1f} | "
                  f"Avg(50): {avg:6.1f} | Loss: {loss:.4f}")

    env.close()
    return all_rewards


# ===========================================================================
# Helper: smooth a reward curve with a moving average
# ===========================================================================

def moving_average(rewards: list, window: int = 20):
    """Return (x_indices, smoothed_values) for plotting."""
    smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
    x = np.arange(window - 1, len(rewards))
    return x, smoothed


# ===========================================================================
# Task 4 — Default training run
# ===========================================================================

print("=" * 65)
print(" DEFAULT RUN  |  gamma=0.99  lr=0.001  baseline=True  ep=500")
print("=" * 65)

# --- Configuration ---
N_EPISODES    = 500
GAMMA         = 0.99
LEARNING_RATE = 0.001
USE_BASELINE  = True

rewards_default = run_training(
    n_episodes=N_EPISODES,
    gamma=GAMMA,
    lr=LEARNING_RATE,
    use_baseline=USE_BASELINE,
    seed=42,
)

# --- Plot reward curve ---
window = 20
x_sm, smoothed = moving_average(rewards_default, window)

plt.figure(figsize=(10, 5))
plt.plot(rewards_default, alpha=0.3, color="steelblue", label="Episode reward")
plt.plot(x_sm, smoothed, color="steelblue", lw=2,
         label=f"{window}-ep moving average")
plt.axhline(y=475, color="black", linestyle="--", label="Solved threshold (475)")
plt.xlabel("Episode")
plt.ylabel("Total reward")
plt.title("REINFORCE on CartPole-v1 (default settings)")
plt.legend()
plt.tight_layout()
plt.savefig("cartpole_reinforce.png", dpi=150)
plt.close()
print("Done. Saved cartpole_reinforce.png\n")


# ===========================================================================
# Task 5 — Experiments
# ===========================================================================

# ---------------------------------------------------------------------------
# Experiment A — Effect of return normalisation (baseline)
# ---------------------------------------------------------------------------
print("=" * 65)
print(" EXPERIMENT A  |  Baseline ON vs OFF")
print("=" * 65)

print("[A] with baseline (USE_BASELINE=True)")
r_on  = run_training(use_baseline=True,  seed=0)

print("[A] without baseline (USE_BASELINE=False)")
r_off = run_training(use_baseline=False, seed=0)

plt.figure(figsize=(10, 5))
for rewards, col, lbl in [
    (r_on,  "steelblue", "With baseline (normalised returns)"),
    (r_off, "tomato",    "No baseline (raw returns)"),
]:
    x, sm = moving_average(rewards)
    plt.plot(rewards, alpha=0.2, color=col)
    plt.plot(x, sm, color=col, lw=2, label=lbl)

plt.axhline(y=475, color="black", linestyle="--", label="Solved (475)")
plt.xlabel("Episode")
plt.ylabel("Total reward")
plt.title("Experiment A — Effect of Return Normalisation (Baseline)")
plt.legend()
plt.tight_layout()
plt.savefig("experiment_A_baseline.png", dpi=150)
plt.close()
print("Saved experiment_A_baseline.png\n")

# ---------------------------------------------------------------------------
# Experiment B — Effect of discount factor gamma
# ---------------------------------------------------------------------------
print("=" * 65)
print(" EXPERIMENT B  |  gamma in {0.99, 0.90, 0.50}")
print("=" * 65)

gammas  = [0.99, 0.90, 0.50]
colors  = ["steelblue", "darkorange", "tomato"]
r_gamma = {}

for g in gammas:
    print(f"[B] gamma={g}")
    r_gamma[g] = run_training(gamma=g, seed=1, verbose=False)
    avg_last50 = np.mean(r_gamma[g][-50:])
    print(f"    Avg last-50 reward: {avg_last50:.1f}")

plt.figure(figsize=(10, 5))
for g, col in zip(gammas, colors):
    x, sm = moving_average(r_gamma[g])
    plt.plot(r_gamma[g], alpha=0.15, color=col)
    plt.plot(x, sm, color=col, lw=2, label=f"gamma={g}")

plt.axhline(y=475, color="black", linestyle="--", label="Solved (475)")
plt.xlabel("Episode")
plt.ylabel("Total reward")
plt.title("Experiment B — Effect of Discount Factor γ")
plt.legend()
plt.tight_layout()
plt.savefig("experiment_B_gamma.png", dpi=150)
plt.close()
print("Saved experiment_B_gamma.png\n")

# ---------------------------------------------------------------------------
# Experiment C — Effect of learning rate
# ---------------------------------------------------------------------------
print("=" * 65)
print(" EXPERIMENT C  |  lr in {0.001, 0.01, 0.0001}")
print("=" * 65)

lrs      = [0.001, 0.01, 0.0001]
lr_lbls  = ["lr=0.001 (default)", "lr=0.01  (10× larger)", "lr=0.0001 (10× smaller)"]
colors_c = ["steelblue", "darkorange", "tomato"]
r_lr     = {}

for lr in lrs:
    print(f"[C] lr={lr}")
    r_lr[lr] = run_training(lr=lr, seed=2, verbose=False)
    avg_last50 = np.mean(r_lr[lr][-50:])
    print(f"    Avg last-50 reward: {avg_last50:.1f}")

plt.figure(figsize=(10, 5))
for lr, lbl, col in zip(lrs, lr_lbls, colors_c):
    x, sm = moving_average(r_lr[lr])
    plt.plot(r_lr[lr], alpha=0.15, color=col)
    plt.plot(x, sm, color=col, lw=2, label=lbl)

plt.axhline(y=475, color="black", linestyle="--", label="Solved (475)")
plt.xlabel("Episode")
plt.ylabel("Total reward")
plt.title("Experiment C — Effect of Learning Rate")
plt.legend()
plt.tight_layout()
plt.savefig("experiment_C_lr.png", dpi=150)
plt.close()
print("Saved experiment_C_lr.png\n")

print("All experiments complete.")
