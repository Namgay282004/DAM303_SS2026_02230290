"""
DAM303 Deep Reinforcement Learning — Assignment 2
Part B2: Entropy Regularisation Analysis on LunarLander-v3
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import gymnasium as gym
from torch.distributions import Categorical

# Share the A2C network from B1
sys.path.insert(0, os.path.dirname(__file__))
from a2c_nstep import ActorCriticNetwork, compute_nstep_returns

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ASSIGN_ROOT = os.path.dirname(_SCRIPT_DIR)  # one level up from part_b/
PLOTS_DIR = os.path.join(_ASSIGN_ROOT, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def smooth(values, window=20):
    return np.convolve(values, np.ones(window) / window, mode="same")


def train_a2c_entropy(
    env_name: str = "LunarLander-v3",
    n_episodes: int = 800,
    gamma: float = 0.99,
    lr: float = 3e-4,
    n_steps: int = 5,          # best N from B1
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
) -> tuple:
    """
    Train A2C and track per-episode mean entropy.

    Returns
    -------
    episode_rewards : list of float
    episode_entropies : list of float  (mean H per episode)
    """
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    model = ActorCriticNetwork(state_dim, action_dim)
    optimiser = optim.Adam(model.parameters(), lr=lr)

    episode_rewards, episode_entropies = [], []
    print(f"\n=== B2: A2C entropy_coef={entropy_coef} on {env_name} ===")

    for ep in range(1, n_episodes + 1):
        state, _ = env.reset(seed=SEED + ep)
        log_probs, rewards, values, entropies = [], [], [], []

        done = False
        while not done:
            state_t = torch.FloatTensor(state).unsqueeze(0)
            probs, value = model(state_t)
            dist = Categorical(probs)
            action = dist.sample()

            log_probs.append(dist.log_prob(action))
            values.append(value.squeeze())
            entropies.append(dist.entropy())

            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            rewards.append(reward)
            state = next_state

        episode_rewards.append(sum(rewards))
        episode_entropies.append(torch.stack(entropies).mean().item())

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            _, last_val = model(state_t)
            terminal_value = 0.0 if done else last_val.item()

        values_np = [v.item() for v in values]
        returns = compute_nstep_returns(rewards, values_np, gamma, n_steps, terminal_value)
        returns_t = torch.FloatTensor(returns)
        values_t = torch.stack(values)
        log_probs_t = torch.stack(log_probs)
        entropy_t = torch.stack(entropies)

        advantages = returns_t - values_t.detach()

        actor_loss = -(log_probs_t * advantages).mean()
        critic_loss = value_coef * nn.functional.mse_loss(values_t, returns_t)
        entropy_loss = -entropy_coef * entropy_t.mean()
        total_loss = actor_loss + critic_loss + entropy_loss

        optimiser.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimiser.step()

        if ep % 100 == 0:
            avg_r = np.mean(episode_rewards[-100:])
            avg_h = np.mean(episode_entropies[-100:])
            print(f"  Episode {ep:4d} | Avg reward: {avg_r:.1f} | Avg entropy: {avg_h:.4f}")

    env.close()
    last100_avg = np.mean(episode_rewards[-100:])
    last50_entropy = np.mean(episode_entropies[-50:])
    print(f"\nentropy_coef={entropy_coef}: Last-100 reward={last100_avg:.2f}, Last-50 entropy={last50_entropy:.4f}")
    return episode_rewards, episode_entropies


def plot_entropy_analysis(results: dict):
    """
    results: {coef_str: (rewards, entropies)}
    Plot reward curves and entropy curves side-by-side.
    """
    colours = {"c=0.00": "steelblue", "c=0.01": "darkorange", "c=0.05": "forestgreen"}

    fig, axes = plt.subplots(2, 1, figsize=(11, 10))

    # Reward curves
    ax_r = axes[0]
    for label, (rewards, _) in results.items():
        eps = np.arange(1, len(rewards) + 1)
        ax_r.plot(eps, rewards, alpha=0.15, color=colours[label])
        ax_r.plot(eps, smooth(rewards), color=colours[label], linewidth=2, label=label)
    ax_r.axhline(200, color="red", linestyle="--", linewidth=1.2, label="Solve (200)")
    ax_r.set_title("B2: A2C Episode Reward — Entropy Coefficient Comparison", fontsize=12, fontweight="bold")
    ax_r.set_xlabel("Episode")
    ax_r.set_ylabel("Total Reward")
    ax_r.legend()
    ax_r.grid(True, alpha=0.3)

    # Entropy curves
    ax_h = axes[1]
    for label, (_, entropies) in results.items():
        eps = np.arange(1, len(entropies) + 1)
        ax_h.plot(eps, entropies, alpha=0.2, color=colours[label])
        ax_h.plot(eps, smooth(entropies), color=colours[label], linewidth=2, label=label)
    ax_h.set_title("B2: Mean Policy Entropy per Episode", fontsize=12, fontweight="bold")
    ax_h.set_xlabel("Episode")
    ax_h.set_ylabel("Mean Entropy H(π)")
    ax_h.legend()
    ax_h.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "B2_entropy_analysis.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def main():
    entropy_coefs = [0.0, 0.01, 0.05]
    results = {}

    for coef in entropy_coefs:
        rewards, entropies = train_a2c_entropy(entropy_coef=coef, n_episodes=800)
        results[f"c={coef:.2f}"] = (rewards, entropies)

    plot_entropy_analysis(results)

    # Summary table
    print("\n=== B2 Summary Table ===")
    print(f"{'c_entropy':>12} | {'Last-50 Entropy':>16} | {'Last-100 Reward':>16}")
    print("-" * 52)
    for label, (rewards, entropies) in results.items():
        last50_h = np.mean(entropies[-50:])
        last100_r = np.mean(rewards[-100:])
        print(f"{label:>12} | {last50_h:>16.4f} | {last100_r:>16.2f}")

    print("\nPart B2 complete.")


if __name__ == "__main__":
    main()
