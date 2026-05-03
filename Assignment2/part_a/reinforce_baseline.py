"""
DAM303 Deep Reinforcement Learning — Assignment 2
Part A: REINFORCE and REINFORCE with Baseline on MountainCar-v0
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import gymnasium as gym
from torch.distributions import Categorical

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ─── Directories ──────────────────────────────────────────────────────────────
# Resolve plots/ relative to the assignment root (parent of part_a/)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ASSIGN_ROOT = os.path.dirname(_SCRIPT_DIR)   # one level up from part_a/
PLOTS_DIR = os.path.join(_ASSIGN_ROOT, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


# ─────────────────────────── Networks ──────────────────────────────────────────

class PolicyNetwork(nn.Module):
    """2-layer policy network: 64 hidden units, ReLU, Softmax output."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=-1)

    def select_action(self, state: np.ndarray):
        """Return (action, log_prob)."""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        probs = self(state_t)
        dist = Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)


class BaselineNetwork(nn.Module):
    """Value baseline: 1 hidden layer, 32 units, scalar output."""

    def __init__(self, state_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ─────────────────────── Helpers ───────────────────────────────────────────────

def compute_returns(rewards: list, gamma: float = 0.99) -> list:
    """Compute discounted returns G_t for each step t."""
    G, returns = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return returns


def smooth(values: list, window: int = 20) -> np.ndarray:
    """Rolling average for plotting."""
    out = np.convolve(values, np.ones(window) / window, mode="same")
    return out


# ─────────────────── A1: Vanilla REINFORCE ─────────────────────────────────────

def train_vanilla_reinforce(
    env_name: str = "MountainCar-v0",
    n_episodes: int = 1000,
    gamma: float = 0.99,
    lr: float = 1e-3,
) -> list:
    """Train vanilla REINFORCE (no baseline).

    Returns
    -------
    episode_rewards : list of float
    """
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = PolicyNetwork(state_dim, action_dim)
    optimiser = optim.Adam(policy.parameters(), lr=lr)

    episode_rewards = []
    print("\n=== A1: Vanilla REINFORCE on MountainCar-v0 ===")

    for ep in range(1, n_episodes + 1):
        state, _ = env.reset(seed=SEED + ep)
        log_probs, rewards = [], []

        done = False
        while not done:
            action, log_prob = policy.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            log_probs.append(log_prob)
            rewards.append(reward)
            state = next_state

        episode_rewards.append(sum(rewards))
        returns = compute_returns(rewards, gamma)
        returns_t = torch.FloatTensor(returns)

        # Normalise returns for stable training
        returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        loss = -torch.stack(log_probs) * returns_t
        loss = loss.sum()

        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        if ep % 100 == 0:
            avg = np.mean(episode_rewards[-100:])
            print(f"  Episode {ep:4d} | Last-100 avg reward: {avg:.1f}")

    env.close()
    last100_avg = np.mean(episode_rewards[-100:])
    last100_std = np.std(episode_rewards[-100:])
    print(f"\nA1 Results — Last-100 avg: {last100_avg:.2f}, std: {last100_std:.2f}")
    solved = last100_avg >= -110
    print(f"Solved: {solved}")
    return episode_rewards


# ─────────────────── A2: REINFORCE with Learned Baseline ───────────────────────

def train_reinforce_with_baseline(
    env_name: str = "MountainCar-v0",
    n_episodes: int = 1000,
    gamma: float = 0.99,
    policy_lr: float = 1e-3,
    baseline_lr: float = 1e-3,
) -> tuple:
    """Train REINFORCE with a learned value baseline.

    Returns
    -------
    episode_rewards : list of float
    baseline_losses : list of float
    """
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = PolicyNetwork(state_dim, action_dim)
    baseline = BaselineNetwork(state_dim)
    policy_opt = optim.Adam(policy.parameters(), lr=policy_lr)
    baseline_opt = optim.Adam(baseline.parameters(), lr=baseline_lr)
    mse_loss = nn.MSELoss()

    episode_rewards, baseline_losses = [], []
    print("\n=== A2: REINFORCE with Learned Baseline on MountainCar-v0 ===")

    for ep in range(1, n_episodes + 1):
        state, _ = env.reset(seed=SEED + ep)
        log_probs, rewards, states = [], [], []

        done = False
        while not done:
            action, log_prob = policy.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            log_probs.append(log_prob)
            rewards.append(reward)
            states.append(state)
            state = next_state

        episode_rewards.append(sum(rewards))
        returns = compute_returns(rewards, gamma)
        returns_t = torch.FloatTensor(returns)
        states_t = torch.FloatTensor(np.array(states))

        # Baseline predictions V(s_t)
        values = baseline(states_t)

        # Baseline loss (MSE)
        b_loss = mse_loss(values, returns_t)
        baseline_opt.zero_grad()
        b_loss.backward()
        baseline_opt.step()
        baseline_losses.append(b_loss.item())

        # Advantage = G_t - V(s_t)
        with torch.no_grad():
            advantages = returns_t - baseline(states_t)

        # Policy gradient with advantage
        policy_loss = -(torch.stack(log_probs) * advantages).sum()
        policy_opt.zero_grad()
        policy_loss.backward()
        policy_opt.step()

        if ep % 100 == 0:
            avg = np.mean(episode_rewards[-100:])
            print(f"  Episode {ep:4d} | Last-100 avg reward: {avg:.1f} | Baseline loss: {np.mean(baseline_losses[-100:]):.4f}")

    env.close()
    last100_avg = np.mean(episode_rewards[-100:])
    last100_std = np.std(episode_rewards[-100:])
    first200_std = np.std(episode_rewards[:200])
    print(f"\nA2 Results — Last-100 avg: {last100_avg:.2f}, std: {last100_std:.2f}")
    print(f"First-200 std (for variance comparison): {first200_std:.2f}")
    solved = last100_avg >= -110
    print(f"Solved: {solved}")
    return episode_rewards, baseline_losses


# ─────────────────────── Plotting ──────────────────────────────────────────────

def plot_part_a(vanilla_rewards: list, baseline_rewards: list, baseline_losses: list):
    """Generate all Part A plots."""
    eps = np.arange(1, len(vanilla_rewards) + 1)
    window = 20

    # ── Plot 1: A1 — Vanilla REINFORCE reward curve ────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(eps, vanilla_rewards, alpha=0.3, color="steelblue", label="Episode reward")
    ax.plot(eps, smooth(vanilla_rewards, window), color="steelblue", linewidth=2,
            label=f"Rolling avg ({window} eps)")
    ax.axhline(-110, color="red", linestyle="--", label="Solve threshold (−110)")
    ax.set_title("A1: Vanilla REINFORCE on MountainCar-v0", fontsize=13, fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "A1_vanilla_reinforce.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

    # ── Plot 2: A2 — Reward comparison overlay ─────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(10, 9))
    ax = axes[0]
    eps2 = np.arange(1, len(baseline_rewards) + 1)
    ax.plot(eps, vanilla_rewards, alpha=0.2, color="steelblue")
    ax.plot(eps, smooth(vanilla_rewards, window), color="steelblue", linewidth=2, label="Vanilla REINFORCE")
    ax.plot(eps2, baseline_rewards, alpha=0.2, color="darkorange")
    ax.plot(eps2, smooth(baseline_rewards, window), color="darkorange", linewidth=2, label="REINFORCE + Baseline")
    ax.axhline(-110, color="red", linestyle="--", label="Solve threshold (−110)")
    ax.set_title("A2: Vanilla REINFORCE vs REINFORCE with Learned Baseline", fontsize=12, fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Plot 3: A2 — Baseline loss curve ───────────────────────────────────────
    ax2 = axes[1]
    eps_bl = np.arange(1, len(baseline_losses) + 1)
    ax2.plot(eps_bl, baseline_losses, alpha=0.3, color="green", label="Baseline MSE loss")
    ax2.plot(eps_bl, smooth(baseline_losses, window), color="green", linewidth=2, label=f"Rolling avg ({window} eps)")
    ax2.set_title("A2: Baseline Network Loss (MSE)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("MSE Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "A2_reinforce_baseline.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────── Main ──────────────────────────────────────────────────

def main():
    # A1
    vanilla_rewards = train_vanilla_reinforce(n_episodes=1000)

    # A2
    baseline_rewards, baseline_losses = train_reinforce_with_baseline(n_episodes=1000)

    # Variance comparison (first 200 episodes)
    v_std = np.std(vanilla_rewards[:200])
    b_std = np.std(baseline_rewards[:200])
    print(f"\nVariance comparison (first 200 eps):")
    print(f"  Vanilla REINFORCE std: {v_std:.2f}")
    print(f"  REINFORCE+Baseline std: {b_std:.2f}")
    if v_std > 0:
        print(f"  Variance reduction: {(1 - b_std/v_std)*100:.1f}%")
    else:
        print("  Variance reduction: N/A -- both methods hit the 200-step cap every episode.")
        print("  (Meaningful only once the agent occasionally reaches the goal.)")

    plot_part_a(vanilla_rewards, baseline_rewards, baseline_losses)
    print(f"\nPart A complete. Plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
