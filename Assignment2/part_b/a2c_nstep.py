"""
DAM303 Deep Reinforcement Learning — Assignment 2
Part B1: Advantage Actor-Critic (A2C) with N-step Returns on LunarLander-v3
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

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ASSIGN_ROOT = os.path.dirname(_SCRIPT_DIR)  # one level up from part_b/
PLOTS_DIR = os.path.join(_ASSIGN_ROOT, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


# ─────────────────────────── Networks ──────────────────────────────────────────

class ActorCriticNetwork(nn.Module):
    """Shared-trunk actor-critic network for A2C."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(hidden, action_dim)
        self.critic_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        h = self.shared(x)
        logits = self.actor_head(h)
        probs = torch.softmax(logits, dim=-1)
        value = self.critic_head(h).squeeze(-1)
        return probs, value

    def select_action(self, state: np.ndarray):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        probs, value = self(state_t)
        dist = Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action), value.squeeze()


# ─────────────────── N-step Return Computation ─────────────────────────────────

def compute_nstep_returns(
    rewards: list,
    values: list,      # V(s_t) for all t, plus V(s_{T}) for terminal bootstrap
    gamma: float,
    n: int,
    terminal_value: float = 0.0,
) -> list:
    """
    Compute N-step returns for each step in the trajectory.

    G^(n)_t = r_t + gamma*r_{t+1} + ... + gamma^{n-1}*r_{t+n-1}
              + gamma^n * V(s_{t+n})

    If fewer than n steps remain, bootstrap from the terminal value.

    Parameters
    ----------
    rewards        : list of float, length T
    values         : list of float, length T  (critic estimates V(s_t))
    gamma          : discount factor
    n              : number of steps
    terminal_value : V(s_T) — 0 if episode ended, else critic estimate

    Returns
    -------
    returns : list of float, length T
    """
    T = len(rewards)
    returns = []
    for t in range(T):
        G = 0.0
        for k in range(n):
            if t + k < T:
                G += (gamma ** k) * rewards[t + k]
            else:
                break
        # Bootstrap
        bootstrap_idx = t + n
        if bootstrap_idx < T:
            G += (gamma ** n) * values[bootstrap_idx]
        else:
            G += (gamma ** n) * terminal_value
        returns.append(G)
    return returns


def demo_nstep_calculation():
    """
    B1 numerical example: rewards=[−0.3,−0.3,−0.3,−0.3,+10],
    gamma=0.99, V(s_{t+5})=3.0, n=5.
    """
    rewards = [-0.3, -0.3, -0.3, -0.3, 10.0]
    gamma = 0.99
    n = 5
    V_boot = 3.0

    print("\n=== B1: N-step Return Numerical Example (n=5) ===")
    print(f"rewards = {rewards}")
    print(f"gamma = {gamma}, n = {n}, V(s_{{t+5}}) = {V_boot}")
    print()

    for t in range(len(rewards)):
        G = 0.0
        steps_used = []
        for k in range(n):
            if t + k < len(rewards):
                contribution = (gamma ** k) * rewards[t + k]
                steps_used.append(f"γ^{k}·r_{{t+{k}}} = {gamma**k:.6f}·({rewards[t+k]}) = {contribution:.6f}")
                G += contribution
        bootstrap_step = t + n
        if bootstrap_step >= len(rewards):
            boot_contrib = (gamma ** n) * V_boot
            steps_used.append(f"γ^{n}·V(s_{{t+{n}}}) = {gamma**n:.6f}·{V_boot} = {boot_contrib:.6f}")
            G += boot_contrib
        else:
            boot_val = 0.0  # simplified: using 0 for intermediate bootstraps in this demo
            boot_contrib = (gamma ** n) * boot_val
            steps_used.append(f"γ^{n}·V(s_{{t+{n}}}) = {gamma**n:.6f}·{boot_val} = {boot_contrib:.6f}")
            G += boot_contrib

        print(f"t={t}: G^(5)_{t}")
        for s in steps_used:
            print(f"    + {s}")
        print(f"  = {G:.6f}\n")


# ─────────────────────── A2C Training ──────────────────────────────────────────

def train_a2c(
    env_name: str = "LunarLander-v3",
    n_episodes: int = 800,
    gamma: float = 0.99,
    lr: float = 3e-4,
    n_steps: int = 5,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
    label: str = "",
) -> list:
    """
    Full A2C training loop with N-step returns.

    Returns
    -------
    episode_rewards : list of float
    """
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    model = ActorCriticNetwork(state_dim, action_dim)
    optimiser = optim.Adam(model.parameters(), lr=lr)

    episode_rewards = []
    tag = label or f"N={n_steps}"
    print(f"\n=== A2C ({tag}) on {env_name} ===")

    for ep in range(1, n_episodes + 1):
        state, _ = env.reset(seed=SEED + ep)
        log_probs, rewards, values, entropies = [], [], [], []

        done = False
        terminal_value = 0.0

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

        # Bootstrap value for last state if not truly terminal
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            _, last_value = model(state_t)
            terminal_value = 0.0 if done else last_value.item()

        episode_rewards.append(sum(rewards))

        # Compute N-step returns
        values_np = [v.item() for v in values]
        returns = compute_nstep_returns(rewards, values_np, gamma, n_steps, terminal_value)
        returns_t = torch.FloatTensor(returns)
        values_t = torch.stack(values)
        log_probs_t = torch.stack(log_probs)
        entropy_t = torch.stack(entropies)

        # Advantage
        advantages = returns_t - values_t.detach()

        # Losses
        actor_loss = -(log_probs_t * advantages).mean()
        critic_loss = value_coef * nn.functional.mse_loss(values_t, returns_t)
        entropy_loss = -entropy_coef * entropy_t.mean()

        total_loss = actor_loss + critic_loss + entropy_loss
        optimiser.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimiser.step()

        if ep % 100 == 0:
            avg = np.mean(episode_rewards[-100:])
            print(f"  Episode {ep:4d} | Last-100 avg: {avg:.1f}")

    env.close()
    last100 = np.mean(episode_rewards[-100:])
    print(f"\n{tag} Results — Last-100 avg: {last100:.2f}")
    return episode_rewards


# ─────────────────────── Plotting ──────────────────────────────────────────────

def smooth(values, window=20):
    return np.convolve(values, np.ones(window) / window, mode="same")


def plot_nstep_comparison(rewards_dict: dict):
    """Plot reward curves for N=1, 5, 20 on a single figure."""
    fig, ax = plt.subplots(figsize=(11, 6))
    colours = {"N=1": "steelblue", "N=5": "darkorange", "N=20": "forestgreen"}
    for label, rewards in rewards_dict.items():
        eps = np.arange(1, len(rewards) + 1)
        ax.plot(eps, rewards, alpha=0.15, color=colours.get(label, "gray"))
        ax.plot(eps, smooth(rewards), color=colours.get(label, "gray"),
                linewidth=2, label=label)

    ax.axhline(200, color="red", linestyle="--", linewidth=1.2, label="Solve threshold (200)")
    ax.set_title("B1: A2C with N-step Returns on LunarLander-v3", fontsize=13, fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "B1_nstep_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────── Main ──────────────────────────────────────────────────

def main():
    demo_nstep_calculation()

    rewards_dict = {}
    for n in [1, 5, 20]:
        r = train_a2c(n_episodes=800, n_steps=n, label=f"N={n}")
        rewards_dict[f"N={n}"] = r

    plot_nstep_comparison(rewards_dict)

    # Summary
    print("\n=== B1 Summary ===")
    for label, rewards in rewards_dict.items():
        avg = np.mean(rewards[-100:])
        std = np.std(rewards[-100:])
        print(f"  {label}: Last-100 avg = {avg:.1f}, std = {std:.1f}")

    print("\nPart B1 complete. Plots saved.")


if __name__ == "__main__":
    main()
