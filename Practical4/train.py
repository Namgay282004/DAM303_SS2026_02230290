import torch
import torch.optim as optim
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from networks import ActorNetwork, CriticNetwork
from a2c_agent import compute_a2c_loss

# ── Config ────────────────────────────────────────────────────────────────────
N_EPISODES  = 600
GAMMA       = 0.99
LR_ACTOR    = 0.0003
LR_CRITIC   = 0.001
C_VALUE     = 0.5
C_ENTROPY   = 0.01
HIDDEN_DIM  = 128
MAX_GRAD_NORM = 0.5   # gradient clipping (extension task)

# ── Init ──────────────────────────────────────────────────────────────────────
env    = gym.make('LunarLander-v3')
actor  = ActorNetwork(state_dim=8, action_dim=4, hidden_dim=HIDDEN_DIM)
critic = CriticNetwork(state_dim=8, hidden_dim=HIDDEN_DIM)

opt_actor  = optim.Adam(actor.parameters(),  lr=LR_ACTOR)
opt_critic = optim.Adam(critic.parameters(), lr=LR_CRITIC)

all_rewards = []

# ── Training loop ─────────────────────────────────────────────────────────────
for ep in range(N_EPISODES):
    state, _ = env.reset()
    log_probs, entropies, values, rewards = [], [], [], []
    done = False

    while not done:
        action, log_prob, entropy = actor.select_action(state)
        value = critic(torch.FloatTensor(state))

        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        log_probs.append(log_prob)
        entropies.append(entropy)
        values.append(value)          # keep as tensor — gradients must flow
        rewards.append(reward)

    # ── Update ────────────────────────────────────────────────────────────────
    loss = compute_a2c_loss(log_probs, entropies, values, rewards,
                            GAMMA, C_VALUE, C_ENTROPY)

    opt_actor.zero_grad()
    opt_critic.zero_grad()
    loss.backward()

    # Gradient clipping (extension task — stabilises training)
    torch.nn.utils.clip_grad_norm_(actor.parameters(),  max_norm=MAX_GRAD_NORM)
    torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=MAX_GRAD_NORM)

    opt_actor.step()
    opt_critic.step()

    ep_reward = sum(rewards)
    all_rewards.append(ep_reward)

    if (ep + 1) % 50 == 0:
        avg = np.mean(all_rewards[-50:])
        print(f'Ep {ep+1:4d} | Reward: {ep_reward:8.1f} | Avg(50): {avg:8.1f}')

env.close()

# ── Task 4: Plot ───────────────────────────────────────────────────────────────
window   = 20
smoothed = np.convolve(all_rewards, np.ones(window) / window, mode='valid')

plt.figure(figsize=(10, 5))
plt.plot(all_rewards, alpha=0.25, label='Episode reward')
plt.plot(range(window - 1, N_EPISODES), smoothed, label=f'{window}-ep average')
plt.axhline(y=200, color='black', linestyle='--', label='Solved (200)')
plt.xlabel('Episode')
plt.ylabel('Total reward')
plt.title('A2C on LunarLander-v3')
plt.legend()
plt.tight_layout()
plt.savefig('a2c_lunarlander.png', dpi=150)
plt.show()
print("Saved a2c_lunarlander.png")

# ── Save model ────────────────────────────────────────────────────────────────
torch.save(actor.state_dict(), 'actor_lunarlander.pth')
print('Saved actor_lunarlander.pth')

# ── Save / reload demo (extension task) ───────────────────────────────────────
loaded_actor = ActorNetwork(state_dim=8, action_dim=4, hidden_dim=HIDDEN_DIM)
loaded_actor.load_state_dict(torch.load('actor_lunarlander.pth'))
loaded_actor.eval()
print("Model reload verified successfully.")
