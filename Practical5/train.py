import torch
import torch.optim as optim
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import copy

from c51_network import C51Network
from replay_buffer import ReplayBuffer
from c51_agent import c51_update

N_EPISODES = 400
GAMMA = 0.99
LR = 0.0003
BATCH_SIZE = 64
BUFFER_SIZE = 10000
EPSILON = 1.0
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.01
TARGET_UPDATE = 10
N_ATOMS = 51
V_MIN, V_MAX = -10.0, 10.0
LEARN_START = 200

env = gym.make('CartPole-v1')
network = C51Network(state_dim=4, action_dim=2, n_atoms=N_ATOMS, v_min=V_MIN, v_max=V_MAX)
target_n = copy.deepcopy(network)
target_n.eval()
optimizer = torch.optim.Adam(network.parameters(), lr=LR)
buffer = ReplayBuffer(BUFFER_SIZE)

all_rewards, total_steps = [], 0

for ep in range(N_EPISODES):
    state, _ = env.reset()
    ep_reward = 0
    done = False

    while not done:
        if np.random.rand() < EPSILON:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q = network.get_q_values(torch.FloatTensor(state).unsqueeze(0))
                action = q.argmax(dim=-1).item()

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        buffer.push(state, action, reward, next_state, float(done))
        state = next_state
        ep_reward += reward
        total_steps += 1

        if total_steps >= LEARN_START and len(buffer) >= BATCH_SIZE:
            batch = buffer.sample(BATCH_SIZE)
            c51_update(network, target_n, optimizer, batch,
                       network.support, GAMMA, V_MIN, V_MAX, N_ATOMS)

    EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)
    all_rewards.append(ep_reward)

    if (ep + 1) % TARGET_UPDATE == 0:
        target_n.load_state_dict(network.state_dict())

    if (ep + 1) % 50 == 0:
        avg = np.mean(all_rewards[-50:])
        print(f'Ep {ep+1:4d} | Reward: {ep_reward:6.1f} | Avg(50): {avg:6.1f} | Eps: {EPSILON:.3f}')

env.close()

window = 20
smoothed = np.convolve(all_rewards, np.ones(window)/window, mode='valid')
plt.figure(figsize=(10, 5))
plt.plot(all_rewards, alpha=0.3, label='Episode reward')
plt.plot(range(window-1, N_EPISODES), smoothed, label=f'{window}-ep average')
plt.axhline(y=475, color='black', linestyle='--', label='Solved (475)')
plt.xlabel('Episode'); plt.ylabel('Reward'); plt.title('C51 on CartPole-v1')
plt.legend(); plt.tight_layout()
plt.savefig('c51_cartpole.png', dpi=150)
plt.show()
