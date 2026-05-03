import torch
import torch.nn.functional as F
import numpy as np

def project_distribution(next_dist, rewards, dones, support,
                          gamma=0.99, v_min=-10.0, v_max=10.0, n_atoms=51):
    batch_size = rewards.shape[0]
    delta_z = (v_max - v_min) / (n_atoms - 1)

    rewards_b = rewards.unsqueeze(1)
    dones_b = dones.unsqueeze(1)
    Tz = rewards_b + gamma * (1 - dones_b) * support.unsqueeze(0)
    Tz = Tz.clamp(v_min, v_max)

    b = (Tz - v_min) / delta_z
    l = b.floor().long().clamp(0, n_atoms - 1)
    u = b.ceil().long().clamp(0, n_atoms - 1)

    target = torch.zeros(batch_size, n_atoms)
    for j in range(n_atoms):
        prob_j = next_dist[:, j]
        l_j = l[:, j]
        u_j = u[:, j]
        b_j = b[:, j]
        target.scatter_add_(1, l_j.unsqueeze(1),
                            (prob_j * (u_j.float() - b_j)).unsqueeze(1))
        target.scatter_add_(1, u_j.unsqueeze(1),
                            (prob_j * (b_j - l_j.float())).unsqueeze(1))
    return target

def c51_update(network, target_network, optimizer, batch,
               support, gamma=0.99, v_min=-10.0, v_max=10.0, n_atoms=51):
    states, actions, rewards, next_states, dones = batch
    states_t = torch.FloatTensor(states)
    next_states_t = torch.FloatTensor(next_states)
    rewards_t = torch.FloatTensor(rewards)
    dones_t = torch.FloatTensor(dones)
    actions_t = torch.LongTensor(actions)

    with torch.no_grad():
        next_probs = target_network(next_states_t)
        next_q = (next_probs * support).sum(dim=-1)
        next_a = next_q.argmax(dim=1)
        next_dist = next_probs[range(len(next_a)), next_a]
        target_dist = project_distribution(
            next_dist, rewards_t, dones_t, support, gamma, v_min, v_max, n_atoms)

    current_probs = network(states_t)
    current_dist = current_probs[range(len(actions_t)), actions_t]

    loss = -torch.sum(target_dist * torch.log(current_dist + 1e-8), dim=-1).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
