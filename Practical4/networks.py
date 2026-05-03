import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class ActorNetwork(nn.Module):
    """Outputs action probabilities for 4 LunarLander actions."""

    def __init__(self, state_dim=8, action_dim=4, hidden_dim=128):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.softmax(self.fc3(x), dim=-1)
        return x

    def select_action(self, state):
        state_t = torch.FloatTensor(state)
        probs = self.forward(state_t)
        dist = Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action), dist.entropy()


class CriticNetwork(nn.Module):
    """Outputs a single scalar V(s) for a given state."""

    def __init__(self, state_dim=8, hidden_dim=128):
        super(CriticNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)   # No activation — V(s) is unbounded
        return x


if __name__ == "__main__":
    # Quick shape test
    actor = ActorNetwork()
    critic = CriticNetwork()
    dummy = torch.FloatTensor([0.0] * 8)
    probs = actor(dummy)
    value = critic(dummy)
    print(f"Actor output shape: {probs.shape}   (expected torch.Size([4]))")
    print(f"Critic output shape: {value.shape}   (expected torch.Size([1]))")
    action, lp, ent = actor.select_action([0.0] * 8)
    print(f"select_action → action={action}, log_prob={lp.item():.4f}, entropy={ent.item():.4f}")
