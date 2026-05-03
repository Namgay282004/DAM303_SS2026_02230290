import torch
import torch.nn as nn
import torch.nn.functional as F

class C51Network(nn.Module):
    def __init__(self, state_dim=4, action_dim=2, n_atoms=51,
                 v_min=-10.0, v_max=10.0, hidden_dim=128):
        super(C51Network, self).__init__()
        self.action_dim = action_dim
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.register_buffer('support', torch.linspace(v_min, v_max, n_atoms))
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim * n_atoms)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        x = x.view(-1, self.action_dim, self.n_atoms)
        return F.softmax(x, dim=-1)

    def get_q_values(self, x):
        probs = self.forward(x)
        q = (probs * self.support).sum(dim=-1)
        return q
