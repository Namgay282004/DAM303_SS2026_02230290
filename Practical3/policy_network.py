"""
Task 1 — Policy Network with PyTorch

Defines a two-layer fully connected policy network for CartPole-v1.
Input : 4-dimensional continuous state vector
Output: probability distribution over 2 discrete actions (softmax)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class PolicyNetwork(nn.Module):
    """
    Two-layer fully connected policy network for CartPole.

    Architecture
    ------------
    fc1 : Linear(state_dim=4,   hidden_dim=64) + ReLU
    fc2 : Linear(hidden_dim=64, hidden_dim=64) + ReLU
    fc3 : Linear(hidden_dim=64, action_dim=2)  + Softmax

    Input : state vector of size 4
    Output: action probabilities (softmax) of size 2, summing to 1.0
    """

    def __init__(self, state_dim: int = 4, action_dim: int = 2, hidden_dim: int = 64):
        super(PolicyNetwork, self).__init__()
        # Layer 1: input -> first hidden layer
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        # Layer 2: hidden -> second hidden layer
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        # Layer 3: hidden -> action logits (raw scores before softmax)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: state tensor -> action probabilities.

        Parameters
        ----------
        x : torch.Tensor of shape (state_dim,) or (batch, state_dim)

        Returns
        -------
        probs : torch.Tensor — action probabilities, values in (0,1), sum to 1
        """
        x = F.relu(self.fc1(x))            # apply fc1 then ReLU activation
        x = F.relu(self.fc2(x))            # apply fc2 then ReLU activation
        x = F.softmax(self.fc3(x), dim=-1) # apply fc3 then Softmax
        return x

    def select_action(self, state):
        """
        Given a numpy state array, select an action and return
        the action and its log probability.

        NOTE: Provided by the practical sheet — do not modify.

        Parameters
        ----------
        state : np.ndarray of shape (4,)

        Returns
        -------
        action   : int           — sampled action (0 = left, 1 = right)
        log_prob : torch.Tensor  — log pi(action | state), in computation graph
        """
        # Convert state numpy array to a float tensor
        state_tensor = torch.FloatTensor(state)
        # Get action probabilities from forward pass
        probs = self.forward(state_tensor)
        # Create a categorical distribution and sample
        dist = Categorical(probs)
        action = dist.sample()
        # Return action as int and log prob as tensor (needed for gradient)
        return action.item(), dist.log_prob(action)


# ---------------------------------------------------------------------------
# Quick sanity test — run: python policy_network.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    net = PolicyNetwork()
    print("Network architecture:")
    print(net)
    print()

    test_state = torch.FloatTensor([0.1, 0.2, -0.1, 0.05])
    probs = net.forward(test_state)
    print(f"Forward pass output : {probs}")
    print(f"Output shape        : {probs.shape}")     # torch.Size([2])
    print(f"Probabilities sum   : {probs.sum():.6f}") # must be 1.000000

    action, log_prob = net.select_action(test_state.numpy())
    print(f"Sampled action      : {action}")
    print(f"Log probability     : {log_prob:.4f}")
