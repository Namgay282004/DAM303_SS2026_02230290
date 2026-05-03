"""
reinforce.py
Tasks 2 & 3 — Policy Network with PyTorch

Task 2: compute_returns()   — discounted return G_t for each step
Task 2: normalise_returns() — zero-mean, unit-variance baseline
Task 3: reinforce_update()  — one REINFORCE gradient update step
"""

import torch


# ---------------------------------------------------------------------------
# Task 2 — Return calculation
# ---------------------------------------------------------------------------

def compute_returns(rewards: list, gamma: float = 0.99) -> torch.FloatTensor:
    """
    Compute discounted returns for each time step in an episode.

    Works backwards from the end of the episode:
        G_T     = r_T
        G_{t}   = r_t + gamma * G_{t+1}

    Parameters
    ----------
    rewards : list of float  — one reward per time step (length T)
    gamma   : float          — discount factor in [0, 1]

    Returns
    -------
    torch.FloatTensor of shape (T,)
        G[i] is the discounted return from step i to end of episode.

    Example
    -------
    >>> compute_returns([1, 1, 1], gamma=0.99)
    tensor([2.9701, 1.9900, 1.0000])
    # G_0 = 1 + 0.99*1 + 0.99^2*1 = 2.9701
    # G_1 = 1 + 0.99*1            = 1.9900
    # G_2 = 1                     = 1.0000
    """
    returns = []
    G = 0.0
    # Iterate backwards through the reward sequence
    for reward in reversed(rewards):
        G = reward + gamma * G   # Bellman-style recursive accumulation
        returns.insert(0, G)     # prepend so list stays in forward-time order
    return torch.FloatTensor(returns)


def normalise_returns(returns: torch.FloatTensor) -> torch.FloatTensor:
    """
    Normalise returns to zero mean and unit variance.

    Formula:
        G_norm = (G - mean(G)) / (std(G) + 1e-8)

    The 1e-8 term prevents division by zero when all returns are identical
    (e.g. in the very first episode if every step gives reward = 1).

    This acts as a variance-reduction baseline: it centres the gradient
    signal around zero and removes dependence on absolute reward magnitude,
    making training significantly more stable.

    Parameters
    ----------
    returns : torch.FloatTensor of shape (T,)

    Returns
    -------
    torch.FloatTensor of shape (T,)  — normalised returns
    """
    return (returns - returns.mean()) / (returns.std() + 1e-8)


# ---------------------------------------------------------------------------
# Task 3 — REINFORCE gradient update
# ---------------------------------------------------------------------------

def reinforce_update(log_probs: list, returns: torch.FloatTensor,
                     optimizer) -> float:
    """
    Perform one REINFORCE policy gradient update.

    Steps
    -----
    1. Stack log_probs list into a single 1-D tensor
    2. Compute REINFORCE loss = -sum_t [ G_t * log pi(a_t | s_t) ]
    3. zero_grad() -> backward() -> step()

    Parameters
    ----------
    log_probs : list of torch.Tensor (0-d)
        Log probability tensors returned by select_action(), one per step.
        These must remain in the computation graph (do not .detach() them).
    returns   : torch.FloatTensor of shape (T,)
        Discounted (and optionally normalised) returns.
    optimizer : torch.optim.Optimizer
        The PyTorch optimiser, e.g. Adam.

    Returns
    -------
    float — scalar loss value for logging purposes.

    Notes
    -----
    * Use sum (not mean) as required by the REINFORCE derivation.
    * zero_grad() MUST come before backward(). PyTorch accumulates
      gradients by default; forgetting to zero them causes wrong updates.
    * Order is always: zero_grad() -> loss.backward() -> optimizer.step()
    """
    # Step 1: convert list of 0-d tensors to a 1-D tensor of shape (T,)
    log_probs_tensor = torch.stack(log_probs)

    # Step 2: REINFORCE loss — negative because PyTorch minimises,
    # but we want to maximise sum(G_t * log pi)
    loss = -torch.sum(returns * log_probs_tensor)

    # Step 3: gradient update
    optimizer.zero_grad()  # clear accumulated gradients from previous step
    loss.backward()        # compute d(loss)/d(params) via autograd
    optimizer.step()       # update network weights using Adam

    return loss.item()     # return scalar for logging


# ---------------------------------------------------------------------------
# Sanity tests — run: python reinforce.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Task 2 test
    rewards = [1, 1, 1]
    G = compute_returns(rewards, gamma=0.99)
    print(f"Returns for [1,1,1] with gamma=0.99:")
    print(f"  {G}")
    print(f"  Expected: tensor([2.9701, 1.9900, 1.0000])")
    print()

    G_norm = normalise_returns(G)
    print(f"Normalised returns:")
    print(f"  {G_norm}")
    print(f"  Mean (should be ~0): {G_norm.mean():.6f}")
    print(f"  Std  (should be ~1): {G_norm.std():.6f}")
