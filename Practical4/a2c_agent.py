import torch


def compute_returns(rewards, gamma=0.99):
    """Compute discounted returns G_t for each timestep."""
    G, returns = 0, []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return torch.FloatTensor(returns)


def compute_a2c_loss(log_probs, entropies, values, rewards,
                     gamma=0.99, c_value=0.5, c_entropy=0.01):
    """
    Compute combined A2C loss.

    Args:
        log_probs:  list of log pi(a_t|s_t) tensors
        entropies:  list of entropy H(pi(s_t)) tensors
        values:     list of V(s_t) tensors from Critic
        rewards:    list of floats
        gamma:      discount factor
        c_value:    critic loss coefficient
        c_entropy:  entropy bonus coefficient

    Returns:
        total_loss: scalar tensor (differentiable)
    """
    returns = compute_returns(rewards, gamma)

    log_probs_t  = torch.stack(log_probs)
    entropies_t  = torch.stack(entropies)
    values_t     = torch.stack(values).squeeze()

    # Advantage: detach critic output so actor-loss gradient does not
    # flow back through the Critic's parameters.
    advantages = returns - values_t.detach()

    # Actor loss: maximise log-prob of actions that beat the baseline
    actor_loss  = -torch.sum(advantages * log_probs_t)

    # Critic loss: MSE between predicted V(s) and actual discounted return
    critic_loss = torch.sum((returns - values_t) ** 2)

    # Entropy loss: -H so that subtracting c_entropy * entropy_loss
    # is equivalent to ADDING c_entropy * H (maximising entropy).
    entropy_loss = -torch.sum(entropies_t)

    total_loss = actor_loss + c_value * critic_loss + c_entropy * entropy_loss

    return total_loss


if __name__ == "__main__":
    # Smoke test: 3 steps, all rewards = 1
    torch.manual_seed(0)
    dummy_lp   = [torch.tensor(-0.5, requires_grad=True) for _ in range(3)]
    dummy_ent  = [torch.tensor(1.0) for _ in range(3)]
    dummy_vals = [torch.tensor([0.0], requires_grad=True) for _ in range(3)]
    dummy_rews = [1.0, 1.0, 1.0]

    loss = compute_a2c_loss(dummy_lp, dummy_ent, dummy_vals, dummy_rews)
    print(f"Total loss (smoke test): {loss.item():.4f}")
    loss.backward()
    print("backward() passed — gradients flow correctly.")
