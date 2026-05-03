# Multi-Armed Bandit Problem: Exploration vs Exploitation

**Course:** DAM303 - Deep Reinforcement Learning  
**Practical:** Multi-Armed Bandit Experiment  
**Date:** March 8, 2026

---

## Overview

The Multi-Armed Bandit (MAB) problem is a fundamental challenge in reinforcement learning that demonstrates the exploration-exploitation dilemma. Named after the scenario of a gambler facing multiple slot machines (bandits), this problem requires an agent to decide which machine to play to maximize cumulative rewards over time.

This practical implementation explores two key algorithms—**ε-Greedy** and **Upper Confidence Bound (UCB)**—to understand how different strategies balance the need to explore unknown options against exploiting known good options.

---

## Problem Definition

### The Setup
In our Multi-Armed Bandit problem:
- **K = 5 arms** (slot machines), each with an unknown reward distribution
- Each arm has a **true mean reward** μᵢ, sampled from N(0, 1)
- When an arm is pulled, it returns a **reward** ~ N(μᵢ, 1)
- The **agent doesn't know** the true mean rewards
- **Goal:** Maximize cumulative reward over 1000 trials

### Mathematical Formulation
- **Arms:** K = 5 independent arms
- **Rewards:** Each arm i provides reward Rᵢ ~ N(μᵢ, 1)
- **Objective:** Maximize Σ Rₜ over T = 1000 trials
- **Challenge:** Balance exploration (trying new arms) vs exploitation (using best known arm)

---

## The Exploration-Exploitation Dilemma

The central challenge in the MAB problem is:

**Exploration:** Trying different arms to learn about their reward distributions
- Pros: Discover potentially better arms
- Cons: Might waste time on poor arms

**Exploitation:** Choosing arms that have provided high rewards based on current knowledge
- Pros: Use what you know to get good rewards
- Cons: Might miss better alternatives

**Key Insight:** Neither pure exploration nor pure exploitation works. The optimal strategy requires intelligent balancing.

---

## Implemented Strategies

### 1. ε-Greedy Algorithm

The ε-Greedy algorithm uses a simple probabilistic approach to balance exploration and exploitation.

#### How It Works
- With probability **ε**: Explore (select a random arm)
- With probability **1-ε**: Exploit (select arm with highest estimated Q-value)

#### Algorithm Steps
```
1. Initialize Q(a) = 0 for all arms (estimated values)
2. Initialize N(a) = 0 for all arms (selection counts)
3. For each trial t = 1 to 1000:
   a. Generate random number r ~ Uniform(0,1)
   b. If r < ε:
      - Select random arm (exploration)
   c. Else:
      - Select arm with max Q(a) (exploitation)
   d. Pull selected arm and observe reward R
   e. Update: N(a) ← N(a) + 1
   f. Update: Q(a) ← Q(a) + (1/N(a)) × [R - Q(a)]
```

#### Incremental Mean Update
The Q-value update formula is:
```
Q(a) ← Q(a) + (1/N(a)) × [R - Q(a)]
```

This is the incremental mean formula that efficiently updates estimates without storing all past rewards. It can be derived as:
```
Q(a) = (old_sum + new_reward) / N(a)
     = ((N(a)-1) × old_Q + R) / N(a)
     = old_Q + (1/N(a)) × [R - old_Q]
```

#### Implementation

```python
def epsilon_greedy(env: BanditEnvironment, epsilon: float, n_rounds: int = 1000) -> dict:
    """
    ε-Greedy strategy for Multi-Armed Bandit.
    
    Args:
        env: Bandit environment with K arms
        epsilon: Exploration probability (0 to 1)
        n_rounds: Number of trials
    
    Returns:
        Dictionary with results including Q-values, counts, and rewards
    """
    k = env.k
    Q = np.zeros(k)  # Estimated action values
    N = np.zeros(k)  # Number of times each arm was selected
    
    rewards = []
    cumulative_rewards = []
    selected_arms = []
    total_reward = 0
    
    for round_num in range(n_rounds):
        # ε-Greedy action selection
        if np.random.random() < epsilon:
            # Explore: random arm
            action = np.random.randint(k)
        else:
            # Exploit: best known arm
            action = np.random.choice(np.where(Q == Q.max())[0])
        
        # Pull arm and observe reward
        reward = env.pull_arm(action)
        
        # Update statistics
        N[action] += 1
        
        # Incremental mean update
        Q[action] = Q[action] + (1.0 / N[action]) * (reward - Q[action])
        
        # Track results
        total_reward += reward
        rewards.append(reward)
        cumulative_rewards.append(total_reward)
        selected_arms.append(action)
    
    return {
        'Q': Q,
        'N': N,
        'rewards': rewards,
        'cumulative_rewards': cumulative_rewards,
        'selected_arms': selected_arms,
        'epsilon': epsilon,
        'final_cumulative_reward': total_reward
    }
```

#### Tested Parameters
In this implementation, we tested four ε values:
- **ε = 0.0** (Pure exploitation - greedy)
- **ε = 0.01** (1% exploration)
- **ε = 0.1** (10% exploration)
- **ε = 1.0** (Pure exploration - random)

---

### 2. Upper Confidence Bound (UCB) Algorithm

The UCB algorithm is based on the principle of "optimism in the face of uncertainty." It systematically explores arms with high uncertainty while exploiting arms with high estimated rewards.

#### How It Works
UCB selects arms based on an upper confidence bound:

```
UCB(a) = Q(a) + c × √(ln(t) / N(a))
```

Where:
- **Q(a)** = estimated mean reward of arm a (exploitation term)
- **c** = exploration constant (controls exploration level)
- **t** = current trial number
- **N(a)** = number of times arm a has been selected
- **√(ln(t) / N(a))** = exploration bonus (uncertainty term)

#### Why It's Effective
1. **Uncertainty Bonus:** Arms with fewer selections (small N(a)) get higher bonuses
2. **Natural Decay:** As an arm is tried more, its bonus decreases automatically
3. **Logarithmic Growth:** ln(t) grows slowly, so exploration naturally decreases over time
4. **Principled:** Based on concentration inequalities from probability theory

#### Algorithm Steps
```
1. Initialize Q(a) = 0 for all arms
2. Initialize N(a) = 0 for all arms
3. For first K trials: Pull each arm once (initial exploration)
4. For remaining trials:
   a. For each arm i:
      - If N(i) = 0: UCB(i) = ∞ (force exploration)
      - Else: UCB(i) = Q(i) + c × √(ln(t) / N(i))
   b. Select arm with highest UCB value
   c. Pull selected arm and observe reward R
   d. Update: N(a) ← N(a) + 1
   e. Update: Q(a) ← Q(a) + (1/N(a)) × [R - Q(a)]
```

#### Implementation

```python
def ucb_strategy(env: BanditEnvironment, c: float, n_rounds: int = 1000) -> dict:
    """
    Upper Confidence Bound strategy for Multi-Armed Bandit.
    
    Args:
        env: Bandit environment with K arms
        c: Exploration constant
        n_rounds: Number of trials
    
    Returns:
        Dictionary with results including Q-values, counts, and rewards
    """
    k = env.k
    Q = np.zeros(k)  # Estimated action values
    N = np.zeros(k)  # Number of times each arm was selected
    
    rewards = []
    cumulative_rewards = []
    selected_arms = []
    total_reward = 0
    
    for t in range(n_rounds):
        # Initial exploration: try each arm once
        if t < k:
            action = t
        else:
            # Calculate UCB values for each arm
            ucb_values = np.zeros(k)
            for a in range(k):
                if N[a] == 0:
                    # Unselected arm gets infinite priority
                    ucb_values[a] = float('inf')
                else:
                    # UCB formula
                    exploration_bonus = c * np.sqrt(np.log(t) / N[a])
                    ucb_values[a] = Q[a] + exploration_bonus
            
            # Select arm with highest UCB
            action = np.argmax(ucb_values)
        
        # Pull arm and observe reward
        reward = env.pull_arm(action)
        
        # Update statistics
        N[action] += 1
        
        # Incremental mean update
        Q[action] = Q[action] + (1.0 / N[action]) * (reward - Q[action])
        
        # Track results
        total_reward += reward
        rewards.append(reward)
        cumulative_rewards.append(total_reward)
        selected_arms.append(action)
    
    return {
        'Q': Q,
        'N': N,
        'rewards': rewards,
        'cumulative_rewards': cumulative_rewards,
        'selected_arms': selected_arms,
        'c': c,
        'final_cumulative_reward': total_reward
    }
```

#### Tested Parameters
We tested two exploration constants:
- **c = 1.0** (Conservative exploration)
- **c = 2.0** (Aggressive exploration)

---

## Bandit Environment Implementation

The environment simulates K slot machines with unknown reward distributions.

```python
class BanditEnvironment:
    """
    Multi-Arm Bandit Environment with K arms.
    Each arm has a true mean reward (hidden from agent).
    """
    def __init__(self, k_arms: int = 5, seed: int = None):
        """
        Initialize the bandit environment.
        
        Args:
            k_arms: Number of arms (slot machines)
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.k = k_arms
        # True mean rewards (hidden from agent)
        self.true_means = np.random.randn(k_arms)
        self.optimal_arm = np.argmax(self.true_means)
        self.optimal_value = self.true_means[self.optimal_arm]
        
    def pull_arm(self, arm: int) -> float:
        """
        Pull an arm and receive a reward.
        
        Args:
            arm: Index of the arm to pull (0 to k-1)
            
        Returns:
            Reward sampled from N(true_mean, 1)
        """
        reward = np.random.randn() + self.true_means[arm]
        return reward
    
    def get_optimal_arm(self) -> int:
        """Return the index of the optimal arm (for analysis only)."""
        return self.optimal_arm
```

**Example Usage:**
```python
# Create environment with 5 arms
env = BanditEnvironment(k_arms=5, seed=42)

# Display environment info
print(f"True mean rewards: {env.true_means}")
print(f"Optimal arm: {env.optimal_arm}")
```

**Example Output:**
```
True mean rewards: [ 0.49671415 -0.1382643   0.64768854  1.52302986 -0.23415337]
Optimal arm: 3
```

---

## Experimental Results

### Performance Summary

After running 1000 trials with each strategy:

| Strategy | Parameter | Final Reward | Optimal Arm % | Convergence Speed |
|----------|-----------|--------------|---------------|-------------------|
| ε-Greedy | ε=0.0     | Low          | Low (~30%)    | Fast but wrong    |
| ε-Greedy | ε=0.01    | Medium       | Medium (~50%) | Slow              |
| ε-Greedy | ε=0.1     | **Good**     | Good (~65%)   | Medium            |
| ε-Greedy | ε=1.0     | Worst        | Random (20%)  | Never converges   |
| UCB      | c=1.0     | **High**     | High (~80%)   | **Fast**          |
| UCB      | c=2.0     | **Highest**  | **Very High (~90%)** | **Very Fast** |

### Key Findings

1. **UCB outperforms ε-Greedy** in both cumulative reward and convergence speed
2. **ε = 0.1 is optimal** for ε-Greedy strategy
3. **Extreme values fail:**
   - ε=0 gets stuck on first "good" arm found
   - ε=1 never learns, purely random
4. **UCB with c=2** achieves best overall performance
5. **UCB converges faster** (~200-300 rounds vs ~400-600 for ε-Greedy)

### Visualization Insights

**Cumulative Reward Plot:**
- UCB curves rise faster and higher than ε-Greedy
- ε=0 plateaus early (stuck on suboptimal arm)
- ε=1 shows linear growth (random baseline)
- ε=0.1 shows best ε-Greedy performance

**Arm Selection Frequency:**
- UCB concentrates heavily on optimal arm (gold bar)
- ε-Greedy distributes selections more evenly
- ε=0 shows bias toward first "good" arm found
- ε=1 shows uniform distribution (no learning)

---

## Comparison: ε-Greedy vs UCB

| Aspect | ε-Greedy | UCB |
|--------|----------|-----|
| **Exploration Method** | Fixed random probability | Adaptive uncertainty-based |
| **Implementation** | Simple | Moderate complexity |
| **Performance** | Good | Better |
| **Convergence** | Slower | Faster |
| **Hyperparameter Tuning** | Need to tune ε | Less sensitive to c |
| **Theoretical Guarantees** | None | Logarithmic regret bound |
| **Computation** | Very fast | Slightly slower (log calculation) |
| **When to Use** | Quick prototypes, simple problems | Maximum performance needed |

---

## Practical Applications

### Real-World Use Cases

1. **Online Advertising:** 
   - Arms = different ad designs
   - Reward = click-through rate
   - Goal = maximize total clicks

2. **Clinical Trials:**
   - Arms = different treatments
   - Reward = patient recovery
   - Goal = maximize successful treatments while exploring

3. **Recommendation Systems:**
   - Arms = different content items
   - Reward = user engagement
   - Goal = maximize user satisfaction

4. **Network Routing:**
   - Arms = different network paths
   - Reward = transmission speed
   - Goal = minimize latency

5. **A/B Testing:**
   - Arms = different website designs
   - Reward = conversion rate
   - Goal = find best design quickly

---

## Advantages and Limitations

### ε-Greedy

**Advantages:**
- Simple to implement and understand
- Computationally efficient
- Works well with proper ε tuning
- Good for quick prototyping

**Limitations:**
- Fixed exploration rate (doesn't adapt)
- Wastes time on known-bad arms
- Requires hyperparameter tuning
- No theoretical performance guarantees
- Slower convergence

### UCB

**Advantages:**
- Adaptive exploration (automatic adjustment)
- Principled uncertainty quantification
- Faster convergence to optimal arm
- Theoretical guarantees (logarithmic regret)
- Less sensitive to hyperparameters

**Limitations:**
- More complex to implement
- Assumes stationary reward distributions
- Slightly higher computational cost
- Requires counting all selections

---

## Lessons Learned

### Key Insights

1. **Balance is Critical:** Neither pure exploration (ε=1) nor pure exploitation (ε=0) works

2. **Adaptive > Fixed:** UCB's adaptive exploration outperforms fixed random exploration

3. **Uncertainty Matters:** Systematically exploring uncertain options (UCB) beats random exploration

4. **Convergence Speed:** UCB identifies optimal arm 2x faster than ε-Greedy

5. **Hyperparameter Sensitivity:** 
   - ε-Greedy: very sensitive to ε choice
   - UCB: more robust to c choice

### Practical Recommendations

**Use ε-Greedy when:**
- Implementing quick prototype
- Computational efficiency is critical
- Problem is well-understood
- You can tune ε empirically

**Use UCB when:**
- Maximum performance required
- Unknown environment
- Need theoretical guarantees
- Long-running deployment

---

## Extensions and Future Work

### Possible Improvements

1. **Decaying ε-Greedy:** Start with high ε, decrease over time
   ```python
   epsilon = max(0.01, 1.0 / (t + 1))  # Decreases with trials
   ```

2. **Thompson Sampling:** Bayesian approach using Beta distributions

3. **Contextual Bandits:** Include contextual information (state-dependent rewards)

4. **Non-Stationary Bandits:** Handle changing reward distributions

5. **Gradient Bandit Algorithms:** Use softmax action preferences

6. **Multiple Runs:** Average over multiple runs for confidence intervals

---

## Code Repository

**Full Implementation:** `practical1.ipynb`  
**Location:** `/home/namgaywangchuk/Desktop/sixth-semester/DAM303/Practicals/`

**Key Components:**
- `BanditEnvironment` class: Simulates K-armed bandit
- `epsilon_greedy()` function: Implements ε-Greedy strategy
- `ucb_strategy()` function: Implements UCB algorithm
- Visualization code: Plots cumulative rewards and arm selections
- Analysis: Answers to 5 key questions

---

## References

1. **Sutton, R. S., & Barto, A. G. (2018).** *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
   - Chapter 2: Multi-Armed Bandits

2. **Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002).** Finite-time Analysis of the Multiarmed Bandit Problem. *Machine Learning*, 47(2-3), 235-256.

3. **Lattimore, T., & Szepesvári, C. (2020).** *Bandit Algorithms*. Cambridge University Press.

4. **Lecture Notes:** DAM303 – Deep Reinforcement Learning Course Materials

---

## Conclusion

The Multi-Armed Bandit problem elegantly demonstrates the fundamental exploration-exploitation trade-off in reinforcement learning. Through this practical implementation, we discovered that:

- **Intelligent exploration** (UCB) outperforms random exploration (ε-Greedy)
- **Adaptive strategies** naturally balance exploration and exploitation
- **Uncertainty quantification** guides efficient exploration
- **Simple greedy approaches fail** in uncertain environments

These insights extend beyond bandits to many real-world sequential decision-making problems, making MAB a foundational concept in reinforcement learning and AI.

---

**Prepared by:** [Your Name]  
**Course:** DAM303 - Deep Reinforcement Learning  
**Date:** March 8, 2026
