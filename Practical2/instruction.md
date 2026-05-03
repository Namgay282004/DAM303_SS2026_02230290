Here is the provided PDF document converted into Markdown format:

```markdown
**College of Science and Technology, Royal University of Bhutan**  
Department of Software Engineering  
DAM303 – Deep Reinforcement Learning  

# Practical Guide
## Practical 2: Implementing Tabular Q-Learning for Grid World

| | |
| :--- | :--- |
| **Module** | DAM303 – Deep Reinforcement Learning |
| **Programme** | BE Software Engineering – Semester 6 |
| **Module Tutor** | Dechen Tshomo |

---

## 1. Objectives
By the end of this practical session, you should be able to:
* Implement a tabular Q-learning agent for a grid world navigation problem.
* Understand how an agent updates its Q-table through experience.
* Apply the epsilon-greedy policy to balance exploration and exploitation.
* Observe how a learned Q-table encodes an agent’s policy.

## 2. Prerequisites
Make sure the following are installed in your environment before the session:
* Python 3.8 or above
* NumPy
* Matplotlib (optional, for visualisation)

```bash
pip install numpy matplotlib
```

## 3. Background
Q-Learning is a model-free, off-policy reinforcement learning algorithm. The agent learns the value of taking a particular action in a given state without needing a model of the environment. These values are stored in a Q-table, where each entry Q(s, a) represents the expected cumulative reward for taking action a in state s and following the optimal policy thereafter.

The Q-table is updated at each step using the Bellman equation:

```text
Q(s, a) ← Q(s, a) + α [ r + γ max Q(s', a') - Q(s, a) ]
```

where:
* **α (alpha)** is the learning rate – controls how much new information overrides old.
* **γ (gamma)** is the discount factor – controls how much future rewards are valued.
* **r** is the immediate reward received after taking action a in state s.
* **s'** is the resulting next state.
* **max Q(s', a')** is the best possible Q-value from the next state.

## 4. The Grid World Environment
We will use a simple 4×4 grid world. The agent starts at the top-left cell (state 0) and must reach the goal at the bottom-right cell (state 15). There is one penalty cell (state 9) that the agent should learn to avoid.

Grid layout (states numbered left-to-right, top-to-bottom):
```text
 0   1   2   3
 4   5   6   7
 8   9  10  11
12  13  14  15 (G)
```

Available actions: 0 = Up, 1 = Down, 2 = Left, 3 = Right  
The agent cannot move outside the grid; boundary moves leave the agent in the same cell.

## 5. Scaffold Code
The following code is partially provided. Read each section carefully before you start. Complete only the parts marked [YOUR TASK] – do not modify any section marked [PROVIDED].

```python
import numpy as np
import random

# ---- Environment Setup [PROVIDED] ----
GRID_SIZE = 4
NUM_STATES = GRID_SIZE * GRID_SIZE   # 16 states
NUM_ACTIONS = 4                      # Up, Down, Left, Right
GOAL_STATE = 15
PENALTY_STATE = 9

# ---- Q-Table Initialisation [PROVIDED] ----
Q = np.zeros((NUM_STATES, NUM_ACTIONS))

# ---- Hyperparameters [PROVIDED] ----
alpha = 0.1
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.01
num_episodes = 500

# ---- Helper: Get Next State [PROVIDED] ----
def get_next_state(state, action):
    row, col = divmod(state, GRID_SIZE)
    if action == 0: row = max(row - 1, 0)                  # Up
    elif action == 1: row = min(row + 1, GRID_SIZE-1)      # Down
    elif action == 2: col = max(col - 1, 0)                # Left
    elif action == 3: col = min(col + 1, GRID_SIZE-1)      # Right
    return row * GRID_SIZE + col

# ---- Helper: Get Reward ----
def get_reward(state):
    # [YOUR TASK]
    # Return +10 if state == GOAL_STATE
    # Return -5  if state == PENALTY_STATE
    # Return -0.1 for all other states
    pass

# ---- Action Selection ----
def choose_action(state, epsilon):
    # [YOUR TASK]
    # With probability epsilon: return a random action from [0, 1, 2, 3]
    # Otherwise: return the action with the highest Q-value for this state
    pass

# ---- Training Loop ----
for episode in range(num_episodes):
    state = 0
    done = False
    
    while not done:
        action = choose_action(state, epsilon)
        next_state = get_next_state(state, action)
        reward = get_reward(next_state)
        
        # [YOUR TASK] Q-table update using the Bellman equation
        
        state = next_state
        if state == GOAL_STATE:
            done = True
            
    # [YOUR TASK] Decay epsilon after each episode
    # Ensure epsilon does not fall below epsilon_min

print('Training complete.')
print('Learned Q-Table:')
print(np.round(Q, 2))
```

## 6. Your Tasks

> **[YOUR TASK 1]** Complete `get_reward(state)`. Return +10 for the goal state, −5 for the penalty state, and −0.1 for all other states.

> **[YOUR TASK 2]** Complete `choose_action(state, epsilon)`. With probability epsilon, choose a random action from `[0, 1, 2, 3]`. Otherwise, return the action with the highest Q-value for the current state using `np.argmax`.

> **[YOUR TASK 3]** Implement the Q-table update inside the training loop using the Bellman equation shown in Section 3. Use `Q[state, action]` on the left-hand side and compute the target using reward, gamma, and the maximum Q-value of `next_state`.

> **[YOUR TASK 4]** After each episode, multiply epsilon by `epsilon_decay`. Then use `max()` to ensure epsilon does not fall below `epsilon_min`.

## 7. Verification

Once training is complete, run the following to trace the greedy path your agent takes from the start:

```python
state = 0
path = [state]
for _ in range(20):
    action = np.argmax(Q[state])
    state = get_next_state(state, action)
    path.append(state)
    if state == GOAL_STATE:
        break
print('Greedy path:', path)
```

A well-trained agent should reach state 15 in approximately 7 steps without passing through state 9.

## 8. Reflection Questions
Answer the following questions in your practical report:
1. What happens to the agent’s behaviour as epsilon decreases over time? Explain the trade-off between exploration and exploitation in your own words.
2. Why do we initialise the Q-table with zeros? Would it matter if we used a different initial value such as a large positive number?
3. After training, what does the Q-table represent? How could you extract the agent’s learned policy from it?
```