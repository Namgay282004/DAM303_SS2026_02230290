# DAM303 – Deep Reinforcement Learning
## Programming Assignment 1: Q-Learning Implementation

| Field | Details |
|---|---|
| **Weighting** | 10% of Total Module Mark |
| **Module** | DAM303 – Deep Reinforcement Learning |
| **Programme** | BE Software Engineering – Semester 6 |
| **Module Tutor** | Dechen Tshomo |
| **Date Assigned** | Week 4 |
| **Submission Deadline** | Week 6 – by the beginning of the first lecture in Week 6 |
| **Total Marks** | 10 marks |

---

## 1. Overview

This assignment assesses your understanding and practical implementation of the Q-Learning algorithm, a foundational method in model-free reinforcement learning covered in Unit III. You are required to implement a complete Q-Learning agent for a grid world environment, extend the environment with obstacles, analyse training performance, and reflect on design choices.

> **This is an individual assignment.** You are expected to write and submit your own code. Collaboration and code sharing are not permitted.

---

## 2. Learning Outcomes Assessed

This assignment assesses the following module learning outcomes:

- **LO3:** Implement a simple neural network model for reinforcement learning tasks.
- **LO4:** Implement basic Q-learning for a grid world navigation problem.

---

## 3. Tasks

### Task 1: Core Q-Learning Agent *(4 marks)*

Implement a Q-Learning agent for a 5×5 grid world. Your agent must:

- Represent the environment as a 5×5 grid with **25 states** and **4 actions** (Up, Down, Left, Right).
- Initialise a Q-table with zeros.
- Implement the **epsilon-greedy policy** for action selection.
- Update the Q-table using the **Bellman equation** after each step.
- Decay epsilon after each episode to reduce exploration over time.

**Environment specification:**

| Element | Detail |
|---|---|
| Start state | Top-left cell (state 0) |
| Goal state | Bottom-right cell (state 24) — Reward: **+10** |
| Any other cell | Reward: **−0.1** per step |
| Episode termination | Agent reaches goal, or after **200 steps** |

**Hyperparameters** *(starting point — you may tune them)*:

```python
alpha         = 0.1    # Learning rate
gamma         = 0.99   # Discount factor
epsilon       = 1.0    # Initial exploration rate
epsilon_decay = 0.995
epsilon_min   = 0.01
num_episodes  = 1000
```

---

### Task 2: Extended Environment with Obstacles *(2 marks)*

Extend your grid world to include at least three obstacle states. An obstacle state should:

- Give the agent a penalty reward of **−5**.
- **Teleport the agent back to the start state** (state 0).

```python
OBSTACLE_STATES = [6, 12, 18]
```

Modify your `get_reward()` and `step` logic accordingly. Demonstrate that your trained agent learns to avoid the obstacles by **printing or plotting the optimal path** taken by the greedy policy after training.

---

### Task 3: Performance Analysis *(2 marks)*

Track and plot the following training metrics:

1. **Total reward per episode** over all training episodes.
2. **Number of steps per episode** taken to reach the goal.

Requirements:
- Plots must include **labelled axes** and a **title**.
- Save plots as PNG files and include them in your submission.
- Briefly comment on the trends observed in each plot (**2–3 sentences per plot** in your report).

---

### Task 4: Written Analysis *(2 marks)*

In a separate section of your report *(minimum one page)*, address the following:

1. Explain how the Q-Learning algorithm **guarantees convergence** under certain conditions. What are those conditions, and are they satisfied in your implementation?

2. Discuss the effect of your chosen **learning rate (α)** and **discount factor (γ)** on the agent's performance. What happens if α is too large or too small?

3. **Compare tabular Q-Learning with Deep Q-Networks (DQN)**. In what scenarios would DQN be necessary over tabular Q-Learning?

---

## 4. Submission Requirements

Your submission must include the following files:

```
assignment1/
├── q_learning_agent.py       # Task 1 and Task 2 implementation
├── plots/
│   ├── reward_per_episode.png
│   └── steps_per_episode.png
├── report.pdf                # Written report covering Tasks 3 and 4
└── README.md                 # Python version and dependencies
```

> Your Python code must be **runnable with a single command**. Include a `README.md` that states the Python version used and any additional dependencies beyond NumPy and Matplotlib.

---

## 5. Assessment Criteria

| Criteria | Description | Marks | Weight |
|---|---|---|---|
| **Analysis & Code Quality** | Code is well-structured, readable, and correctly commented. Logic is sound and efficient. | 3 | 30% |
| **Application of Concepts** | Correct application of Q-Learning, Bellman equation, epsilon-greedy policy, and environment extensions. | 3 | 30% |
| **Presentation & Elaboration** | Report is clearly written. Plots are labelled. Analysis is insightful and demonstrates understanding. | 2.5 | 25% |
| **Timely Submission & Language** | Submitted before the deadline. Report is written in clear, professional English. | 1.5 | 15% |
| **Total** | | **10** | **100%** |

---

## 6. Hints and Guidance

The following points are provided to guide your implementation. These are **not step-by-step instructions**; you are expected to make your own design decisions.

- Test your `get_next_state()` logic carefully with **boundary conditions** (e.g., moving up from row 0 should keep the agent in row 0).
- The Q-table should converge as epsilon approaches its minimum value. If the agent does not improve, first check your **Bellman update** and your **reward function**.
- For the performance plots, consider using a **rolling average** (e.g., window of 50 episodes) to smooth out the noise in the reward curve.
- The written analysis is worth 2 marks. **Quality of reasoning matters more than length.** Be concise and precise.
