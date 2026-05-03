# DAM303 – Deep Reinforcement Learning

## Practical Guide: Multi-Arm Bandit Experiment

### 1. Learning Objectives
By completing this experiment, you will:
* Understand the exploration vs exploitation trade-off.
* Implement and compare ε-Greedy and Upper Confidence Bound (UCB) strategies.
* Track cumulative reward over time.
* Interpret experimental results using plots and analysis.

### 2. Background
The Multi-Arm Bandit problem is a simplified Reinforcement Learning setting.

You are given K slot machines (arms), each with an unknown reward distribution.
At each round, you choose one arm and receive a reward.

Your goal: Maximise total cumulative reward over N rounds.

**Key Challenge:**
If you always choose the best-known arm (exploit), you may miss a better one.
If you explore too much, you waste time on poor arms.
A good algorithm balances exploration and exploitation.

### 3. Experiment Requirements
You must implement the following in Python:

1. A bandit environment with K arms (recommended: K = 4 or 5).
   - Assign each arm a true mean reward (hidden from the agent).
   - Rewards can be sampled from a normal distribution.
2. ε-Greedy Strategy
   - Choose a random arm with probability ε.
   - Otherwise choose the arm with highest estimated value.
   - Suggested ε values to test: 0.1 and 0.01.
3. Upper Confidence Bound (UCB) Strategy
   - Implement the UCB action selection formula.
   - Tune exploration constant c (suggested: 1 or 2).
4. Run each strategy for at least 1000 rounds.
5. Track and plot cumulative reward over time.

### 4. Suggested Code Structure
**Step 1:** Initialize true means for each arm.
**Step 2:** Initialize action-value estimates Q(a) = 0.
**Step 3:** Track number of times each arm is selected.
**Step 4:** For each round:
   - Select action using chosen strategy.
   - Sample reward from the environment.
   - Update Q-value using incremental mean update.
**Step 5:** Store cumulative reward.
**Step 6:** Plot results using matplotlib.

### 5. Analysis Questions (Include in Your Report)
In your submission, answer the following:

1. Which strategy achieved higher cumulative reward?
2. How does changing ε affect performance?
3. How does changing UCB exploration constant c affect results?
4. What happens when ε = 0? What happens when ε = 1?
5. Which method converges faster to the optimal arm?

### 6. Submission Instructions
Submit the following to the VLE:
* Your Python (.py) file or Jupyter Notebook (.ipynb).
* A short report (2–3 pages) including:
   - Explanation of your implementation
   - Plots of cumulative reward
   - Answers to analysis questions

**Deadline:** As announced in class.
**Assessment:** Code correctness (50%), Analysis quality (30%), Clarity of report (20%).