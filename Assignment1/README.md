# Q-Learning Grid World Agent

This repository contains a standalone Python script that implements a Tabular Q-Learning agent navigating a 5x5 grid world. The agent is trained on two variations of the environment:
1. A basic grid world with no obstacles.
2. An extended grid world with obstacles that penalize the agent and teleport it back to the start.

The script trains both agents, prints their optimal greedy paths, and generates visualisations of the paths and their training performance.

## Requirements

- **Python Version:** Python 3.10 or higher is recommended (the original notebook specifies 3.10.0, but any modern Python 3 version should work).
- **Dependencies:** 
  - `numpy`
  - `matplotlib`

You can install the required dependencies using pip:
\`\`\`bash
pip install numpy matplotlib
\`\`\`

## How to Run

Execute the script with a single command:
\`\`\`bash
python3 q_learning_agent.py
\`\`\`

## Outputs

When executed, the script will:
1. Print the training progress and final average rewards/steps to the console.
2. Display Matplotlib windows showing the optimal paths and performance metrics (close each window to proceed to the next).
3. Automatically create a `plots/` directory in your current working folder and save the following high-resolution PNG images:
   - `grid_path_basic.png`
   - `grid_path_obstacles.png`
   - `reward_per_episode.png`
   - `steps_per_episode.png`
   - `reward_per_episode_obstacles.png`
   - `steps_per_episode_obstacles.png`
