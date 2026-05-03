import numpy as np
import matplotlib.pyplot as plt
import os

# =============================================================================
# Hyperparameters and Environment Constants
# =============================================================================

ALPHA         = 0.1      # Learning rate
GAMMA         = 0.99     # Discount factor
EPSILON       = 1.0      # Initial exploration rate
EPSILON_DECAY = 0.995    # Multiplicative decay per episode
EPSILON_MIN   = 0.01     # Floor on exploration
NUM_EPISODES  = 1000     # Total training episodes
MAX_STEPS     = 200      # Max steps per episode

GRID_SIZE      = 5
NUM_STATES     = GRID_SIZE * GRID_SIZE   # 25
NUM_ACTIONS    = 4                       # 0=Up, 1=Down, 2=Left, 3=Right
START_STATE    = 0                       # Top-left
GOAL_STATE     = 24                      # Bottom-right
GOAL_REWARD    = 10.0
STEP_REWARD    = -0.1
OBSTACLE_STATES   = [6, 12, 18]          # Task 2 extended environment
OBSTACLE_REWARD   = -5.0

ACTION_NAMES = ['Up', 'Down', 'Left', 'Right']

# =============================================================================
# Environment Helper Functions
# =============================================================================

def state_to_coord(state):
    """Convert a flat state index to (row, col) coordinates."""
    return divmod(state, GRID_SIZE)

def coord_to_state(row, col):
    """Convert (row, col) coordinates to a flat state index."""
    return row * GRID_SIZE + col

def get_next_state(state, action):
    """
    Compute the next state given the current state and action.
    Boundary conditions: the agent stays in place if it would move outside the grid.
    Actions: 0=Up, 1=Down, 2=Left, 3=Right
    """
    row, col = state_to_coord(state)

    if action == 0:   # Up
        row = max(0, row - 1)
    elif action == 1: # Down
        row = min(GRID_SIZE - 1, row + 1)
    elif action == 2: # Left
        col = max(0, col - 1)
    elif action == 3: # Right
        col = min(GRID_SIZE - 1, col + 1)

    return coord_to_state(row, col)

def get_reward(state, with_obstacles=False):
    """
    Return the reward for landing in `state`.
    If with_obstacles=True, obstacle states yield -5 and reset to start.
    Returns (reward, reset_to_start).
    """
    if state == GOAL_STATE:
        return GOAL_REWARD, False
    if with_obstacles and state in OBSTACLE_STATES:
        return OBSTACLE_REWARD, True   # Teleport back to start
    return STEP_REWARD, False

# =============================================================================
# Q-Learning Algorithm
# =============================================================================

def epsilon_greedy(q_table, state, epsilon):
    """
    Select an action using the epsilon-greedy policy.
    With probability epsilon, choose a random action (exploration).
    Otherwise, choose the action with the highest Q-value (exploitation).
    """
    if np.random.rand() < epsilon:
        return np.random.randint(NUM_ACTIONS)   # Explore
    return np.argmax(q_table[state])            # Exploit

def train_q_learning(with_obstacles=False,
                     alpha=ALPHA, gamma=GAMMA,
                     epsilon=EPSILON, epsilon_decay=EPSILON_DECAY,
                     epsilon_min=EPSILON_MIN,
                     num_episodes=NUM_EPISODES, max_steps=MAX_STEPS):
    """
    Train a Q-Learning agent on the 5x5 grid world.
    """
    # Initialise Q-table with zeros
    q_table = np.zeros((NUM_STATES, NUM_ACTIONS))

    rewards_per_ep = []
    steps_per_ep   =[]
    eps = epsilon   # Local copy so the function is pure

    for episode in range(num_episodes):
        state        = START_STATE
        total_reward = 0.0
        steps        = 0

        for step in range(max_steps):
            # 1. Choose action via epsilon-greedy
            action = epsilon_greedy(q_table, state, eps)

            # 2. Take a step in the environment
            next_state          = get_next_state(state, action)
            reward, reset       = get_reward(next_state, with_obstacles)

            # 3. Bellman update
            best_next_q = np.max(q_table[next_state])
            td_target   = reward + gamma * best_next_q
            td_error    = td_target - q_table[state, action]
            q_table[state, action] += alpha * td_error

            # 4. Transition
            total_reward += reward
            steps        += 1

            if reset:
                state = START_STATE   # Obstacle: teleport back to start
            else:
                state = next_state

            # 5. Terminal check
            if state == GOAL_STATE:
                break

        # Record metrics
        rewards_per_ep.append(total_reward)
        steps_per_ep.append(steps)

        # 6. Decay epsilon
        eps = max(epsilon_min, eps * epsilon_decay)

    return q_table, rewards_per_ep, steps_per_ep

# =============================================================================
# Shared Visualisation Utilities
# =============================================================================

def rolling_average(data, window=50):
    """Compute a rolling (moving) average with the given window size."""
    return np.convolve(data, np.ones(window) / window, mode='valid')

def get_greedy_path(q_table, with_obstacles=False, max_steps=MAX_STEPS):
    """
    Follow the greedy policy from START_STATE until GOAL_STATE or max_steps.
    Returns the list of states visited.
    """
    state = START_STATE
    path  = [state]

    for _ in range(max_steps):
        action          = np.argmax(q_table[state])
        next_state      = get_next_state(state, action)
        reward, reset   = get_reward(next_state, with_obstacles)

        if reset:
            state = START_STATE
        else:
            state = next_state

        path.append(state)

        if state == GOAL_STATE:
            break

    return path

def plot_grid_path(q_table, with_obstacles=False, title="Optimal Greedy Path", save_path=None):
    """
    Display the 5x5 grid and highlight the path taken by the greedy policy.
    """
    path = get_greedy_path(q_table, with_obstacles=with_obstacles)
    path_set = set(path)

    arrow_map = {0: '↑', 1: '↓', 2: '←', 3: '→'}

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(0, GRID_SIZE)
    ax.set_ylim(0, GRID_SIZE)
    ax.set_aspect('equal')
    ax.set_xticks(range(GRID_SIZE + 1))
    ax.set_yticks(range(GRID_SIZE + 1))
    ax.grid(True, linewidth=1.5, color='black')
    ax.tick_params(left=False, bottom=False,
                   labelleft=False, labelbottom=False)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)

    for state in range(NUM_STATES):
        row, col = state_to_coord(state)
        display_row = GRID_SIZE - 1 - row
        cx, cy = col + 0.5, display_row + 0.5

        if state == START_STATE:
            colour = '#2ecc71'
        elif state == GOAL_STATE:
            colour = '#f1c40f'
        elif with_obstacles and state in OBSTACLE_STATES:
            colour = '#e74c3c'
        elif state in path_set:
            colour = '#3498db'
        else:
            colour = '#ecf0f1'

        rect = plt.Rectangle((col, display_row), 1, 1,
                              facecolor=colour, edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)

        ax.text(col + 0.08, display_row + 0.85, str(state),
                fontsize=8, color='#2c3e50', va='top')

        if state != GOAL_STATE and not (with_obstacles and state in OBSTACLE_STATES):
            best_action = np.argmax(q_table[state])
            ax.text(cx, cy, arrow_map[best_action],
                    fontsize=16, ha='center', va='center',
                    fontweight='bold', color='#2c3e50')

        if state == START_STATE:
            ax.text(cx, cy - 0.22, 'START', fontsize=7,
                    ha='center', va='center', color='white', fontweight='bold')
        elif state == GOAL_STATE:
            ax.text(cx, cy, 'GOAL', fontsize=11,
                    ha='center', va='center', color='#2c3e50', fontweight='bold')
        elif with_obstacles and state in OBSTACLE_STATES:
            ax.text(cx, cy, '✕', fontsize=18,
                    ha='center', va='center', color='white', fontweight='bold')

    legend_elements =[
        plt.Rectangle((0, 0), 1, 1, facecolor='#2ecc71', label='Start (S0)'),
        plt.Rectangle((0, 0), 1, 1, facecolor='#f1c40f', label='Goal (S24)'),
        plt.Rectangle((0, 0), 1, 1, facecolor='#3498db', label='Greedy path'),
    ]
    if with_obstacles:
        legend_elements.append(
            plt.Rectangle((0, 0), 1, 1, facecolor='#e74c3c', label='Obstacle'))
    ax.legend(handles=legend_elements, loc='upper right',
              bbox_to_anchor=(1.28, 1.0), fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Grid path plot saved to: {save_path}")
    plt.show()

def plot_performance(rewards, steps, label="", save_reward=None, save_steps=None):
    """
    Plot total reward per episode and steps per episode,
    with rolling averages overlaid.
    """
    episodes = np.arange(1, len(rewards) + 1)
    window   = 50
    ra_reward = rolling_average(rewards, window)
    ra_steps  = rolling_average(steps,   window)
    ra_x      = np.arange(window, len(rewards) + 1)

    # Plot 1: Reward per episode
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, rewards, alpha=0.25, color='steelblue', linewidth=0.8,
            label='Reward per episode')
    ax.plot(ra_x, ra_reward, color='steelblue', linewidth=2.2,
            label=f'{window}-episode rolling avg')
    ax.axhline(0, color='grey', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Total Reward', fontsize=12)
    ax.set_title(f'Total Reward per Episode – {label}', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_reward:
        plt.savefig(save_reward, dpi=150, bbox_inches='tight')
        print(f"Reward plot saved to: {save_reward}")
    plt.show()

    # Plot 2: Steps per episode
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, steps, alpha=0.25, color='darkorange', linewidth=0.8,
            label='Steps per episode')
    ax.plot(ra_x, ra_steps, color='darkorange', linewidth=2.2,
            label=f'{window}-episode rolling avg')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Number of Steps', fontsize=12)
    ax.set_title(f'Steps per Episode – {label}', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_steps:
        plt.savefig(save_steps, dpi=150, bbox_inches='tight')
        print(f"Steps plot saved to: {save_steps}")
    plt.show()


# =============================================================================
# Main Execution Block
# =============================================================================
if __name__ == "__main__":
    # Create plots directory
    os.makedirs('plots', exist_ok=True)

    # Set random seed for reproducibility
    np.random.seed(42)

    print("Libraries imported successfully.")
    print(f"NumPy version: {np.__version__}")
    print("Hyperparameters and environment constants defined.")
    
    # Boundary condition tests
    print("\nBoundary condition tests:")
    print(f"  Move Up from state 0: {get_next_state(0, 0)}  (expected 0)")
    print(f"  Move Left from state 0: {get_next_state(0, 2)}  (expected 0)")
    print(f"  Move Down from state 24: {get_next_state(24, 1)}  (expected 24)")
    print(f"  Move Right from state 24: {get_next_state(24, 3)}  (expected 24)")
    print(f"  Move Right from state 0: {get_next_state(0, 3)}  (expected 1)")
    print(f"  Move Down from state 0: {get_next_state(0, 1)}  (expected 5)")
    print("Q-Learning training functions defined.")
    print("Visualisation utilities defined.")
    print("-" * 50)

    # -------------------------------------------------------------------------
    # Task 1: Basic environment (no obstacles)
    # -------------------------------------------------------------------------
    print("\nTraining Task 1 agent (basic grid world, no obstacles)...")
    q_table_basic, rewards_basic, steps_basic = train_q_learning(with_obstacles=False)
    print("Training complete.")
    print(f"  Final 50-episode avg reward : {np.mean(rewards_basic[-50:]):.3f}")
    print(f"  Final 50-episode avg steps  : {np.mean(steps_basic[-50:]):.1f}")

    path_basic = get_greedy_path(q_table_basic, with_obstacles=False)
    print("\nGreedy path (basic, no obstacles):")
    print(" → ".join(str(s) for s in path_basic))

    plot_grid_path(q_table_basic, with_obstacles=False,
                   title="Task 1 – Optimal Greedy Path (No Obstacles)",
                   save_path="plots/grid_path_basic.png")
    
    # -------------------------------------------------------------------------
    # Task 2: Extended environment with obstacles
    # -------------------------------------------------------------------------
    print("\nTraining Task 2 agent (grid world with obstacles)...")
    q_table_obs, rewards_obs, steps_obs = train_q_learning(with_obstacles=True)
    print("Training complete.")
    print(f"  Final 50-episode avg reward : {np.mean(rewards_obs[-50:]):.3f}")
    print(f"  Final 50-episode avg steps  : {np.mean(steps_obs[-50:]):.1f}")

    path_obs = get_greedy_path(q_table_obs, with_obstacles=True)
    print("\nGreedy path (with obstacles):")
    print(" → ".join(str(s) for s in path_obs))

    obstacle_hit = any(s in OBSTACLE_STATES for s in path_obs)
    print(f"\nDoes the greedy path hit any obstacle? {'YES' if obstacle_hit else 'NO - the agent learned to avoid obstacles'}")

    plot_grid_path(q_table_obs, with_obstacles=True,
                   title="Task 2 – Optimal Greedy Path (With Obstacles)",
                   save_path="plots/grid_path_obstacles.png")

    # -------------------------------------------------------------------------
    # Task 3: Performance Analysis Plots
    # -------------------------------------------------------------------------
    print("\nGenerating Performance Plots for Task 1...")
    plot_performance(
        rewards_basic, steps_basic,
        label="Basic Grid World (No Obstacles)",
        save_reward="plots/reward_per_episode.png",
        save_steps="plots/steps_per_episode.png"
    )

    print("\nGenerating Performance Plots for Task 2...")
    plot_performance(
        rewards_obs, steps_obs,
        label="Extended Grid World (With Obstacles)",
        save_reward="plots/reward_per_episode_obstacles.png",
        save_steps="plots/steps_per_episode_obstacles.png"
    )
