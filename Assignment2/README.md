# DAM303 Programming Assignment 2

## Instructions
1. **Environment Setup**: 
   Install dependencies: `pip install gymnasium[box2d] torch numpy matplotlib`
2. **Part A**: 
   Run `python3 part_a/reinforce_baseline.py` to train REINFORCE variants. 
   Plots will be generated in `/plots`.
3. **Part B**: 
   Run `python3 part_b/a2c_nstep.py` for N-step analysis.
   Run `python3 part_b/entropy_analysis.py` for entropy regularisation study.

## Expected Output
- **Part A**: Vanilla REINFORCE struggles with MountainCar; Baseline improves variance.
- **Part B**: A2C with N=5 or N=20 should solve LunarLander (>200 score).
