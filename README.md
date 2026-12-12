# Sujet 4 — PPO on TSP with end-of-tour reward

Environment: `tsp_env.py` (Gymnasium TSP, action masking). Algorithm: `MaskablePPO` (sb3-contrib).

## Install
    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt

## Run
    python train.py --n-cities 10 --reward-mode final --seed 0      # one quick run
    python experiments.py --n-cities 10 --timesteps 100000          # all experiments (5 seeds, resumable)
    python make_figures.py                                          # tables + figures in figures/

Seeds are fixed (0-4), the test set (100 instances) is fixed (seed 12345).
