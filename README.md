# MPPI Mujoco Playground

This repository contains a sampling-based MPC framework, designed to run on [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) environments.
The goal is to provide an easy-to-use interface for running MPC rollouts, visualizing behaviors, and saving videos of the generated trajectories.

## Installation

Tested on Linux (Ubuntu 22.04) with Python ≥ 3.10.
Using a virtual environment (conda or venv) is recommended.

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/pietronoah/MPPI_Mujoco_Playground.git
cd mppi
pip install -e .
```

## Running Examples

To list or run available examples, use the `mppi` command-line tool:

```bash
mppi --example franka
```

During execution, the controller runs the full episode as a MPC. At the end of the run:

- A video of the rollout is saved locally (e.g., `franka_pick_cube.mp4`)
- The mean reward over the episode is printed to the terminal

## Acknowledgements

This project is inspired by and derived from the DIAL-MPC framework developed by LeCAR Lab:

[**DIAL-MPC: Diffusion-Inspired Annealing for Legged MPC**](https://github.com/LeCAR-Lab/dial-mpc/tree/main)

