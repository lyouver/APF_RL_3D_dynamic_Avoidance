# APF + PPO (3D Dynamic Obstacles)

This module now keeps only the APF + PPO pipeline.

## Directory layout

- `APF.py`: single dynamic obstacle APF environment.
- `Method.py`: reward function, action transform, test helpers.
- `Multi_obstacle_environment_test.py`: multi-obstacle test runner (default scene 5).
- `dynamic_obstacle_environment.py`: obstacle motion functions.
- `config.py`: shared hyperparameters.
- `APF-PPO-random_start/`: PPO training and testing entry points, and multi-obstacle scene evaluator.
- `data_csv/`: MATLAB plotting scripts.

## Train

```bash
python APF_RL_3D_dynamic/APF-PPO-random_start/main.py
```

## Test

```bash
python APF_RL_3D_dynamic/APF-PPO-random_start/test.py
```

## Multi-Obstacle Test

```bash
python APF_RL_3D_dynamic/Multi_obstacle_environment_test.py 5
```

## MATLAB drawing

- `APF_RL_3D_dynamic/APF-PPO-random_start/test.m` (single obstacle)
- `APF_RL_3D_dynamic/APF-PPO-random_start/test_multiple_obs.m` (multi-obstacle)
