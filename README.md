# Tactile Explorer

A UR10e with a wrist force/torque sensor and a probe finger finds objects on a table **by touch alone**
(no camera), keeps a belief map of what it has felt, and chooses where to touch next.
Built in Isaac Lab 3.0 with the Newton (MuJoCo-Warp) physics backend.

It follows on from my thesis, which used a blind serpentine sweep. The question here is how much
smarter touch planning helps.

## Strategies

| Strategy | Idea |
|---|---|
| Serpentine (thesis baseline) | Fixed 4 cm grid, row by row |
| Greedy | A Gaussian-process height map picks the cell where it is least sure whether there is an object (level-set "straddle" score, Gotovos et al. 2013). It spreads out with farthest-point sampling until the first contact. |
| RL (PPO) | A fully-convolutional policy reads the belief map as an image and scores every cell. It is trained in a fast batched touch env (`rl/`) and then runs unchanged on the arm sim |

The reported shape is a box fitted to the touches. Each side sits halfway between the outermost hit and
the nearest miss beyond it. With several objects, hits are first grouped into objects.

## Results (36 pokes, footprint IoU, mean over cube positions)

| Cube position | Method | IoU @12 | IoU @20 | IoU @36 |
|---|---|---|---|---|
| near middle (6 positions) | Serpentine | 0.12 | 0.37 | 0.71 |
| | Greedy, nearest-first | 0.29 | 0.68 | 0.81 |
| | **Greedy, spread-out** | **0.45** | 0.67 | **0.82** |
| corners (4 positions) | Serpentine | 0.29 | 0.29 | 0.62 |
| | Greedy, nearest-first | 0.27 | 0.55 | **0.84** |
| | **Greedy, spread-out** | **0.64** | **0.75** | 0.75 |

![IoU vs pokes, cube near middle](logs/bench_iou_p.png)

## RL vs greedy (1-3 random cubes, 40 x 40 cm, 60 pokes)

Greedy stalls with several objects: it keeps refining the cubes it has already found instead of
exploring the rest of the table. RL learns that balance.

Fast env, the same 96 random tables for every method (box-fit IoU @60 pokes):

| Method | 1 cube | 2 cubes | 3 cubes | Mean |
|---|---|---|---|---|
| Random | 0.44 | 0.49 | 0.46 | 0.46 |
| Greedy | 0.94 | 0.70 | 0.60 | 0.76 |
| **RL (PPO)** | **0.99** | **0.87** | **0.76** | **0.88** |

Arm sim, same 3-cube table (`--cubes 0.67 -0.08 0.92 -0.04 0.82 0.17`):

| Method | Cubes found (poke #) | IoU @60 |
|---|---|---|
| Greedy | 2 of 3 (11, 46) | 0.60 |
| **RL** | **3 of 3 (8, 13, 33)** | **0.76** |

The fast env reproduces the arm sim: greedy scores 0.59 vs 0.60 with 3 cubes, and RL 0.76 in both.

**Training:** 256 parallel tables, 300 PPO iterations, about 50 min on a laptop RTX 3060 (6 GB).
Reward = IoU gain per poke, so an episode's return equals its final shape accuracy.

Contact sensing: the probe tip is a 1 cm sphere. A contact is detected when the gravity-compensated
wrist force exceeds 1.5 N (debounced). Contact points are accurate to about 0.2 mm, and normals to 9-13°
(friction).

## Files

| File | What |
|---|---|
| `scene_cfg.py` | UR10e on a table, probe finger, target cube(s) |
| `probe_robot.py` | Robot class: IK motion, F/T tare and gravity compensation, contact detection |
| `belief_map.py` | 3D log-odds voxel belief map |
| `strategies.py` | Serpentine, GP greedy, box and multi-box shape estimates |
| `explore.py` | Main experiment (one run) |
| `bench.sh`, `bench_plot.py` | Benchmark over cube positions and plot |
| `rl/touch_env.py` | Batched GPU touch env (contact model, 1-3 random cubes) |
| `rl/policy.py`, `rl/train.py` | Fully-convolutional actor-critic, PPO |
| `rl/evaluate.py` | Random / greedy / RL on the same tables |
| `rl/checkpoints/ppo_v1_best.pt` | Trained policy |
| `touch.py`, `grid_probe.py` | Earlier lessons: single touches, grid scan |

## Run

```bash
# watch one run in the Rerun viewer
python explore.py --strategy greedy --visualizer rerun
# three cubes
python explore.py --strategy greedy --visualizer rerun --cubes 0.67 -0.08 0.92 -0.04 0.82 0.17 --budget 60
# RL policy on the arm
python explore.py --strategy rl --visualizer rerun --cubes 0.67 -0.08 0.92 -0.04 0.82 0.17 --budget 60
# train (~50 min) and compare with greedy
python -m rl.train --iters 300 --name ppo_v1 && python -m rl.evaluate 96
# benchmark (headless, ~35 min), then plot
./bench.sh && python bench_plot.py p && python bench_plot.py c
```
