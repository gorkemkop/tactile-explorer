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
| RL (next) | A learned touch policy, trained in parallel Isaac Lab environments |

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

**Open problem:** with three cubes, greedy found 2 of 3 in 60 pokes (IoU 0.60). It keeps refining the
cubes it has already found instead of exploring the rest of the table. Balancing exploration and
refinement is the motivation for the RL phase.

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
| `touch.py`, `grid_probe.py` | Earlier lessons: single touches, grid scan |

## Run

```bash
# watch one run in the Rerun viewer
python explore.py --strategy greedy --visualizer rerun
# three cubes
python explore.py --strategy greedy --visualizer rerun --cubes 0.67 -0.08 0.92 -0.04 0.82 0.17 --budget 60
# benchmark (headless, ~35 min), then plot
./bench.sh && python bench_plot.py p && python bench_plot.py c
```
