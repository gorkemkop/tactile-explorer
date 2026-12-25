# Tactile Explorer

A UR10e with a wrist force/torque sensor and a probe finger finds objects on a table **by touch alone**
(no camera), keeps a belief map of what it has felt, and chooses where to touch next. With a gripper
instead of the probe, it then picks up what it found.
Built in Isaac Lab 3.0 with the Newton (MuJoCo-Warp) physics backend.

It follows on from my thesis, which used a blind serpentine sweep. The question here is how much
smarter touch planning helps.

![The arm finds three cubes by touch, then clears the table](docs/search_and_clear.gif)

*One full run, sped up: 60 touches with the closed gripper (7 min of sim time), then the arm picks up all
three cubes where it believes they are (77 s). The robot never gets the grey true positions.*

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

![Greedy vs RL on the arm, same three-cube table](docs/greedy_vs_rl_m1.gif)

*Same table, 60 touches each, replayed from the arm-sim logs. Greedy never finds the top-left cube
(IoU 0.54); the RL policy finds all three (IoU 0.77).*

Greedy stalls with several objects: it keeps refining the cubes it has already found instead of
exploring the rest of the table. RL learns that balance.

Fast env, the same 96 random tables for every method (box-fit IoU @60 pokes):

| Method | 1 cube | 2 cubes | 3 cubes | Mean |
|---|---|---|---|---|
| Random | 0.54 | 0.51 | 0.54 | 0.53 |
| Greedy | 0.94 | 0.75 | 0.64 | 0.78 |
| **RL (PPO)** | **0.99** | **0.94** | **0.82** | **0.92** |

Arm sim, same 3-cube table (`--cubes 0.67 -0.08 0.92 -0.04 0.82 0.17`):

| Method | Cubes found (poke #) | IoU @60 |
|---|---|---|
| Greedy | 2 of 3 (11, 46) | 0.58 |
| **RL** | **3 of 3 (8, 13, 33)** | **0.80** |

Arm sim, 5 multi-cube tables (`./bench.sh m greedy rl`, headless, 60 pokes each):

| Method | Cubes touched | IoU @30 | IoU @60 |
|---|---|---|---|
| Greedy | 10 of 14 (never the 3rd cube) | 0.34 | 0.59 |
| **RL** | **14 of 14** | **0.53** | **0.77** |

RL wins on every table (0.77/0.77/0.77/0.81/0.73 vs 0.57/0.54/0.56/0.58/0.70).
The same table can score differently between runs (0.80 live vs 0.77 headless) because small contact
differences change which cells the policy picks next.

**Grouping hits into objects.** Two groups of hits join when a straight line between them crosses no
miss and the joined hits still fit in a 10 cm square (the object-size prior). A line between two points
of one box stays inside it, so one cube is not split as long as no touch on it is misread as table. An earlier rule
(link hits closer than 6 cm) split one cube into two "objects" early on: in the fast env RL counted
the objects right at poke 20 only 74% of the time, now 98%, and IoU @60 rose 0.88 → 0.92.
All numbers above use the new rule (arm-sim logs rescored offline).

**Training:** 256 parallel tables, 300 PPO iterations, about 50 min on a laptop RTX 3060 (6 GB).
Reward = IoU gain per poke, so an episode's return equals its final shape accuracy.

Contact sensing: the probe tip is a 1 cm sphere. A contact is detected when the gravity-compensated
wrist force exceeds 1.5 N (debounced). Contact points are accurate to about 0.2 mm, and normals to 9-13°
(friction).

## Search and grasp with one tool

With `--grasp` the arm searches with the closed fingers of a parallel-jaw gripper, then opens them and
picks up the object it has touched most, at the centre it **estimated by touch**. It judges success from
what it can feel: the weight on the wrist and how far the jaws stayed open.

Same 5 multi-cube tables, RL policy, 60 pokes each (headless):

| Tool | Cubes touched | IoU @30 | IoU @60 | Grasps |
|---|---|---|---|---|
| Probe | 14 of 14 | 0.53 | 0.77 | - |
| Gripper | 14 of 14 | 0.62 | 0.79 | **5 of 5** |

- The policy was trained for the probe and runs on the gripper without retraining. Five tables are too
  few to call the gripper better.
- One cube is grasped per table. The estimated centre was 1-11 mm off, and the cube rose about 14 cm.
- The fingertip is flat, so the contact point is taken as the centre of pressure from force and torque.
- The gripper is a simple two-finger design (`jaw_gripper.py`). The stock Robotiq 2F-140 is a closed
  linkage that went unstable under Newton in my tests.
- The gripper runs use MuJoCo's elliptic friction cone with `impratio` 10. With the defaults, a held
  cube slipped 16 mm; now it slips about 0.5 mm.

### Clearing the table

With `--clear` the arm picks up every object it found and puts it in a column next to its base.

| Test | Cubes in the drop slots |
|---|---|
| 5 multi-cube tables, starting from the logged gripper touches (`clear_test.py`) | **14 of 14** |
| Full run, search and clear, 3 cubes (the GIF at the top) | **3 of 3** |

In an earlier full run the finger scraped down a cube's side wall and the contact point was placed on the wrong
side of the fingertip. One cube was then counted as two, and the arm went back twice for a cube it had
already moved. Two fixes, checked by replaying that run's log and tables m1 and m3 (9 of 9 cubes, no empty
grasps) and by the full run above: when torque and a strongly tilted force disagree about the side, the force decides; and boxes
centred where an object was just lifted are dropped.

### How far away can it find a cube?

`--area large` searches 70 x 100 cm, 4.4 times the training area, with the same policy. All four corners
(up to 1.21 m from the base) were touched on the arm. One gripper run per row:

| Cube at | Area | First touch | Sim time | Grasp |
|---|---|---|---|---|
| (0.80, 0.10), near middle | 40 x 40 cm | poke 2 | 13 s | ok |
| (0.96, 0.21), corner of the area | 40 x 40 cm | poke 14 | 123 s | ok |
| (1.06, 0.46), far corner | 70 x 100 cm | poke 59 | 558 s | ok |

In the fast env, one cube at a random place in the large area: RL touches it after a median of 42 pokes
(31 of 32 tables within 119 pokes), greedy after 50 (16 tables). The corner is a bad case for RL: greedy
tries the farthest points first and gets there at poke 12.

**Limits:** cubes are aligned with the table axes. Rotated cubes and other shapes
are not done yet. Cubes closer together than about 6 cm are untested: the open fingers may hit the neighbour.
Touches near an edge can still be recorded up to about 8 mm off.

## Files

| File | What |
|---|---|
| `scene_cfg.py` | UR10e on a table, probe finger or gripper, target cube(s) |
| `probe_robot.py` | Robot class: IK motion, F/T tare and gravity compensation, contact detection |
| `belief_map.py` | 3D log-odds voxel belief map |
| `strategies.py` | Serpentine, GP greedy, box and multi-box shape estimates |
| `explore.py` | Main experiment (one run), optionally followed by a grasp or by clearing the table |
| `jaw_gripper.py` | UR10e with a parallel-jaw gripper |
| `pick.py` | Grasp, lift and place, judged from wrist force and jaw opening; table clearing |
| `clear_test.py` | Table clearing from logged touches, without repeating the search |
| `grip_test.py`, `grip_lift.py` | Gripper checks: open/close, lifting a cube at a known position |
| `bench.sh`, `bench_plot.py` | Benchmark over cube positions and plot |
| `make_gif.py` | Greedy vs RL replay GIF from the logs (`python make_gif.py m1`) |
| `recorder.py`, `make_run_gif.py` | Off-screen 3D recording of a run (`--record DIR`), and the GIF at the top |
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
# search with the gripper, then grasp what was found
python explore.py --strategy rl --budget 25 --grasp --visualizer rerun
# search with the gripper, then clear the table
python explore.py --strategy rl --budget 60 --cubes 0.67 -0.08 0.92 -0.04 0.82 0.17 --clear --visualizer rerun
# far corner of the large area, stop 20 pokes after the first touch
python explore.py --strategy rl --area large --budget 120 --stop_after_hit 20 --cube_xy 1.06 0.46 --grasp --visualizer rerun
# train (~50 min) and compare with greedy
python -m rl.train --iters 300 --name ppo_v1 && python -m rl.evaluate 96
# benchmark (headless, ~35 min), then plot
./bench.sh && python bench_plot.py p && python bench_plot.py c
```
