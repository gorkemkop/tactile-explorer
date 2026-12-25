"""Table clearing without the search: replays the touches of a finished gripper run, then clears the table.

Run (after ./explore.py ... --tag _gripper_m0 has written its log):
    ../env_isaaclab/bin/python clear_test.py 0          # benchmark table m0
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Clear a benchmark table from logged touches.")
parser.add_argument("--physics", default="newton_mjwarp", choices=["newton_mjwarp"])
parser.add_argument("table", type=int, choices=range(5), help="Benchmark table m0..m4 (see bench.sh).")
parser.add_argument("--log", default=None, help="Other touch log of the same table, e.g. logs/explore_rl_clear_demo.csv.")
add_launcher_args(parser)
parser.set_defaults(visualizer=["none"])
args_cli = parser.parse_args()

import csv
import sys

import isaaclab.sim as sim_utils
from isaaclab.physics import PhysicsCfg
from isaaclab.utils import instantiate, replace

from jaw_gripper import JAW_JOINTS, TCP_Z, TIP_HALF
from pick import clear_table, count_cleared, grasp_solver
from probe_robot import LOG_DIR, SAFE_Z, Robot
from scene_cfg import CUBE_POS, PROBE_RADIUS, TABLE_TOP_Z, TactileJawSceneCfg
from strategies import MultiBoxEstimate

TABLES = (((0.67, -0.08), (0.92, -0.04), (0.82, 0.17)), ((0.70, 0.15), (0.90, 0.18), (0.80, -0.05)),
          ((0.66, 0.05), (0.80, 0.05), (0.94, 0.05)), ((0.75, -0.09), (0.90, 0.10), (0.68, 0.19)),
          ((0.72, 0.00), (0.88, 0.16)))  # same as MULTI in bench.sh


def main():
    sys.stdout.reconfigure(line_buffering=True)
    cubes = TABLES[args_cli.table]
    with open(args_cli.log or LOG_DIR / f"explore_rl_gripper_m{args_cli.table}.csv") as fh:
        touches = [(float(r["x"]), float(r["y"]), float(r["height"])) for r in csv.DictReader(fh)]
    est = MultiBoxEstimate(PROBE_RADIUS)
    for t in touches:
        est.add(*t)
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        grasp_solver(physics_cfg)
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args_cli.device, physics=physics_cfg))
        cfg = TactileJawSceneCfg(num_envs=1, env_spacing=3.0)
        cfg.target.init_state.pos = (*cubes[0], CUBE_POS[2])
        for i, (x, y) in enumerate(cubes[1:], start=1):
            setattr(cfg, f"target_{i}", replace(cfg.target, prim_path=f"{{ENV_REGEX_NS}}/Target_{i}",
                                                init_state=replace(cfg.target.init_state, pos=(x, y, CUBE_POS[2]))))
        scene = instantiate(cfg)
        sim.reset()
        bot = Robot(sim, scene, None, tip_offset=TCP_Z, jaw_joints=JAW_JOINTS, flat_tip=TIP_HALF)
        bot.jaw_target[:] = 0.0
        bot.tare(tare_pos=(0.6, 0.1, SAFE_Z))
        moved = clear_table(bot, est.boxes(), touches, TABLE_TOP_Z)
        objects = [scene["target" if i == 0 else f"target_{i}"] for i in range(len(cubes))]
        for o in objects:
            print("[TRUTH] cube at", [round(v, 3) for v in o.data.root_pos_w.torch[0].tolist()])
        print(f"[RESULT] table m{args_cli.table}: robot feels {moved} moved | truth: {count_cleared(objects)} of {len(cubes)} "
              f"cubes in the drop slots, {bot.steps * bot.dt:.0f} s sim")


if __name__ == "__main__":
    main()
