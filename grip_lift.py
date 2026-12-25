"""Phase 7, first grasp: parallel-jaw gripper picks the cube at its known pose and lifts it 15 cm.

Checks: does the cube rise with the hand (no slip), and does the wrist F/T feel its weight?

Run (headless):  ~/isaac_ws/env_isaaclab/bin/python grip_lift.py --visualizer none
Watch it:        ... grip_lift.py --visualizer rerun
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Grip the cube and lift it.")
parser.add_argument("--physics", default="newton_mjwarp", choices=["newton_mjwarp"])
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()

import sys

import isaaclab.sim as sim_utils
from isaaclab.physics import PhysicsCfg
from isaaclab.utils import instantiate

from jaw_gripper import JAW_JOINTS, JAW_STROKE, TCP_Z
from pick import APPROACH_SPEED, GRIP_DEPTH, grasp_solver, hold, pick
from probe_robot import MOVE_SPEED, SAFE_Z, Robot, fmt, open_rerun_window, register_live_plots, rerun_cfgs
from scene_cfg import CUBE_POS, CUBE_SIZE, TABLE_TOP_Z, TactileJawSceneCfg

def main():
    sys.stdout.reconfigure(line_buffering=True)
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        grasp_solver(physics_cfg)
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=0.005, device=args_cli.device, physics=physics_cfg,
            visualizer_cfgs=rerun_cfgs(args_cli.visualizer, "grip_lift.rrd")))
        sim.set_camera_view(eye=(1.5, 0.9, 0.9), target=(0.8, 0.1, 0.5))
        scene = instantiate(TactileJawSceneCfg(num_envs=1, env_spacing=3.0))
        sim.reset()
        if "rerun" in str(args_cli.visualizer):
            open_rerun_window()
        bot = Robot(sim, scene, tip_offset=TCP_Z, jaw_joints=JAW_JOINTS)
        register_live_plots(sim, bot)
        cube = scene["target"]
        cx, cy, _ = CUBE_POS
        top = TABLE_TOP_Z + CUBE_SIZE
        bot.jaw_target[:] = JAW_STROKE
        bot.tare(tare_pos=(cx, cy, SAFE_Z))
        cube0 = cube.data.root_pos_w.torch[0].clone()
        res = pick(bot, cx, cy, top)
        cube1 = cube.data.root_pos_w.torch[0]
        slip = res.get("hand_rise", 0.0) - (cube1[2] - cube0[2]).item()  # hand went up, cube did not follow
        print(f"[RESULT] {'GRASP OK' if res['ok'] else 'GRASP FAILED: ' + res['why']}: cube rose "
              f"{(cube1[2] - cube0[2]) * 100:.1f} cm, slip {slip * 1000:+.1f} mm, weight {res['weight']:.2f} N, "
              f"width {res['opening'] * 100:.2f} cm")

        # Put it back and let go
        bot.go_to((cx, cy, top - GRIP_DEPTH + 0.002), APPROACH_SPEED)
        bot.jaw_target[:] = JAW_STROKE
        hold(bot, 0.5)
        bot.go_to((cx, cy, SAFE_Z), MOVE_SPEED)
        print(f"[DONE] cube back at {fmt(cube.data.root_pos_w.torch[0])}")


if __name__ == "__main__":
    main()
