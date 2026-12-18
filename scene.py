"""Lesson 1: UR10e + table + hidden object + wrist F/T sensor.

Run:
    ~/isaac_ws/env_isaaclab/bin/python ~/isaac_ws/tactile_explorer/scene.py
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Tactile explorer scene.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--max_steps", type=int, default=-1, help="Negative = run forever.")
parser.add_argument("--physics", default="newton_mjwarp", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()

# Isaac Lab modules are imported only after the launcher args are parsed.
import isaaclab.sim as sim_utils
from isaaclab.physics import PhysicsCfg
from isaaclab.utils import instantiate

from scene_cfg import TactileSceneCfg


def run(sim, scene):
    robot, ft = scene["robot"], scene["ft"]
    wrist_idx = ft.find_bodies("wrist_3_link")[0][0]
    print(f"[INFO] Robot bodies: {robot.body_names}")
    print(f"[INFO] Joints: {robot.joint_names}")

    dt = sim.get_physics_dt()
    count = 0
    while sim.is_running() and (args_cli.max_steps < 0 or count < args_cli.max_steps):
        # Hold the arm at its default pose.
        robot.set_joint_position_target_index(target=robot.data.default_joint_pos.torch)
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)
        count += 1

        if count % 100 == 0:
            f = ft.data.force.torch[0, wrist_idx]
            t = ft.data.torque.torch[0, wrist_idx]
            print(f"[F/T] step={count}  F=[{f[0]:+.2f} {f[1]:+.2f} {f[2]:+.2f}] N  "
                  f"T=[{t[0]:+.3f} {t[1]:+.3f} {t[2]:+.3f}] Nm")


def main():
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args_cli.device, physics=physics_cfg))
        sim.set_camera_view(eye=(2.2, 2.2, 1.6), target=(0.6, 0.0, 0.4))
        scene = instantiate(TactileSceneCfg(num_envs=args_cli.num_envs, env_spacing=3.0))
        sim.reset()
        print("[INFO] Scene ready.")
        run(sim, scene)


if __name__ == "__main__":
    main()
