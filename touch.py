"""Lesson 3: gravity-compensated F/T, probe tip, contact point + surface normal.

The robot touches the cube three times (top, +x side, +y side). For every touch it reports
where the contact happened and which way the touched surface faces, and compares that with
the ground truth from the simulator.

Run:
    ~/isaac_ws/env_isaaclab/bin/python ~/isaac_ws/tactile_explorer/touch.py
    # 3D view + force curves in one place (open the printed URL, usually http://127.0.0.1:9090):
    ~/isaac_ws/env_isaaclab/bin/python ~/isaac_ws/tactile_explorer/touch.py --visualizer rerun --no_plot
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Three gravity-compensated touches on the cube.")
parser.add_argument("--physics", default="newton_mjwarp", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--keep_open", action="store_true", help="Keep the viewer open after the touches.")
parser.add_argument("--no_plot", action="store_true", help="Disable the live force plot window.")
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()

import sys
import torch

import isaaclab.sim as sim_utils
from isaaclab.physics import PhysicsCfg
from isaaclab.utils import instantiate

from probe_robot import FORCE_THRESHOLD, LOG_DIR, MOVE_SPEED, PROBE_SPEED, SAFE_Z, ForcePlot, Robot, fmt, \
    register_live_plots, rerun_cfgs
from scene_cfg import CUBE_POS, CUBE_SIZE, TactileSceneCfg

def main():
    sys.stdout.reconfigure(line_buffering=True)  # print lines immediately, even through a pipe
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=0.005, device=args_cli.device, physics=physics_cfg, visualizer_cfgs=rerun_cfgs(args_cli.visualizer, "touch.rrd")))
        sim.set_camera_view(eye=(1.6, 1.2, 1.0), target=(0.8, 0.1, 0.45))
        scene = instantiate(TactileSceneCfg(num_envs=1, env_spacing=3.0))
        sim.reset()

        plot = None if args_cli.no_plot else ForcePlot(threshold=FORCE_THRESHOLD)
        bot = Robot(sim, scene, plot)
        register_live_plots(sim, bot)
        cx, cy, cz = CUBE_POS
        bot.tare(tare_pos=(cx - 0.2, cy, SAFE_Z))  # tare in free air, away from the cube
        h = CUBE_SIZE / 2
        mid_z = cz  # tip height for side touches: middle of the cube's side face
        # Each touch: (name, start point of the tip, direction to move, true contact point, true normal)
        touches = [
            ("top", (cx, cy, cz + h + 0.06), (0, 0, -1), (cx, cy, cz + h), (0, 0, 1)),
            ("+x side", (cx + h + 0.06, cy, mid_z), (-1, 0, 0), (cx + h, cy, mid_z), (1, 0, 0)),
            ("+y side", (cx, cy + h + 0.06, mid_z), (0, -1, 0), (cx, cy + h, mid_z), (0, 1, 0)),
        ]
        cube = scene["target"]
        dev = sim.device

        for name, start, direction, true_pt, true_n in touches:
            start = torch.tensor(start, device=dev)
            # Travel: up to safe height, across, down to the start point
            here = bot.tip_pos()
            bot.go_to((here[0], here[1], SAFE_Z), MOVE_SPEED)
            bot.go_to((start[0], start[1], SAFE_Z), MOVE_SPEED)
            bot.go_to(start, MOVE_SPEED)

            # Probe: move up to 15 cm along the direction, stop on contact
            cube_before = cube.data.root_pos_w.torch[0].clone()
            goal = start + 0.15 * torch.tensor(direction, dtype=torch.float32, device=dev)
            _, c = bot.go_to(goal, PROBE_SPEED, stop_on_contact=True)
            if c is None:
                print(f"[{name}] no contact found")
                continue

            true_pt = torch.tensor(true_pt, device=dev)
            true_n = torch.tensor(true_n, dtype=torch.float32, device=dev)
            # Error along the normal is what matters: sliding along a flat face doesn't change the surface.
            depth_err = torch.dot(c["point"] - true_pt, true_n).item()
            angle_err = torch.rad2deg(torch.acos(torch.dot(c["normal"], true_n).clamp(-1, 1))).item()
            moved = (cube.data.root_pos_w.torch[0] - cube_before).norm().item()
            print(f"[{name}] |F|={c['force'].norm():.2f} N  point={fmt(c['point'])}  normal={fmt(c['normal'], 2)}")
            print(f"[{name}] surface error {depth_err * 1000:+.1f} mm, normal error {angle_err:.1f} deg, "
                  f"cube moved {moved * 1000:.1f} mm")

            # Back off along the reverse direction before travelling on
            back = bot.tip_pos() - 0.04 * torch.tensor(direction, dtype=torch.float32, device=dev)
            bot.go_to(back, MOVE_SPEED)

        here = bot.tip_pos()
        bot.go_to((here[0], here[1], SAFE_Z), MOVE_SPEED)
        print(f"[DONE] {bot.steps} sim steps")

        if plot is not None:
            LOG_DIR.mkdir(exist_ok=True)
            plot.save(LOG_DIR / "touch_force.png", LOG_DIR / "touch_force.csv")
            print(f"[DONE] force plot saved to {LOG_DIR / 'touch_force.png'}")

        if args_cli.keep_open:
            park = bot.tip_pos().clone()
            while sim.is_running():
                bot.go_to(park, MOVE_SPEED, max_time=bot.dt)  # hold with the IK, so the arm doesn't sag


if __name__ == "__main__":
    main()
