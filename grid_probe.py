"""Lesson 4: build a belief map from touch.

The robot pokes straight down on a regular grid around the cube, row by row (a small serpentine,
like the thesis sweep). Every poke updates a 3D voxel belief map (see belief_map.py):
    - the path the tip travelled without force is carved as free space
    - the contact point marks the voxel just behind the surface as occupied
In Rerun the map grows live: red boxes = occupied voxels, green dots = known free space.

Run (open the printed URL, usually http://127.0.0.1:9090):
    ~/isaac_ws/env_isaaclab/bin/python ~/isaac_ws/tactile_explorer/grid_probe.py --visualizer rerun --no_plot
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Serpentine grid of pokes that builds a voxel belief map.")
parser.add_argument("--physics", default="newton_mjwarp", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--spacing", type=float, default=0.04, help="Distance between pokes [m].")
parser.add_argument("--history", action="store_true",
                    help="Rerun: keep every robot pose for timeline scrubbing (much slower). The map keeps its history anyway.")
parser.add_argument("--keep_open", action="store_true", help="Keep the viewer open at the end.")
parser.add_argument("--no_plot", action="store_true", help="Disable the live force plot window.")
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()

import sys
import time

import torch

import isaaclab.sim as sim_utils
from isaaclab.physics import PhysicsCfg
from isaaclab.utils import instantiate

from belief_map import BeliefMap
from probe_robot import FORCE_THRESHOLD, LOG_DIR, MOVE_SPEED, PROBE_SPEED, SAFE_Z, ForcePlot, Robot, fmt, \
    register_live_plots, rerun_cfgs
from scene_cfg import CUBE_POS, CUBE_SIZE, PROBE_RADIUS, TABLE_TOP_Z, TactileSceneCfg

# Map volume: a 40 x 40 x 16 cm box sitting on the table, around the cube. The table top is the
# map's floor, so table contacts fall just outside the map and are ignored (the table is known).
MAP_LO = (0.60, -0.10, TABLE_TOP_Z)
MAP_HI = (1.00, 0.30, TABLE_TOP_Z + 0.16)
VOXEL = 0.01
HOVER_Z = TABLE_TOP_Z + 0.14   # tip height between pokes: 6 cm above the cube top
POKE_DEPTH = TABLE_TOP_Z - 0.01  # poke goal is below the table top, so every poke ends in a contact


def use_rerun():
    v = args_cli.visualizer
    return "rerun" in [str(x) for x in (v if isinstance(v, (list, tuple)) else [v])]


def main():
    sys.stdout.reconfigure(line_buffering=True)
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=0.005, device=args_cli.device, physics=physics_cfg,
            visualizer_cfgs=rerun_cfgs(args_cli.visualizer, "grid_probe.rrd", history=args_cli.history)))
        sim.set_camera_view(eye=(1.6, 1.2, 1.0), target=(0.8, 0.1, 0.45))
        scene = instantiate(TactileSceneCfg(num_envs=1, env_spacing=3.0))
        sim.reset()

        rr = None
        if use_rerun():
            import rerun as rr

        plot = None if args_cli.no_plot else ForcePlot(threshold=FORCE_THRESHOLD)
        bot = Robot(sim, scene, plot)
        register_live_plots(sim, bot)
        dev = sim.device
        bmap = BeliefMap(MAP_LO, MAP_HI, VOXEL, device=dev)
        truth = bmap.true_occupancy_box(CUBE_POS, CUBE_SIZE)  # for scoring only, never used by the robot
        print(f"[MAP] {bmap.shape} voxels of {VOXEL * 100:.0f} cm, cube fills {int(truth.sum())} of them")

        bot.tare(tare_pos=(0.6, 0.1, SAFE_Z))

        # Poke positions: serpentine over the map, offset so pokes don't land exactly on the cube's edges.
        s = args_cli.spacing
        xs = torch.arange(MAP_LO[0] + 0.10, MAP_HI[0] - 0.09, s).tolist()
        ys = torch.arange(MAP_LO[1] + 0.10, MAP_HI[1] - 0.09, s).tolist()
        pokes = [(x, y) for i, x in enumerate(xs) for y in (ys if i % 2 == 0 else ys[::-1])]
        print(f"[PLAN] {len(xs)} x {len(ys)} = {len(pokes)} pokes, {s * 100:.0f} cm apart")

        # Go to the first hover point via the safe height.
        bot.go_to((pokes[0][0], pokes[0][1], SAFE_Z), MOVE_SPEED)
        wall0 = time.time()
        contacts = []
        for k, (x, y) in enumerate(pokes, 1):
            hover = torch.tensor((x, y, HOVER_Z), device=dev)
            p0 = bot.tip_pos().clone()
            bot.go_to(hover, MOVE_SPEED)
            bmap.mark_free_segment(p0, bot.tip_pos().clone(), PROBE_RADIUS)  # travel was force-free too

            p0 = bot.tip_pos().clone()
            _, c = bot.go_to((x, y, POKE_DEPTH), PROBE_SPEED, stop_on_contact=True)
            p1 = bot.tip_pos().clone()
            bmap.mark_free_segment(p0, p1, PROBE_RADIUS)
            hit = None
            if c is not None:
                hit = bmap.mark_contact(c["point"], c["normal"])
                contacts.append(c["point"].cpu())
            what = "object" if hit is not None else ("table" if c is not None else "nothing")
            st = bmap.stats(truth)
            print(f"[{k:2d}/{len(pokes)}] poke ({x:.2f}, {y:.2f}) -> {what:6s}"
                  + (f" at z={c['point'][2]:.3f}" if c is not None else "")
                  + f" | found {st['true_occupied_found']}, false {st['false_occupied']}, unknown {st['unknown_%']:.1f}%")

            if rr is not None:
                bmap.log_rerun(rr)
                rr.log("belief/contacts", rr.Points3D(torch.stack(contacts).numpy(), radii=0.003,
                                                      colors=[[20, 20, 20]]))
            p0 = bot.tip_pos().clone()
            bot.go_to(hover, MOVE_SPEED)  # back up before moving sideways (also force-free)
            bmap.mark_free_segment(p0, bot.tip_pos().clone(), PROBE_RADIUS)

        here = bot.tip_pos()
        bot.go_to((here[0], here[1], SAFE_Z), MOVE_SPEED)
        st = bmap.stats(truth)
        print(f"[DONE] {len(pokes)} pokes, {bot.steps * bot.dt:.0f} s sim time, {time.time() - wall0:.0f} s wall time")
        print(f"[DONE] {st}")

        LOG_DIR.mkdir(exist_ok=True)
        torch.save({"L": bmap.L.cpu(), "lo": MAP_LO, "voxel": VOXEL}, LOG_DIR / "belief_map.pt")
        print(f"[DONE] map saved to {LOG_DIR / 'belief_map.pt'}")
        if plot is not None:
            plot.save(LOG_DIR / "grid_force.png", LOG_DIR / "grid_force.csv")

        if args_cli.keep_open:
            park = bot.tip_pos().clone()
            while sim.is_running():
                bot.go_to(park, MOVE_SPEED, max_time=bot.dt)


if __name__ == "__main__":
    main()
