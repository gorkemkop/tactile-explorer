"""Lesson 5: blind sweep vs active touch. Same robot, same budget of pokes, two ways to choose them.

    --strategy serpentine : row-by-row grid, 4 cm apart (the thesis baseline)
    --strategy greedy     : poke where a GP height map is least sure about "object or table" (strategies.py)

Every poke feeds the same two models: the 3D voxel belief map (belief_map.py, for the picture) and
the GP height map (strategies.py, decides where to poke) and a box fit (BoxEstimate, the reported shape;
edge contacts, detected from a tilted force, pin its sides). Score = IoU between the fitted box and the
cube's true footprint (iou_gp in the CSV keeps the old, smooth GP shape for comparison). Results go to logs/explore_<strategy>.csv.

Run with the Rerun desktop window (opens by itself):
    ~/isaac_ws/env_isaaclab/bin/python ~/isaac_ws/tactile_explorer/explore.py --strategy greedy --visualizer rerun
Headless benchmark:
    ~/isaac_ws/env_isaaclab/bin/python ~/isaac_ws/tactile_explorer/explore.py --strategy serpentine --visualizer none
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Tactile exploration: serpentine vs greedy.")
parser.add_argument("--physics", default="newton_mjwarp", choices=["isaacsim_physx", "newton_mjwarp"])
parser.add_argument("--strategy", default="greedy", choices=["serpentine", "greedy", "rl"])
parser.add_argument("--policy", default="rl/checkpoints/ppo_v1_best.pt", help="RL checkpoint (--strategy rl).")
parser.add_argument("--search", default="spread", choices=["spread", "nearest"],
                    help="Greedy before the first hit: spread out (farthest point) or nearest cell (old).")
parser.add_argument("--budget", type=int, default=36, help="Number of pokes.")
parser.add_argument("--stop_after_hit", type=int, default=None,
                    help="End the search this many pokes after the first touch on an object (default: use the whole budget).")
parser.add_argument("--cube_xy", type=float, nargs=2, default=None, help="Move the cube (x y) for benchmarks.")
parser.add_argument("--cubes", type=float, nargs="+", default=None,
                    help="Several cubes: x1 y1 x2 y2 ... Uses the large 40 cm poke area and one box per object.")
parser.add_argument("--area", default="normal", choices=["normal", "large"],
                    help="large: 70 x 100 cm, about as far as the arm reaches with the tool pointing down.")
parser.add_argument("--tag", default="", help="Suffix for the result CSV, e.g. a run number.")
parser.add_argument("--use_edges", action="store_true",
                    help="Let tilted-force edge contacts pin the box sides (off: too noisy so far, see strategies.py).")
parser.add_argument("--tool", default="probe", choices=["probe", "gripper"],
                    help="gripper: touch with the closed parallel-jaw fingers instead of the probe.")
parser.add_argument("--grasp", action="store_true",
                    help="After the search, pick up the best-known object at its ESTIMATED position (implies --tool gripper).")
parser.add_argument("--clear", action="store_true",
                    help="After the search, pick up every object found and put it aside (implies --tool gripper).")
parser.add_argument("--record", default=None, metavar="DIR", help="Save 3D frames of the run here (see recorder.py).")
parser.add_argument("--keep_open", action="store_true", help="Keep the sim running at the end.")
parser.add_argument("--no_window", action="store_true", help="With Rerun: don't open the desktop window.")
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()
if args_cli.grasp and args_cli.clear:
    parser.error("--grasp picks one object, --clear picks all: choose one")
if args_cli.grasp or args_cli.clear:
    args_cli.tool = "gripper"

import csv
import sys
import time

import torch

import isaaclab.sim as sim_utils
from isaaclab.physics import PhysicsCfg
from isaaclab.utils import instantiate, replace

from belief_map import BeliefMap
from probe_robot import LOG_DIR, MOVE_SPEED, PROBE_SPEED, SAFE_Z, Robot, open_rerun_window, register_live_plots, \
    rerun_cfgs
from scene_cfg import CUBE_POS, CUBE_SIZE, PROBE_RADIUS, TABLE_TOP_Z, TactileJawSceneCfg, TactileSceneCfg
from strategies import EDGE_PAD, HIT_HEIGHT, BoxEstimate, HeightGP, MultiBoxEstimate, edge_direction, serpentine

MAP_LO, MAP_HI, VOXEL = (0.60, -0.10, TABLE_TOP_Z), (1.00, 0.30, TABLE_TOP_Z + 0.16), 0.01
AREA_LO, AREA_HI = (0.68, -0.02), (0.92, 0.22)  # where pokes may go (same for both strategies)
SERP_LO, SERP_HI = (0.70, 0.0), (0.90, 0.20)
if args_cli.cubes or args_cli.strategy == "rl":  # several objects need more room: 40 x 40 cm (RL was trained on it)
    MAP_LO, MAP_HI = (0.56, -0.19, TABLE_TOP_Z), (1.04, 0.29, TABLE_TOP_Z + 0.16)
    AREA_LO, AREA_HI = (0.60, -0.15), (1.00, 0.25)
    SERP_LO, SERP_HI = (0.62, -0.13), (0.98, 0.23)
if args_cli.area == "large":  # far corners are 1.21 m from the base; the gripper reaches 1.26 m at travel height
    MAP_LO, MAP_HI = (0.36, -0.54, TABLE_TOP_Z), (1.14, 0.54, TABLE_TOP_Z + 0.16)
    AREA_LO, AREA_HI = (0.40, -0.50), (1.10, 0.50)
    SERP_LO, SERP_HI = (0.42, -0.48), (1.08, 0.48)
HOVER_Z = TABLE_TOP_Z + 0.14
POKE_DEPTH = TABLE_TOP_Z - 0.01


def main():
    sys.stdout.reconfigure(line_buffering=True)
    use_rerun = "rerun" in [str(v) for v in (args_cli.visualizer if isinstance(args_cli.visualizer, (list, tuple))
                                             else [args_cli.visualizer])]
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        if args_cli.tool == "gripper":
            from jaw_gripper import JAW_JOINTS, TCP_Z, TIP_HALF
            from pick import clear_table, count_cleared, grasp_solver, grasp_target, pick
            grasp_solver(physics_cfg)
        if args_cli.record:
            physics_cfg.load_visual_shapes = True  # otherwise headless runs skip the arm's meshes
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=0.005, device=args_cli.device, physics=physics_cfg,
            visualizer_cfgs=rerun_cfgs(args_cli.visualizer, f"explore_{args_cli.strategy}.rrd", history=False)))
        sim.set_camera_view(eye=(1.6, 1.2, 1.0), target=(0.8, 0.1, 0.45))
        scene_cfg = (TactileJawSceneCfg if args_cli.tool == "gripper" else TactileSceneCfg)(num_envs=1, env_spacing=3.0)
        cube_pos = CUBE_POS
        if args_cli.cube_xy is not None:
            cube_pos = (args_cli.cube_xy[0], args_cli.cube_xy[1], CUBE_POS[2])
            scene_cfg.target.init_state.pos = cube_pos
        cubes_xy = [cube_pos[:2]]
        if args_cli.cubes:
            c = args_cli.cubes
            cubes_xy = [(c[i], c[i + 1]) for i in range(0, len(c) - 1, 2)]
            scene_cfg.target.init_state.pos = (*cubes_xy[0], CUBE_POS[2])
            for i, (x, y) in enumerate(cubes_xy[1:], start=1):  # copies of the first cube
                setattr(scene_cfg, f"target_{i}", replace(
                    scene_cfg.target, prim_path=f"{{ENV_REGEX_NS}}/Target_{i}",
                    init_state=replace(scene_cfg.target.init_state, pos=(x, y, CUBE_POS[2]))))
        scene = instantiate(scene_cfg)
        sim.reset()
        rr = None
        if use_rerun:
            import rerun as rr
            if not args_cli.no_window:
                open_rerun_window()

        if args_cli.tool == "gripper":
            bot = Robot(sim, scene, None, tip_offset=TCP_Z, jaw_joints=JAW_JOINTS, flat_tip=TIP_HALF)
            bot.jaw_target[:] = 0.0  # closed fingers = the probe
        else:
            bot = Robot(sim, scene, None)
        register_live_plots(sim, bot)
        dev = sim.device
        bmap = BeliefMap(MAP_LO, MAP_HI, VOXEL, device=dev)
        gp = HeightGP(AREA_LO, AREA_HI, cell=0.01, device=dev)  # smooth height guess: decides where to poke
        # sharp box fit: the reported shape (one box per object when there are several)
        box = MultiBoxEstimate(PROBE_RADIUS) if args_cli.cubes else BoxEstimate(PROBE_RADIUS)
        if args_cli.strategy == "rl":
            # The trained policy sees the same belief image as in training (rl/touch_env.py), built from
            # the real contacts of this run.
            from pathlib import Path as _P

            from rl.policy import ActorCritic
            from rl.touch_env import TouchEnv
            rl_env = TouchEnv(1, max(60, args_cli.budget), dev, lo=AREA_LO, hi=AREA_HI)
            rl_net = ActorCritic().to(dev)
            rl_net.load_state_dict(torch.load(_P(__file__).parent / args_cli.policy, map_location=dev))
            rl_net.eval()
            rl_env.reset_all()
        # Ground truth, for scoring only: footprint of all cubes on the GP grid.
        truth = torch.zeros(len(gp.cells), dtype=torch.bool, device=dev)
        for cx, cy in cubes_xy:
            truth |= ((gp.cells[:, 0] - cx).abs() <= CUBE_SIZE / 2) & ((gp.cells[:, 1] - cy).abs() <= CUBE_SIZE / 2)

        bot.tare(tare_pos=(0.6, 0.1, SAFE_Z))
        plan = serpentine(SERP_LO, SERP_HI, 0.04)
        budget = min(args_cli.budget, len(plan)) if args_cli.strategy == "serpentine" else args_cli.budget
        print(f"[PLAN] strategy={args_cli.strategy}, {budget} pokes")

        here_xy = (AREA_LO[0], 0.1 if not args_cli.cubes else (AREA_LO[1] + AREA_HI[1]) / 2)
        bot.go_to((here_xy[0], here_xy[1], SAFE_Z), MOVE_SPEED)
        rec = None
        if args_cli.record:
            from recorder import Recorder
            rec = Recorder(bot, args_cli.record)
        rows, wall0, t0 = [], time.time(), bot.steps
        contacts = []
        for k in range(budget):
            if args_cli.strategy == "serpentine":
                x, y = plan[k]
            elif args_cli.strategy == "rl":
                with torch.no_grad():
                    dist, _ = rl_net(rl_env.obs(), rl_env.action_mask())
                cell = int(dist.probs.argmax(-1))
                x, y = rl_env.cells[cell].tolist()
            else:
                x, y = gp.next_poke(here_xy, spread=args_cli.search == "spread")[0]
            if rr is not None:
                rr.log("explore/next_poke", rr.Points3D([[x, y, HOVER_Z]], radii=0.008, colors=[[255, 79, 0]]))

            hover = torch.tensor((x, y, HOVER_Z), device=dev)
            p0 = bot.tip_pos().clone()
            bot.go_to(hover, MOVE_SPEED)
            bmap.mark_free_segment(p0, bot.tip_pos().clone(), PROBE_RADIUS)
            p0 = bot.tip_pos().clone()
            _, c = bot.go_to((x, y, POKE_DEPTH), PROBE_SPEED, stop_on_contact=True)
            bmap.mark_free_segment(p0, bot.tip_pos().clone(), PROBE_RADIUS)

            normal, edge = (0.0, 0.0, 1.0), None
            if c is not None:
                bmap.mark_contact(c["point"], c["normal"])
                contacts.append(c["point"].cpu())
                px, py, pz = c["point"].tolist()
                height = max(pz - TABLE_TOP_Z, 0.0)
                normal = c["normal"].tolist()
            else:
                px, py, height = x, y, 0.0
                print(f"[WARN] poke {k + 1} felt nothing, not even the table (out of reach?), counted as empty")
            # edge = tilted force on a hit. Always logged; used only with --use_edges.
            edge = edge_direction(normal) if height > HIT_HEIGHT else None
            box.add(px, py, height, normal if args_cli.use_edges else None)
            gp.add(px, py, height)  # the GP learns from where the contact really was
            if args_cli.strategy == "rl":  # tell the policy what this poke felt
                rl_env.pts[0, k] = torch.tensor((px, py), device=dev)
                rl_env.hit[0, k] = height > HIT_HEIGHT
                rl_env.used[0, k] = True
                rl_env.visited[0, cell] = True
                rl_env.t[0] = k + 1
            if edge is not None and args_cli.use_edges:
                # A tilted force says "the edge is right here, facing this way": tell the GP with one
                # sample just inside (object height) and one just outside (table).
                gp.add(px - EDGE_PAD * edge[0], py - EDGE_PAD * edge[1], height)
                gp.add(px + EDGE_PAD * edge[0], py + EDGE_PAD * edge[1], 0.0)
            pred = box.footprint(gp.cells)
            iou = ((pred & truth).sum() / (pred | truth).sum()).item()
            n_obj = len(box.groups()) if args_cli.cubes else int(bool(box.hits))
            sim_t = (bot.steps - t0) * bot.dt
            rows.append({"poke": k + 1, "x": round(px, 4), "y": round(py, 4), "height": round(height, 4),
                         "nx": round(normal[0], 3), "ny": round(normal[1], 3), "nz": round(normal[2], 3),
                         "edge": int(edge is not None), "sim_time_s": round(sim_t, 2), "iou": round(iou, 3),
                         "iou_gp": round(gp.iou(truth), 3), "objects": n_obj})
            print(f"[{k + 1:2d}/{budget}] poke ({x:.2f}, {y:.2f}) height {height * 100:4.1f} cm{' EDGE' if edge else '     '} | "
                  f"IoU {iou:.2f} | objects {n_obj} | sim {sim_t:5.1f} s")

            if rec is not None:
                rec.touch((px, py, TABLE_TOP_Z + height), height > HIT_HEIGHT)
            if rr is not None:
                bmap.log_rerun(rr)
                rr.log("belief/contacts", rr.Points3D(torch.stack(contacts).numpy(), radii=0.003, colors=[[20, 20, 20]]))
                fp = gp.cells[pred].cpu()
                if len(fp):
                    z = torch.full((len(fp), 1), TABLE_TOP_Z + 0.001)
                    rr.log("explore/estimated_shape", rr.Boxes3D(centers=torch.cat([fp, z], 1).numpy(),
                                                                 half_sizes=[[0.005, 0.005, 0.001]],
                                                                 colors=[[40, 120, 255, 160]], fill_mode="solid"))
            p0 = bot.tip_pos().clone()
            bot.go_to(hover, MOVE_SPEED)
            bmap.mark_free_segment(p0, bot.tip_pos().clone(), PROBE_RADIUS)
            here_xy = (x, y)
            first = next((r["poke"] for r in rows if r["height"] > HIT_HEIGHT), None)
            if args_cli.stop_after_hit is not None and first and k + 1 >= first + args_cli.stop_after_hit:
                break

        LOG_DIR.mkdir(exist_ok=True)
        name = args_cli.strategy + ("-nearest" if args_cli.strategy == "greedy" and args_cli.search == "nearest" else "")
        out = LOG_DIR / f"explore_{name}{args_cli.tag}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"[DONE] {args_cli.strategy}: final IoU {rows[-1]['iou']:.2f} after {len(rows)} pokes, "
              f"{rows[-1]['sim_time_s']:.0f} s sim, {time.time() - wall0:.0f} s wall -> {out}")

        boxes = [b for b in (box.boxes() if args_cli.cubes else [box]) if b.hits]
        touches = [(r["x"], r["y"], r["height"]) for r in rows]
        if rec is not None:
            rec.stage = "clear" if args_cli.clear else "grasp"
        if args_cli.clear:
            t1 = bot.steps
            moved = clear_table(bot, boxes, touches, TABLE_TOP_Z)
            real = count_cleared([scene["target" if i == 0 else f"target_{i}"] for i in range(len(cubes_xy))])
            print(f"[CLEAR] robot feels: moved {moved} of {len(boxes)} found, {(bot.steps - t1) * bot.dt:.0f} s sim | "
                  f"truth: {real} of {len(cubes_xy)} cubes in the drop slots")
        if args_cli.grasp:
            if not boxes:
                print("[GRASP] nothing found, nothing to pick")
            else:
                gx, gy, top, w, l = grasp_target(max(boxes, key=lambda b: len(b.hits)), touches)
                # truth, for scoring only
                ti = min(range(len(cubes_xy)), key=lambda i: (cubes_xy[i][0] - gx) ** 2 + (cubes_xy[i][1] - gy) ** 2)
                obj = scene["target" if ti == 0 else f"target_{ti}"]
                before = obj.data.root_pos_w.torch[0].clone()
                err = ((before[0] - gx) ** 2 + (before[1] - gy) ** 2).sqrt().item()
                print(f"[GRASP] estimated centre ({gx:.3f}, {gy:.3f}), size {w * 100:.1f} x {l * 100:.1f} cm, "
                      f"centre error {err * 1000:.0f} mm")
                res = pick(bot, gx, gy, TABLE_TOP_Z + top)
                rise = (obj.data.root_pos_w.torch[0] - before)[2].item()
                print(f"[GRASP] robot feels: {'HOLDING' if res['ok'] else 'FAILED (' + res['why'] + ')'}, weight {res['weight']:.2f} N, "
                      f"width {res['opening'] * 100:.1f} cm | truth: object rose {rise * 100:.1f} cm")

        if rec is not None:
            rec.close()
        if args_cli.keep_open:
            park = bot.tip_pos().clone()
            while sim.is_running():
                bot.go_to(park, MOVE_SPEED, max_time=bot.dt)


if __name__ == "__main__":
    main()
