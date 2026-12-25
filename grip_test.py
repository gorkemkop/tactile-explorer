"""Phase 7: does the UR10e + parallel-jaw gripper (jaw_gripper.py) behave under Newton (MuJoCo-Warp)?

(The Robotiq 2F-140 failed this test: NaN within 2.3 s, see jaw_gripper.py.)

The arm holds still; the gripper closes, holds, opens. Prints finger joint tracking, jaw gap and
the largest joint speed, and stops on NaN.

Run (headless):  ~/isaac_ws/env_isaaclab/bin/python grip_test.py
Watch it:        ... grip_test.py --visualizer rerun
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Gripper open/close test.")
parser.add_argument("--physics", default="newton_mjwarp", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
parser.set_defaults(visualizer=[])
args_cli = parser.parse_args()

import sys

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.physics import PhysicsCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, instantiate, replace

from jaw_gripper import JAW_JOINTS, JAW_STROKE, UR10E_JAW_CFG as GRIP_CFG
from probe_robot import rerun_cfgs
from scene_cfg import TABLE_POS, TABLE_SIZE, TABLE_TOP_Z

DT = 0.005


@configclass
class GripSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=3000.0))
    robot = replace(
        GRIP_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=replace(GRIP_CFG.init_state, pos=(0.0, 0.0, TABLE_TOP_Z),
                           joint_pos={**GRIP_CFG.init_state.joint_pos, "shoulder_pan_joint": 0.0}),
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(size=TABLE_SIZE, collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.35, 0.25))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_POS),
    )


def main():
    sys.stdout.reconfigure(line_buffering=True)
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=DT, device=args_cli.device, physics=physics_cfg,
            visualizer_cfgs=rerun_cfgs(args_cli.visualizer, "grip_test.rrd")))
        sim.set_camera_view(eye=(1.4, 1.0, 1.0), target=(0.6, 0.0, 0.6))
        scene = instantiate(GripSceneCfg(num_envs=1, env_spacing=3.0))
        sim.reset()
        r = scene["robot"]
        print("joints:", r.joint_names)
        print("bodies:", r.body_names)
        jj = [r.joint_names.index(n) for n in JAW_JOINTS]
        target = r.data.default_joint_pos.torch.clone()
        phases = [("settle", 1.0, JAW_STROKE), ("close", 1.5, 0.0), ("open", 1.5, JAW_STROKE)]
        t = 0.0
        for name, dur, goal in phases:
            target[0, jj] = goal
            n = int(dur / DT)
            for k in range(n):
                r.set_joint_position_target_index(target=target)
                scene.write_data_to_sim()
                sim.step(render=k % 4 == 0)
                scene.update(DT)
                t += DT
                q = r.data.joint_pos.torch[0]
                if not torch.isfinite(q).all():
                    print(f"NaN at t={t:.2f}s ({name})")
                    return
                if k % 50 == 0 or k == n - 1:
                    v = r.data.joint_vel.torch[0].abs(); vmax = v.max().item(); vj = r.joint_names[v.argmax().item()]
                    arm_err = (q[:6] - target[0, :6]).abs().max().item()
                    print(f"t={t:4.2f} {name:6s} left={q[jj[0]] * 100:5.2f} right={q[jj[1]] * 100:5.2f} cm"
                          f" (goal {goal * 100:.1f})  opening={(q[jj[0]] + q[jj[1]]) * 100:5.1f} cm"
                          f"  |v|max={vmax:6.2f} ({vj})  arm err={arm_err:.4f} rad")
        print("done")


if __name__ == "__main__":
    main()
