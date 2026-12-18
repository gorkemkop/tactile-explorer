"""Lesson 2: tare the F/T sensor, move above the cube, descend until contact, retract.

Same idea as the thesis collision detector, rebuilt in Isaac Lab:
    threshold + debounce on the (tared) wrist force.

Run:
    ~/isaac_ws/env_isaaclab/bin/python ~/isaac_ws/tactile_explorer/probe.py
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Tare + single probe onto the cube.")
parser.add_argument("--max_steps", type=int, default=3000, help="Negative = run forever.")
parser.add_argument("--physics", default="newton_mjwarp", choices=["isaacsim_physx", "newton_mjwarp"])
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()

import torch

import isaaclab.sim as sim_utils
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.physics import PhysicsCfg
from isaaclab.utils import instantiate

from scene_cfg import TactileSceneCfg

# ---- Tunable knobs -------------------------------------------------------------------------
TARE_STEPS = 200          # 1 s at dt=0.005: average the resting reading -> bias
SAFE_Z = 0.75             # hover height above the table [m, world]
MOVE_SPEED = 0.15         # how fast the "carrot" target moves in free space [m/s]
PROBE_SPEED = 0.03        # descent speed: slow, so we don't smash the cube [m/s]
FORCE_THRESHOLD = 3.0     # contact if |F - bias| exceeds this [N]
DEBOUNCE = 3              # ...for this many consecutive steps (filters single-step noise)
EE_BODY = "wrist_3_link"  # the flange: our probe "finger" for now
I_GAIN = 0.01             # integral gain: how fast gravity sag is learned (per step)


def main():
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args_cli) as physics_cfg:
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args_cli.device, physics=physics_cfg))
        sim.set_camera_view(eye=(1.8, 1.4, 1.1), target=(0.7, 0.1, 0.5))
        scene = instantiate(TactileSceneCfg(num_envs=1, env_spacing=3.0))
        sim.reset()

        robot, ft, cube = scene["robot"], scene["ft"], scene["target"]
        dt = sim.get_physics_dt()
        dev = sim.device

        ee_idx = robot.body_names.index(EE_BODY)
        ee_jac_idx = ee_idx - 1 if robot.is_fixed_base else ee_idx  # fixed base: Jacobian drops the root row
        ft_idx = ft.find_bodies(EE_BODY)[0][0]
        arm_ids = list(range(robot.num_joints))
        jac_cols = [j + robot.num_base_dofs for j in arm_ids]

        # Differential IK: "move the flange a little toward the target" every step.
        # Command = absolute pose (position + orientation). We keep the starting orientation (tool down).
        ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            num_envs=1, device=dev,
        )

        def step_sim(joint_target):
            robot.set_joint_position_target_index(target=joint_target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(dt)

        def wrist_force():
            return ft.data.force.torch[0, ft_idx].clone()

        # ---- Phase 1: TARE ---------------------------------------------------------------
        hold = robot.data.default_joint_pos.torch.clone()
        samples = []
        for _ in range(TARE_STEPS):
            step_sim(hold)
            samples.append(wrist_force())
        bias = torch.stack(samples[TARE_STEPS // 2:]).mean(dim=0)  # skip the settling half
        print(f"[TARE] bias F = {bias.tolist()} N  (|bias| = {bias.norm():.2f} N)")

        # ---- Phases 2-4: move above cube -> descend -> retract --------------------------
        ee_quat_down = robot.data.body_quat_w.torch[:, ee_idx].clone()
        carrot = robot.data.body_pos_w.torch[0, ee_idx].clone()   # moving target the flange chases
        cube_xy = cube.data.root_pos_w.torch[0, :2].clone()        # cheating for now: we know where it is
        above = torch.tensor([cube_xy[0], cube_xy[1], SAFE_Z], device=dev)

        sag_comp = torch.zeros_like(hold)  # integral term: learned gravity-sag offset [rad]
        phase, streak, count = "MOVE_ABOVE", 0, 0
        print(f"[PLAN] cube at xy={cube_xy.tolist()}, hover at z={SAFE_Z}")

        while sim.is_running() and (args_cli.max_steps < 0 or count < args_cli.max_steps):
            count += 1

            # 1) Where should the carrot go this step?
            if phase == "MOVE_ABOVE":
                goal, speed = above, MOVE_SPEED
            elif phase == "DESCEND":
                goal, speed = torch.tensor([above[0], above[1], 0.0], device=dev), PROBE_SPEED
            elif phase in ("RETRACT", "DONE"):
                goal, speed = above, MOVE_SPEED
            delta = goal - carrot
            dist = delta.norm()
            carrot = goal.clone() if dist < speed * dt else carrot + delta / dist * speed * dt

            # 2) IK: carrot pose -> joint targets
            ee_pos = robot.data.body_pos_w.torch[:, ee_idx]
            ee_quat = robot.data.body_quat_w.torch[:, ee_idx]
            jac = robot.data.body_link_jacobian_w.torch[:, ee_jac_idx, :, jac_cols]
            ik.set_command(torch.cat([carrot.unsqueeze(0), ee_quat_down], dim=-1))
            # IK returns "joint pos that would fix the pose error". Feeding it zeros gives just the fix, dq.
            # Command = measured joints + dq  (P part: fast, but leaves gravity sag of ~6 cm)
            #         + sag_comp              (I part: slowly accumulates dq until the sag is gone)
            q_meas = robot.data.joint_pos.torch[:, arm_ids]
            dq = ik.compute(ee_pos, ee_quat, jac, torch.zeros_like(q_meas))
            sag_comp = (sag_comp + I_GAIN * dq).clamp(-0.3, 0.3)  # clamp = anti-windup
            step_sim(q_meas + dq + sag_comp)

            # 3) Read the TARED force and detect contact (threshold + debounce)
            f = wrist_force() - bias
            if phase == "DESCEND":
                streak = streak + 1 if f.norm() > FORCE_THRESHOLD else 0
                if streak >= DEBOUNCE:
                    p = robot.data.body_pos_w.torch[0, ee_idx]
                    print(f"[CONTACT] step={count}  |F|={f.norm():.2f} N  F={[round(v, 2) for v in f.tolist()]}  "
                          f"flange at {[round(v, 3) for v in p.tolist()]}")
                    phase = "RETRACT"

            # 4) Phase transitions
            ee_now = robot.data.body_pos_w.torch[0, ee_idx]
            if phase == "MOVE_ABOVE" and (ee_now - above).norm() < 0.01:
                print(f"[PHASE] step={count}  above cube, descending at {PROBE_SPEED * 100:.0f} cm/s")
                phase = "DESCEND"
            elif phase == "RETRACT" and (ee_now - above).norm() < 0.01:
                print(f"[PHASE] step={count}  retracted. Done.")
                phase = "DONE"

            if count % 50 == 0 and phase in ("DESCEND", "RETRACT"):
                print(f"[F/T] step={count} {phase:8s} z={ee_now[2]:.3f}  |F-bias|={f.norm():6.2f} N")


if __name__ == "__main__":
    main()
