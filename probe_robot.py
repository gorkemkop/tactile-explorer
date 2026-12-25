"""Shared robot interface for all lessons: move the probe tip with IK, read gravity-compensated F/T.

Import this only after the launcher args are parsed (it imports Isaac Lab modules).
"""

from pathlib import Path

import torch

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_matrix

from force_plot import ForcePlot  # noqa: F401  (re-exported for the scripts)
from scene_cfg import PROBE_LENGTH, PROBE_RADIUS

# ---- Tunable knobs -------------------------------------------------------------------------
SETTLE_STEPS = 400        # 2 s: let the arm come to rest before taring
TARE_STEPS = 200          # 1 s: average the resting reading
WALL_PUSH = 0.5         # sideways share of the contact force above which a flat tip may be on a side wall (30 deg)
SAFE_Z = 0.65             # tip height for travelling between touches [m]
MOVE_SPEED = 0.15         # free-space speed [m/s]
PROBE_SPEED = 0.02        # approach speed during a touch [m/s]
FORCE_THRESHOLD = 1.5     # contact if compensated |F| exceeds this [N] (was 3 N without compensation)
DEBOUNCE = 3              # consecutive steps above threshold
I_GAIN = 0.01             # integral gain that cancels gravity sag in the IK (see probe.py)
RENDER_EVERY = 10         # draw the viewer every 10th physics step (20 Hz): each Rerun frame costs ~30 ms of CPU
FLANGE = "wrist_3_link"

LOG_DIR = Path(__file__).parent / "logs"

def fmt(v, n=3):
    return "[" + ", ".join(f"{x:+.{n}f}" for x in v.tolist()) + "]"


class Robot:
    """Small wrapper: move the probe tip with IK and read the gravity-compensated wrench."""

    def __init__(self, sim, scene, plot=None, tip_offset=PROBE_LENGTH, jaw_joints=(), flat_tip=None):
        """tip_offset: tool point along flange +z [m] (probe tip centre, or the gripper's fingertip plane).
        jaw_joints: gripper joint names; their position target is self.jaw_target (set by the caller).
        flat_tip: (half x, half y) of a flat fingertip in the flange frame. The contact point then comes
        from force + torque (centre of pressure) instead of the probe's sphere geometry."""
        self.sim, self.scene, self.plot = sim, scene, plot
        self.tared = False
        self.tip_offset, self.flat_tip = tip_offset, flat_tip
        self.last_f = [0.0, 0.0, 0.0]  # latest compensated force (world), read by the live plots
        self.on_step = []  # callbacks f(robot) run after every physics step (e.g. belief-map updates)
        self.robot, self.ft = scene["robot"], scene["ft"]
        self.dt = sim.get_physics_dt()
        dev = sim.device
        self.tip_local = torch.tensor([[0.0, 0.0, tip_offset]], device=dev)

        r = self.robot
        self.ee = r.body_names.index(FLANGE)
        self.ee_jac = self.ee - 1 if r.is_fixed_base else self.ee
        self.ft_idx = self.ft.find_bodies(FLANGE)[0][0]
        self.jac_cols = [j + r.num_base_dofs for j in range(r.num_joints)]
        self.jaw_ids = [r.joint_names.index(n) for n in jaw_joints]
        self.jaw_target = r.data.default_joint_pos.torch[0, self.jaw_ids].clone() if self.jaw_ids else None
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            num_envs=1, device=dev,
        )
        self.sag_comp = torch.zeros(1, r.num_joints, device=dev)
        self.weight_w = torch.zeros(3, device=dev)  # learned in tare()
        self.torque0 = torch.zeros(3, device=dev)  # resting torque, flange frame (tool is always held down)
        # Tool orientation we keep for the whole run: probe pointing exactly straight down.
        # Columns = where the flange's local x, y, z axes point in the world.
        # (local z = along the probe -> world down; x, y chosen to match the UR10e start pose)
        rot_down = torch.tensor([[0.0, -1.0, 0.0],
                                 [-1.0, 0.0, 0.0],
                                 [0.0, 0.0, -1.0]], device=dev)
        self.quat_down = quat_from_matrix(rot_down).unsqueeze(0)
        # The commanded tip position ("carrot"). It persists between calls, so holding still means
        # commanding the same point again, not "wherever the tip happens to be now".
        self.carrot = None
        self.steps = 0

    # -- state -----------------------------------------------------------------------------
    def flange_quat(self):
        return self.robot.data.body_quat_w.torch[:, self.ee]

    def tip_pos(self):
        """Tip sphere centre in world = flange position + flange rotation * tip offset."""
        p = self.robot.data.body_pos_w.torch[:, self.ee]
        return (p + quat_apply(self.flange_quat(), self.tip_local))[0]

    def raw_force_sensor(self):
        return self.ft.data.force.torch[0, self.ft_idx].clone()

    def contact_force_world(self):
        """Gravity-compensated force, expressed in WORLD frame.

        The sensor reports in its own (flange) frame. The weight below the sensor is a fixed vector
        in the WORLD frame (it always points down), so we rotate the reading into world and subtract it.
        This works in any wrist orientation, unlike a single tare taken in one pose.
        """
        f_world = quat_apply(self.flange_quat(), self.raw_force_sensor().unsqueeze(0))[0]
        return f_world - self.weight_w

    # -- stepping ----------------------------------------------------------------------------
    def _step(self, joint_target):
        if self.jaw_ids:  # the IK leaves the fingers alone: they follow their own target
            joint_target = joint_target.clone()
            joint_target[:, self.jaw_ids] = self.jaw_target
        self.robot.set_joint_position_target_index(target=joint_target)
        self.scene.write_data_to_sim()
        self.sim.step(render=self.steps % RENDER_EVERY == 0)
        self.scene.update(self.dt)
        self.steps += 1
        if self.tared:
            self.last_f = self.contact_force_world().tolist()
            if self.plot is not None:
                self.plot.add(self.steps * self.dt, self.last_f)
        for callback in self.on_step:
            callback(self)

    def tare(self, tare_pos):
        """Learn the weight below the sensor. Must be done while the arm is truly still:
        a tare taken while the arm is still settling bakes the motion into the bias (we saw 2.55 N
        instead of the real 1.99 N, which left a 0.6 N error on every later reading)."""
        # 1) settle in joint space at the start pose
        hold = self.robot.data.default_joint_pos.torch.clone()
        for _ in range(SETTLE_STEPS):
            self._step(hold)
        self.carrot = self.tip_pos().clone()
        # 2) move to the tare point and let the IK controller (the same one used later) settle there
        tare_pos = torch.as_tensor(tare_pos, dtype=torch.float32, device=self.sim.device)
        self.go_to(tare_pos, MOVE_SPEED)
        for _ in range(SETTLE_STEPS):
            self.go_to(tare_pos, MOVE_SPEED, max_time=self.dt)
        # 3) measure: average the reading, rotated into the world frame
        acc, acc_t = torch.zeros(3, device=self.sim.device), torch.zeros(3, device=self.sim.device)
        for _ in range(TARE_STEPS):
            self.go_to(tare_pos, MOVE_SPEED, max_time=self.dt)
            acc += quat_apply(self.flange_quat(), self.raw_force_sensor().unsqueeze(0))[0]
            acc_t += self.ft.data.torque.torch[0, self.ft_idx]
        self.weight_w, self.torque0 = acc / TARE_STEPS, acc_t / TARE_STEPS
        self.tared = True
        print(f"[TARE] weight below sensor (world) = {fmt(self.weight_w)} N  (|w| = {self.weight_w.norm():.3f} N)")

    def go_to(self, goal, speed, stop_on_contact=False, max_time=20.0):
        """Move the tip in a straight line towards goal. Returns (reached, contact_info or None)."""
        goal = torch.as_tensor(goal, dtype=torch.float32, device=self.sim.device)
        tip_offset_w = quat_apply(self.quat_down, self.tip_local)[0]  # tip offset with tool held down
        streak = 0
        for _ in range(int(max_time / self.dt)):
            if not self.sim.is_running():
                return False, None
            # 1) carrot moves towards the goal at the requested speed
            delta = goal - self.carrot
            dist = delta.norm()
            step = speed * self.dt
            self.carrot = goal.clone() if dist < step else self.carrot + delta / dist * step

            # 2) IK on the flange: flange target = tip target - tip offset
            r = self.robot
            flange_goal = (self.carrot - tip_offset_w).unsqueeze(0)
            jac = r.data.body_link_jacobian_w.torch[:, self.ee_jac, :, self.jac_cols]
            self.ik.set_command(torch.cat([flange_goal, self.quat_down], dim=-1))
            q_meas = r.data.joint_pos.torch
            dq = self.ik.compute(r.data.body_pos_w.torch[:, self.ee], self.flange_quat(), jac,
                                 torch.zeros_like(q_meas))
            self.sag_comp = (self.sag_comp + I_GAIN * dq).clamp(-0.3, 0.3)
            self._step(q_meas + dq + self.sag_comp)

            # 3) contact detection on the compensated force
            f = self.contact_force_world()
            if stop_on_contact:
                streak = streak + 1 if f.norm() > FORCE_THRESHOLD else 0
                if streak >= DEBOUNCE:
                    if self.plot is not None:
                        self.plot.mark(self.steps * self.dt, "contact")
                    return False, self._contact_info(f)

            if (self.tip_pos() - goal).norm() < 0.005:
                return True, None
        return False, None

    def _contact_info(self, f_world):
        # The sensor measures the force the arm exerts on the probe, which balances the push from the
        # surface. So the surface pushes along -f, and the surface normal points along -f.
        normal = -f_world / f_world.norm()
        if self.flat_tip is not None:
            return {"force": f_world, "normal": normal, "point": self._pressure_point(f_world)}
        # The contact is on the tip sphere, on the side facing the surface.
        point = self.tip_pos() - PROBE_RADIUS * normal
        return {"force": f_world, "normal": normal, "point": point}


    def _pressure_point(self, f_world):
        """Where on the flat fingertip the push acts (world). A force F at p = (px, py, L) makes the
        torque t = p x F about the flange, so two torque components give px and py.

        A finger scraping down a side wall breaks the "on the tip face" assumption: the torque can then
        point past one side of the tip while the force clearly pushes from the other. Believe the force."""
        f = quat_apply_inverse(self.flange_quat(), f_world.unsqueeze(0))[0]
        t = self.ft.data.torque.torch[0, self.ft_idx] - self.torque0
        L, (hx, hy) = self.tip_offset, self.flat_tip
        tilt = -f / f.norm()  # push of the surface on the finger, flange frame
        point = []
        for raw, h, push in (((L * f[0] - t[1]) / f[2], hx, tilt[0]), ((L * f[1] + t[0]) / f[2], hy, tilt[1])):
            p = raw.clamp(-h, h)
            if raw.abs() > h and push.abs() > WALL_PUSH and raw * push > 0:  # pushed away from the empty side
                p = -p
            point.append(p)
        px, py = point
        p = torch.stack([px, py, torch.full_like(px, L)]).unsqueeze(0)
        return (self.robot.data.body_pos_w.torch[:, self.ee] + quat_apply(self.flange_quat(), p))[0]


def rerun_cfgs(visualizer_arg, rrd_name="run.rrd", history=True):
    """Rerun settings, used only when the run asks for --visualizer rerun.

    By default Rerun keeps only the latest pose (constant memory, good for training). Here we keep the
    full history so the timeline can be scrubbed back to a contact, and also save it to logs/<rrd_name>,
    which can be reopened later with:  rerun logs/<rrd_name>"""
    requested = visualizer_arg if isinstance(visualizer_arg, (list, tuple)) else [visualizer_arg]
    if "rerun" not in [str(v) for v in requested]:
        return []
    from isaaclab_visualizers.rerun import RerunVisualizerCfg

    LOG_DIR.mkdir(exist_ok=True)
    return [RerunVisualizerCfg(keep_historical_data=history, keep_scalar_history=True,
                               record_to_rrd=str(LOG_DIR / rrd_name))]


def register_live_plots(sim, bot):
    """Show the wrist force as live curves inside the simulator's own visualizer (e.g. Rerun).

    Each entry is a zero-argument function the visualizer calls every frame to get one number."""
    f = lambda i: (lambda: bot.last_f[i])  # noqa: E731
    scalars = {
        "wrist_ft": {
            "fx": f(0),
            "fy": f(1),
            "fz": f(2),
            "f_norm": lambda: sum(v * v for v in bot.last_f) ** 0.5,
            "threshold": lambda: FORCE_THRESHOLD,
        }
    }
    for viz in sim.visualizers:
        if hasattr(viz.cfg, "live_plots_update_interval"):
            viz.cfg.live_plots_update_interval = 1  # every frame, so short contact spikes aren't skipped
        viz.add_live_plots({}, scalars=scalars)




def open_rerun_window():
    """Start the Rerun desktop app connected to this run (instead of the browser page).

    Started from the script itself, so every sim restart also gets a fresh, connected window."""
    import subprocess
    import sys

    rerun_bin = Path(sys.executable).parent / "rerun"
    return subprocess.Popen([str(rerun_bin), "--connect", "rerun+http://127.0.0.1:9876/relay"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
