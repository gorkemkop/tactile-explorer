"""Top-down pick with the parallel-jaw gripper, judged only by what the robot itself feels.

Import only after the launcher args are parsed.
"""

import torch

from jaw_gripper import JAW_STROKE
from probe_robot import MOVE_SPEED, SAFE_Z

GRIP_DEPTH = 0.06      # fingertips this far below the object's top [m]
LIFT = 0.15            # [m]
APPROACH_SPEED = 0.05  # [m/s]
MIN_WEIGHT = 1.0       # extra wrist load that counts as "holding something" [N]
MIN_OPENING = 0.01     # fingers closed further than this = nothing between them [m]


def grasp_solver(physics_cfg):
    """MuJoCo's advice for grasping. The default (pyramidal, 1) let the cube creep 16 mm down the fingers."""
    physics_cfg.solver_cfg.cone, physics_cfg.solver_cfg.impratio = "elliptic", 10.0


def hold(bot, seconds):
    here = bot.carrot.clone()
    for _ in range(int(seconds / bot.dt)):
        bot.go_to(here, MOVE_SPEED, max_time=bot.dt)


def opening(bot):
    return bot.robot.data.joint_pos.torch[0, bot.jaw_ids].sum().item()


def pick(bot, x, y, top_z):
    """Grasp the object centred at (x, y) with its top at top_z, then lift. Returns what was felt."""
    here = bot.tip_pos()
    bot.go_to((here[0], here[1], SAFE_Z), MOVE_SPEED)
    bot.jaw_target[:] = JAW_STROKE
    bot.go_to((x, y, SAFE_Z), MOVE_SPEED)
    hold(bot, 0.5)
    w0 = bot.contact_force_world()[2].item()
    _, c = bot.go_to((x, y, top_z - GRIP_DEPTH), APPROACH_SPEED, stop_on_contact=True)
    if c is not None:  # a finger landed on something: back off instead of pushing
        bot.go_to((x, y, SAFE_Z), MOVE_SPEED)
        return {"ok": False, "why": "finger hit something on the way down", "weight": 0.0, "opening": opening(bot)}
    bot.jaw_target[:] = 0.0  # squeeze: force = stiffness * half width, capped by the effort limit
    hold(bot, 0.7)
    z_grip = bot.tip_pos()[2].item()
    bot.go_to((x, y, top_z - GRIP_DEPTH + LIFT), APPROACH_SPEED)
    hold(bot, 1.0)
    weight, gap = bot.contact_force_world()[2].item() - w0, opening(bot)
    ok = weight > MIN_WEIGHT and gap > MIN_OPENING
    return {"ok": ok, "why": "" if ok else "nothing in the hand", "weight": weight, "opening": gap,
            "hand_rise": bot.tip_pos()[2].item() - z_grip}
