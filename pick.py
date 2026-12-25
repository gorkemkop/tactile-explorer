"""Top-down pick with the parallel-jaw gripper, judged only by what the robot itself feels.

Import only after the launcher args are parsed.
"""

import torch

from jaw_gripper import JAW_STROKE
from probe_robot import MOVE_SPEED, SAFE_Z
from strategies import HIT_HEIGHT

GRIP_DEPTH = 0.06      # fingertips this far below the object's top [m]
LIFT = 0.15            # [m]
APPROACH_SPEED = 0.05  # [m/s]
MIN_WEIGHT = 1.0       # extra wrist load that counts as "holding something" [N]
MIN_OPENING = 0.01     # fingers closed further than this = nothing between them [m]
# Where cleared objects go: a column next to the base, outside both search areas.
DROP_SLOTS = ((0.25, 0.32), (0.25, 0.45), (0.25, -0.32), (0.25, -0.45))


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


def place(bot, x, y, z_grip):
    """Carry the held object to (x, y) and let go. z_grip: fingertip height at which it was grasped, so
    its bottom meets the table again. Returns False if the object was lost on the way."""
    here = bot.tip_pos()
    bot.go_to((here[0], here[1], SAFE_Z), MOVE_SPEED)
    bot.go_to((x, y, SAFE_Z), MOVE_SPEED)
    hold(bot, 0.3)
    kept = bot.contact_force_world()[2].item() > MIN_WEIGHT and opening(bot) > MIN_OPENING
    bot.go_to((x, y, z_grip + 0.002), APPROACH_SPEED)
    bot.jaw_target[:] = JAW_STROKE
    hold(bot, 0.5)
    bot.go_to((x, y, SAFE_Z), MOVE_SPEED)
    return kept


def grasp_target(box, touches):
    """Estimated (centre x, centre y, top z above table, width, length) of one fitted box.
    touches: (x, y, height) of every poke."""
    (x0, x1), (y0, y1) = box.bounds()
    top = max(h for x, y, h in touches if h > HIT_HEIGHT and x0 <= x <= x1 and y0 <= y <= y1)
    return (x0 + x1) / 2, (y0 + y1) / 2, top, x1 - x0, y1 - y0


def _centred_in(box, x, y, half_w, half_l):
    (x0, x1), (y0, y1) = box.bounds()
    return abs((x0 + x1) / 2 - x) < half_w and abs((y0 + y1) / 2 - y) < half_l


def clear_table(bot, boxes, touches, table_z):
    """Pick every found object and put it in the drop column, most-touched first. An object that could not
    be grasped is tried once more at the end, when its neighbours are gone. Returns how many the robot
    believes it moved."""
    todo = [(b, 1) for b in sorted(boxes, key=lambda b: -len(b.hits))]
    slots, moved = list(DROP_SLOTS), 0
    while todo and slots:
        b, attempt = todo.pop(0)
        x, y, top, w, l = grasp_target(b, touches)
        res = pick(bot, x, y, table_z + top)
        ok = res["ok"]
        if ok:
            slot = min(slots, key=lambda s: (s[0] - x) ** 2 + (s[1] - y) ** 2)
            ok = place(bot, *slot, table_z + top - GRIP_DEPTH)
            slots.remove(slot)  # used up even if the object was lost near it
            # One object can be fitted as two boxes. A box centred where we just lifted something is that object.
            same = [e for e in todo if _centred_in(e[0], x, y, w / 2 + 0.01, l / 2 + 0.01)]
            todo = [e for e in todo if e not in same]
            if same:
                print(f"[CLEAR] dropped {len(same)} box(es) that belonged to the object just lifted")
            res["why"] = "" if ok else "lost while carrying"
            moved += ok
        elif attempt == 1:
            todo.append((b, 2))
        print(f"[CLEAR] object at ({x:.3f}, {y:.3f}), size {w * 100:.1f} x {l * 100:.1f} cm, try {attempt}: "
              + (f"moved to {slot}, weight {res['weight']:.2f} N" if ok else f"FAILED ({res['why']})"))
    if todo:
        print(f"[CLEAR] no free drop slot left for {len(todo)} object(s)")
    return moved


def count_cleared(objects):
    """Ground truth, for scoring only: how many cubes stand in a drop slot."""
    n = 0
    for obj in objects:
        x, y, _ = obj.data.root_pos_w.torch[0].tolist()
        n += any(abs(x - sx) < 0.03 and abs(y - sy) < 0.03 for sx, sy in DROP_SLOTS)
    return n
