"""UR10e with a simple parallel-jaw gripper that Newton (MuJoCo-Warp) can simulate.

Why not the Robotiq 2F-140/85 that Isaac Lab ships: their linkages are closed loops held together
by PhysX-only mimic joints and loop joints excluded from the articulation. Newton ignores both, so
the fingers flop and the sim blows up (see grip_test.py history). This gripper has no loops: two
finger bodies, each on its own prismatic joint off the flange, like the Franka hand.

The jaw is written into the stage by a spawner right after the stock UR10e USD is loaded, so no
copy of the 69 MB robot asset lives in the repo.

Frames: flange (wrist_3_link) +z points out of the tool. Fingers slide along flange +y / -y.
Joint value = distance of that finger's inner face from the centre line, so
jaw opening = q_left + q_right, 0 = closed, 2 * JAW_STROKE = fully open.

Import only after the launcher args are parsed.
"""

from collections.abc import Callable

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils.prims import clone
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.universal_robots import UR10e_CFG  # isort: skip

# Geometry [m], in the flange frame
PALM_SIZE = (0.06, 0.18, 0.04)  # x, y, z; sits on the flange, z = 0 .. 0.04
FINGER_SIZE = (0.022, 0.012, 0.12)  # width (x), thickness (y), length (z)
# ^ longer than the 8 cm cubes: touching the table right beside one must not land the palm on top of it
FINGER_Z0 = PALM_SIZE[2] + 0.002  # fingers hang 2 mm below the palm (no rubbing contact)
JAW_STROKE = 0.07  # per finger: opening 0 .. 14 cm
TCP_Z = FINGER_Z0 + FINGER_SIZE[2]  # fingertip plane, along flange +z
FINGER_MASS = 0.1  # [kg]
# Closed fingers double as the touch probe: a flat FINGER_SIZE[0] x 2 * FINGER_SIZE[1] (22 x 24 mm) tip
TIP_HALF = (FINGER_SIZE[0] / 2, FINGER_SIZE[1])  # half extents along flange x, y

JAW_JOINTS = ("jaw_left", "jaw_right")
GREY, DARK = (0.75, 0.75, 0.78), (0.25, 0.25, 0.28)


def _box(stage, path, size, pos, color, collide):
    """Unit cube scaled to `size`. collide=True: collision-only (Newton hides it); else visual-only."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    else:
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])
    return cube


def add_jaw(stage: Usd.Stage, robot_path: str):
    """Add palm + two prismatic fingers under robot_path (a spawned UR10e)."""
    flange_path = f"{robot_path}/wrist_3_link"
    flange = stage.GetPrimAtPath(flange_path)
    assert flange.IsValid(), f"no {flange_path}"

    # Palm: plain shapes under the flange body = part of the flange link (like the old probe).
    for tag, collide in (("palm", True), ("palm_visual", False)):
        _box(stage, f"{flange_path}/{tag}", PALM_SIZE, (0, 0, PALM_SIZE[2] / 2), DARK, collide)

    cache = UsdGeom.XformCache()
    flange_w = cache.GetLocalToWorldTransform(flange)
    robot_w = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(robot_path))
    joint_z = FINGER_Z0 + FINGER_SIZE[2] / 2  # joint anchor: middle of the finger, on the centre line

    for name, yaw in (("jaw_left", 0.0), ("jaw_right", 180.0)):
        # Finger frame at q = 0: flange frame turned by `yaw` about z, moved to the anchor.
        # Its own +y always points outward (opening direction).
        local = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw))
        local.SetTranslateOnly(Gf.Vec3d(0, 0, joint_z))
        body_path = f"{robot_path}/{name}"
        body = UsdGeom.Xform.Define(stage, body_path)
        body.AddTransformOp().Set(local * flange_w * robot_w.GetInverse())
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.GetMassAttr().Set(FINGER_MASS)
        mass.GetCenterOfMassAttr().Set(Gf.Vec3f(0, FINGER_SIZE[1] / 2, 0))
        w, t, l = FINGER_SIZE
        mass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*(FINGER_MASS / 12 * v for v in (t*t + l*l, w*w + l*l, w*w + t*t))))
        # inner face on the body origin, finger extends outward (+y)
        for tag, collide in (("pad", True), ("pad_visual", False)):
            _box(stage, f"{body_path}/{tag}", FINGER_SIZE, (0, FINGER_SIZE[1] / 2, 0), GREY, collide)

        joint = UsdPhysics.PrismaticJoint.Define(stage, f"{robot_path}/joints/{name}")
        joint.GetBody0Rel().SetTargets([Sdf.Path(flange_path)])
        joint.GetBody1Rel().SetTargets([Sdf.Path(body_path)])
        joint.GetAxisAttr().Set("Y")
        rot = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw).GetQuat())
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(0, 0, joint_z))
        joint.GetLocalRot0Attr().Set(rot)
        joint.GetLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
        joint.GetLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        joint.GetLowerLimitAttr().Set(0.0)
        joint.GetUpperLimitAttr().Set(JAW_STROKE)
        UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")


@clone
def spawn_ur10e_jaw(prim_path, cfg, translation=None, orientation=None, **kwargs):
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    add_jaw(prim.GetStage(), prim_path)
    return prim


@configclass
class UR10eJawSpawnCfg(sim_utils.UsdFileCfg):
    func: Callable = spawn_ur10e_jaw


UR10E_JAW_CFG = replace(
    UR10e_CFG,
    spawn=UR10eJawSpawnCfg(**{k: getattr(UR10e_CFG.spawn, k) for k in UR10e_CFG.spawn.__dataclass_fields__
                               if k != "func"}),
    init_state=replace(UR10e_CFG.init_state,
                       joint_pos={**UR10e_CFG.init_state.joint_pos, "jaw_.*": JAW_STROKE}),
    actuators={
        **UR10e_CFG.actuators,
        # Under Newton the tiny wrist links oscillate with zero armature (see scene_cfg.py).
        "wrist": replace(UR10e_CFG.actuators["wrist"], armature=0.1),
        # P-controlled fingers: squeeze force = stiffness * (how far past the object the target is),
        # capped at the effort limit, like a force-limited electric gripper.
        "jaw": ImplicitActuatorCfg(joint_names_expr=["jaw_.*"], stiffness=800.0, damping=15.0,
                                   effort_limit_sim=40.0, armature=0.05),
    },
)
