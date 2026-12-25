"""Shared scene: UR10e on a table, one hidden cube, wrist F/T sensor.

Import this only after the launcher args are parsed.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import JointWrenchSensorCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.universal_robots import UR10e_CFG  # isort: skip

TABLE_SIZE = (1.4, 1.2, 0.4)  # x, y, z in metres
TABLE_POS = (0.5, 0.0, TABLE_SIZE[2] / 2)  # spans x = -0.2 .. 1.2
TABLE_TOP_Z = TABLE_SIZE[2]

PROBE_LENGTH = 0.10  # flange origin -> tip sphere centre, along flange +z [m]
PROBE_RADIUS = 0.01  # tip sphere radius [m]

CUBE_SIZE = 0.08
CUBE_POS = (0.8, 0.1, TABLE_TOP_Z + CUBE_SIZE / 2)


@configclass
class TactileSceneCfg(InteractiveSceneCfg):
    """Everything that exists in one copy of the world."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=3000.0))

    # The arm. replace() copies NVIDIA's ready-made UR10e config and changes only the prim path.
    # Base bolted on top of the table at x=0, like a real bench-mounted UR.
    robot = replace(
        UR10e_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=replace(
            UR10e_CFG.init_state,
            pos=(0.0, 0.0, TABLE_TOP_Z),
            # pan = 0 turns the arm toward +x, where the table and object are.
            joint_pos={**UR10e_CFG.init_state.joint_pos, "shoulder_pan_joint": 0.0},
        ),
        # Armature = extra rotor inertia. The stock config uses 0 (tuned for PhysX); under Newton
        # the tiny wrist links then oscillate and spin. A small armature makes them stable.
        actuators={
            **UR10e_CFG.actuators,
            "wrist": replace(UR10e_CFG.actuators["wrist"], armature=0.1),
        },
    )

    # Table: collision only, no rigid body, so it is static (it never moves).
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.35, 0.25)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_POS),
    )

    # The object the robot must discover. Later we randomise its pose and shape.
    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Target",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.5),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.35, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_POS),
    )

    # Probe finger bolted to the flange: a thin rod with a sphere at the tip.
    # Nested under wrist_3_link with collision but no rigid body of its own, so physics treats it
    # as part of the flange link: any force on it shows up in the wrist F/T reading.
    # The flange's local +z axis points out of the tool, so +z = along the probe.
    probe_rod = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/wrist_3_link/probe_rod",
        spawn=sim_utils.CylinderCfg(
            radius=0.004,
            height=PROBE_LENGTH - PROBE_RADIUS,
            axis="Z",
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.7, 0.7)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, (PROBE_LENGTH - PROBE_RADIUS) / 2)),
    )
    probe_tip = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/wrist_3_link/probe_tip",
        spawn=sim_utils.SphereCfg(
            radius=PROBE_RADIUS,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.5, 0.9)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, PROBE_LENGTH)),
    )

    # Visual-only twins of the probe. Newton treats the shapes above as collision-only (hidden),
    # because the robot's own links keep collision and visual meshes separate. Without these the
    # probe works but is invisible, so it looks like the arm stops in mid-air.
    probe_rod_visual = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/wrist_3_link/probe_rod_visual",
        spawn=sim_utils.CylinderCfg(
            radius=0.004,
            height=PROBE_LENGTH - PROBE_RADIUS,
            axis="Z",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.7, 0.7)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, (PROBE_LENGTH - PROBE_RADIUS) / 2)),
    )
    probe_tip_visual = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/wrist_3_link/probe_tip_visual",
        spawn=sim_utils.SphereCfg(
            radius=PROBE_RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.5, 0.9)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, PROBE_LENGTH)),
    )

    # Virtual 6-axis F/T sensor: reaction wrench at every joint of the robot.
    # We read only the one at the wrist (child body = wrist_3_link), like a real wrist sensor.
    ft = JointWrenchSensorCfg(prim_path="{ENV_REGEX_NS}/Robot")



@configclass
class TactileJawSceneCfg(TactileSceneCfg):
    """Same world, but the probe finger is swapped for the parallel-jaw gripper (jaw_gripper.py)."""

    def __post_init__(self):
        super().__post_init__()
        from jaw_gripper import UR10E_JAW_CFG  # noqa: PLC0415

        self.robot = replace(self.robot, spawn=UR10E_JAW_CFG.spawn,
                             init_state=replace(self.robot.init_state, joint_pos={
                                 **self.robot.init_state.joint_pos, **UR10E_JAW_CFG.init_state.joint_pos,
                                 "shoulder_pan_joint": 0.0}),
                             actuators=UR10E_JAW_CFG.actuators)
        self.probe_rod = self.probe_tip = self.probe_rod_visual = self.probe_tip_visual = None
