"""Unitree G1_23Dof recovery tracking environment configurations."""

import os

from src.assets.robots.unitree_g1.g1_23dof_constants import (
  G1_23DOF_ACTION_SCALE,
  get_g1_23dof_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg

import src.tasks.tracking.mdp as mdp
from src.tasks.tracking.tracking_recovery_env_cfg import make_tracking_recovery_env_cfg

_MOTION_BASE = os.path.abspath(
    os.path.join(__file__, "..", "..", "..", "..", "..", "assets", "motions", "g1", "23dof_amp")
)

G1_23DOF_AMP_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_roll_rubber_hand",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_roll_rubber_hand",
)

G1_23DOF_TRACKING_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_roll_rubber_hand",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_roll_rubber_hand",
)


def _configure_common(cfg: ManagerBasedRlEnvCfg, use_amp: bool) -> None:
    cfg.scene.entities = {"robot": get_g1_23dof_robot_cfg()}

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        feet_ground_cfg,
        self_collision_cfg,
    )

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = G1_23DOF_ACTION_SCALE

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.anchor_body_name = "torso_link"
    motion_cmd.body_names = G1_23DOF_TRACKING_BODY_NAMES

    cfg.events["foot_friction"].params[
        "asset_cfg"
    ].geom_names = r"^(left|right)_foot[1-7]_collision$"
    cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)
    cfg.terminations["ee_body_pos"].params["body_names"] = (
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_wrist_roll_rubber_hand",
        "right_wrist_roll_rubber_hand",
    )
    cfg.viewer.body_name = "torso_link"

    _motion_dir = os.path.join(_MOTION_BASE, "WalkandRun")
    _recovery_dir = os.path.join(_MOTION_BASE, "Recovery")

    cfg.events["init_motion_loader"].params["motion_dir"] = _motion_dir
    cfg.events["init_motion_loader"].params["recovery_dir"] = _recovery_dir
    cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 0.4
    cfg.events["init_motion_loader"].params["max_delay_steps"] = 250
    cfg.events["reset_from_motion"].params["motion_dir"] = _motion_dir

    anchor_name = "torso_link"
    body_names = G1_23DOF_AMP_BODY_NAMES
    anchor_cfg = SceneEntityCfg("robot", body_names=(anchor_name,))
    body_cfg = SceneEntityCfg("robot", body_names=body_names)

    cfg.observations["critic"].terms["body_pos_b"].params["anchor_cfg"] = anchor_cfg
    cfg.observations["critic"].terms["body_pos_b"].params["body_cfg"] = body_cfg
    cfg.observations["critic"].terms["body_ori_b"].params["anchor_cfg"] = anchor_cfg
    cfg.observations["critic"].terms["body_ori_b"].params["body_cfg"] = body_cfg
    cfg.observations["critic"].terms["body_lin_vel_b"].params["anchor_cfg"] = anchor_cfg
    cfg.observations["critic"].terms["body_lin_vel_b"].params["body_cfg"] = body_cfg
    cfg.observations["critic"].terms["body_ang_vel_b"].params["anchor_cfg"] = anchor_cfg
    cfg.observations["critic"].terms["body_ang_vel_b"].params["body_cfg"] = body_cfg

    if use_amp:
        amp = cfg.observations["amp"]
        amp.terms["body_pos_b"].params["anchor_cfg"] = anchor_cfg
        amp.terms["body_pos_b"].params["body_cfg"] = body_cfg
        amp.terms["body_ori_b"].params["anchor_cfg"] = anchor_cfg
        amp.terms["body_ori_b"].params["body_cfg"] = body_cfg
        amp.terms["body_lin_vel_b"].params["anchor_cfg"] = anchor_cfg
        amp.terms["body_lin_vel_b"].params["body_cfg"] = body_cfg
        amp.terms["body_ang_vel_b"].params["anchor_cfg"] = anchor_cfg
        amp.terms["body_ang_vel_b"].params["body_cfg"] = body_cfg

    cfg.rewards["body_ang_vel_xy_l2"].params["body_cfg"] = SceneEntityCfg(
        "robot", body_names=("pelvis",)
    )
    cfg.rewards["foot_slip"].params["asset_cfg"].site_names = ("left_foot", "right_foot")
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-0.1,
        params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
    )


def unitree_g1_23dof_flat_tracking_recovery_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_tracking_recovery_env_cfg(use_amp=False, play=play)
    _configure_common(cfg, use_amp=False)
    return cfg


def unitree_g1_23dof_flat_tracking_amp_recovery_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_tracking_recovery_env_cfg(use_amp=True, play=play)
    _configure_common(cfg, use_amp=True)
    return cfg
