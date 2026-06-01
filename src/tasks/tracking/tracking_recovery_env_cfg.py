"""Recovery-task base configuration.

Extends the standard tracking config with:
- Delayed termination (for fall recovery)
- Motion-frame-based reset
- mask_delay reward masking
- Body-centric observations (for AMP discriminator / critic)
- 4-frame observation history
"""

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

import src.tasks.tracking.mdp as mdp
from src.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg, VELOCITY_RANGE


def make_tracking_recovery_env_cfg(
    use_amp: bool = False,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create base tracking + recovery environment config.

    Args:
        use_amp: If True, add AMP observation group for discriminator.
        play: If True, configure for play/evaluation mode.
    """
    cfg: ManagerBasedRlEnvCfg = make_tracking_env_cfg()

    # ── Event system ──────────────────────────────────────────────
    # init_motion_loader: startup event, params set per-robot
    cfg.events["init_motion_loader"] = EventTermCfg(
        func=mdp.init_motion_loader,
        mode="startup",
        params={
            "motion_dir": "",
            "recovery_dir": None,
            "delay_reset_env_ratio": 0.0,
            "max_delay_steps": 0,
        },
    )
    # reset_from_motion: reset event
    cfg.events["reset_from_motion"] = EventTermCfg(
        func=mdp.reset_from_motion_data,
        mode="reset",
        params={
            "motion_dir": "",
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        },
    )
    # Stronger push disturbance (helps recovery robustness)
    cfg.events["push_robot"] = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={
            "velocity_range": {
                "x": (-1.0, 1.0),
                "y": (-0.5, 0.5),
                "z": (-0.4, 0.4),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            },
        },
    )
    # Larger CoM offset randomization
    cfg.events["base_com"].params["ranges"] = {
        0: (-0.025, 0.025),
        1: (-0.025, 0.025),
        2: (-0.03, 0.03),
    }
    # Larger encoder bias
    cfg.events["encoder_bias"].params["bias_range"] = (-0.015, 0.015)

    # ── Terminations ──────────────────────────────────────────────
    # bad_base_height detects falls earlier
    cfg.terminations["bad_base_height"] = TerminationTermCfg(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.5},
    )

    # ── Observations ──────────────────────────────────────────────
    # Add body-centric observations to critic (for both AMP and non-AMP)
    cfg.observations["critic"].terms["body_pos_b"] = ObservationTermCfg(
        func=mdp.body_pos_in_anchor_frame,
        params={
            "anchor_cfg": SceneEntityCfg("robot", body_names=()),
            "body_cfg": SceneEntityCfg("robot", body_names=()),
        },
    )
    cfg.observations["critic"].terms["body_ori_b"] = ObservationTermCfg(
        func=mdp.body_ori_in_anchor_frame,
        params={
            "anchor_cfg": SceneEntityCfg("robot", body_names=()),
            "body_cfg": SceneEntityCfg("robot", body_names=()),
        },
    )
    cfg.observations["critic"].terms["body_lin_vel_b"] = ObservationTermCfg(
        func=mdp.body_lin_vel_in_body_frame,
        params={
            "anchor_cfg": SceneEntityCfg("robot", body_names=()),
            "body_cfg": SceneEntityCfg("robot", body_names=()),
        },
    )
    cfg.observations["critic"].terms["body_ang_vel_b"] = ObservationTermCfg(
        func=mdp.body_ang_vel_in_body_frame,
        params={
            "anchor_cfg": SceneEntityCfg("robot", body_names=()),
            "body_cfg": SceneEntityCfg("robot", body_names=()),
        },
    )

    # 4-frame observation history with time ordering (BOTH variants)
    cfg.observations["actor"] = replace(
        cfg.observations["actor"],
        history_length=4,
        history_ordering="time",
    )
    cfg.observations["critic"] = replace(
        cfg.observations["critic"],
        history_length=4,
        history_ordering="time",
    )

    # AMP observation group (only for AMP variant)
    if use_amp:
        amp_terms = {
            "body_pos_b": ObservationTermCfg(
                func=mdp.body_pos_in_anchor_frame,
                params={
                    "anchor_cfg": SceneEntityCfg("robot", body_names=()),
                    "body_cfg": SceneEntityCfg("robot", body_names=()),
                },
            ),
            "body_ori_b": ObservationTermCfg(
                func=mdp.body_ori_in_anchor_frame,
                params={
                    "anchor_cfg": SceneEntityCfg("robot", body_names=()),
                    "body_cfg": SceneEntityCfg("robot", body_names=()),
                },
            ),
            "body_lin_vel_b": ObservationTermCfg(
                func=mdp.body_lin_vel_in_body_frame,
                params={
                    "anchor_cfg": SceneEntityCfg("robot", body_names=()),
                    "body_cfg": SceneEntityCfg("robot", body_names=()),
                },
            ),
            "body_ang_vel_b": ObservationTermCfg(
                func=mdp.body_ang_vel_in_body_frame,
                params={
                    "anchor_cfg": SceneEntityCfg("robot", body_names=()),
                    "body_cfg": SceneEntityCfg("robot", body_names=()),
                },
            ),
        }
        cfg.observations["amp"] = ObservationGroupCfg(
            terms=amp_terms,
            concatenate_terms=True,
            enable_corruption=False,
            history_length=1,
        )

    # ── Rewards ───────────────────────────────────────────────────
    # Tracking rewards get mask_delay for delayed-env recovery periods.
    # Base mjlab motion_* rewards are wrapped via mdp.motion_*_mask_delay.
    for reward_name in list(cfg.rewards.keys()):
        if reward_name.startswith("motion_"):
            reward = cfg.rewards[reward_name]
            if not hasattr(reward, "params"):
                reward.params = {}
            reward.params["mask_delay"] = True
            reward.params["delay_env_rew_ratio"] = 0.0

    cfg.rewards["track_root_height"] = RewardTermCfg(
        func=mdp.track_root_height,
        weight=1.0,
        params={
            "std": 0.3,
            "mask_delay": True,
            "delay_env_rew_ratio": 3.5,
        },
    )
    cfg.rewards["body_ang_vel_xy_l2"] = RewardTermCfg(
        func=mdp.body_ang_vel_xy_l2,
        weight=0.5,
        params={
            "std": 3.14,
            "mask_delay": True,
            "delay_env_rew_ratio": 0.0,
            "body_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
        },
    )
    cfg.rewards["foot_slip"] = RewardTermCfg(
        func=mdp.feet_slip,
        weight=-0.25,
        params={
            "sensor_name": "feet_ground_contact",
            "command_name": "motion",
            "command_threshold": 0.1,
            "asset_cfg": SceneEntityCfg("robot", site_names=()),
        },
    )
    cfg.rewards["joint_acc_l2"] = RewardTermCfg(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
    )
    cfg.rewards["joint_pos_limits"] = RewardTermCfg(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    )

    # ── Metrics ───────────────────────────────────────────────────
    cfg.metrics = {
        "mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc),
        "mean_delay_steps": MetricsTermCfg(func=mdp.mean_delay_steps),
    }

    # ── Episode length ────────────────────────────────────────────
    cfg.episode_length_s = 20.0

    # ── Apply play overrides ──────────────────────────────────────
    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        cfg.curriculum = {}
        if "init_motion_loader" in cfg.events:
            cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 1.0

    return cfg
