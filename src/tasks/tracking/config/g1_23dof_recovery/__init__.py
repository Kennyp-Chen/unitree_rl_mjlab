from mjlab.tasks.registry import register_mjlab_task
from src.tasks.tracking.rl import (
    AmpTrackingOnPolicyRunner,
    MotionTrackingOnPolicyRunner,
)

from .env_cfgs import (
    unitree_g1_23dof_flat_tracking_recovery_env_cfg,
    unitree_g1_23dof_flat_tracking_amp_recovery_env_cfg,
)
from .rl_cfg import (
    g1_23dof_recovery_ppo_runner_cfg,
    g1_23dof_amp_recovery_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="Unitree-G1-23Dof-Tracking-Recovery",
    env_cfg=unitree_g1_23dof_flat_tracking_recovery_env_cfg(),
    play_env_cfg=unitree_g1_23dof_flat_tracking_recovery_env_cfg(play=True),
    rl_cfg=g1_23dof_recovery_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
    task_id="Unitree-G1-23Dof-Tracking-AMP-Recovery",
    env_cfg=unitree_g1_23dof_flat_tracking_amp_recovery_env_cfg(),
    play_env_cfg=unitree_g1_23dof_flat_tracking_amp_recovery_env_cfg(play=True),
    rl_cfg=g1_23dof_amp_recovery_ppo_runner_cfg(),
    runner_cls=AmpTrackingOnPolicyRunner,
)
