from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.termination_manager import TerminationManager

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class DelayedTerminationManager(TerminationManager):
    """TerminationManager subclass that delays reset for a subset of envs.

    For delay envs, when a termination is triggered the reset signal is
    suppressed and a counter starts incrementing. Once the counter reaches
    ``max_delay_steps``, the reset signal is released and the counter resets.
    """

    def __init__(
        self,
        base: TerminationManager,
        delay_env_mask: torch.Tensor,
        max_delay_steps: int,
    ) -> None:
        # Steal all internal state from the base manager (avoid re-init).
        self.__dict__.update(base.__dict__)
        self._delay_env_mask = delay_env_mask          # (num_envs,) bool
        self._delay_counters = torch.zeros_like(delay_env_mask, dtype=torch.long)
        self._max_delay_steps = max_delay_steps

    def compute(self) -> torch.Tensor:
        dones = super().compute()  # fills _truncated_buf, _terminated_buf

        if self._max_delay_steps <= 0:
            return dones

        # For delay envs that just got a done signal, increment counter.
        delay_and_done = self._delay_env_mask & dones
        self._delay_counters[delay_and_done] += 1

        # Delay envs whose counter hasn't reached threshold: suppress reset.
        not_ready = delay_and_done & (self._delay_counters < self._max_delay_steps)
        self._terminated_buf[not_ready] = False

        # Delay envs whose counter reached threshold: allow reset, clear counter.
        ready = delay_and_done & (self._delay_counters >= self._max_delay_steps)
        self._delay_counters[ready] = 0

        # Clear counters for delay envs that are NOT done (env recovered on its own).
        self._delay_counters[self._delay_env_mask & ~dones] = 0

        return self._truncated_buf | self._terminated_buf


def root_height_below_minimum(
    env: ManagerBasedRlEnv,
    minimum_height: float = 0.5,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Terminate when root height falls below minimum.

    This detects falls earlier than bad_orientation alone.
    """
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")
    asset = env.scene[asset_cfg.name]
    return asset.data.body_link_pos_w[:, 0, 2] < minimum_height
