# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Sequence

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class tighten_orientation_limit(ManagerTermBase):
    """Performance-based curriculum for orientation limit tightening.

    Tracks per-episode mean tilt angles across all environments. When the rolling
    average of the last ``window_size`` completed episodes drops below
    ``max_mean_tilt``, the ``limit_angle`` parameter of the specified reward term
    is lowered to ``target_angle``.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._term_name: str = cfg.params["term_name"]
        self._term_cfg = env.reward_manager.get_term_cfg(self._term_name)
        self._target_angle: float = cfg.params.get("target_angle", 0.5)
        self._max_mean_tilt: float = cfg.params.get("max_mean_tilt", 0.8)
        self._window_size: int = cfg.params.get("window_size", 1000)
        self._triggered: bool = False

        self._tilt_sum = torch.zeros(env.num_envs, device=env.device)
        self._step_count = torch.zeros(env.num_envs, device=env.device)
        self._tilt_history: deque[float] = deque(maxlen=self._window_size)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        term_name: str,
        target_angle: float,
        max_mean_tilt: float,
        window_size: int,
    ) -> None:
        if self._triggered:
            return

        asset: RigidObject = env.scene["robot"]
        angle = torch.acos(-asset.data.projected_gravity_b[:, 2]).abs()

        active = ~(env.termination_manager.terminated | env.termination_manager.time_outs)
        self._tilt_sum += angle * active.float()
        self._step_count += active.float()

        done = env.termination_manager.terminated | env.termination_manager.time_outs
        for i in torch.where(done)[0].tolist():
            if self._step_count[i] > 0:
                mean_tilt = (self._tilt_sum[i] / self._step_count[i]).item()
                self._tilt_history.append(mean_tilt)
            self._tilt_sum[i] = 0.0
            self._step_count[i] = 0.0

        if len(self._tilt_history) >= self._window_size:
            recent_mean = sum(self._tilt_history) / len(self._tilt_history)
            if recent_mean < max_mean_tilt:
                self._term_cfg.params["limit_angle"] = target_angle
                env.reward_manager.set_term_cfg(term_name, self._term_cfg)
                self._triggered = True
