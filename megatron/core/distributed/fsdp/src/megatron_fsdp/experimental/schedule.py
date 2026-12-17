# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Scheduling configuration for the minimal Megatron-FSDP path."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SchedulePolicy:
    """Control communication scheduling for one FSDP module.

    ``forward_prefetch_size`` and ``backward_prefetch_size`` control all-gather
    prefetching: ``None`` prefetches one successor (default), ``0`` disables
    prefetching, and positive values specify parameter-element budgets.

    ``reshard_after_forward`` controls whether full parameters are resharded at
    the end of forward. Setting it to ``False`` keeps parameters unsharded until
    backward finishes (avoiding the backward all-gather), except when gradients
    are disabled (e.g. ``torch.no_grad()`` / ``torch.inference_mode()``), where
    parameters are always resharded after forward.
    """

    forward_prefetch_size: int | None = None
    backward_prefetch_size: int | None = None
    reshard_after_forward: bool = True

    def __post_init__(self) -> None:
        """Validate non-negative prefetch budgets."""
        if self.forward_prefetch_size is not None and self.forward_prefetch_size < 0:
            raise ValueError(
                "forward_prefetch_size must be non-negative, " f"got {self.forward_prefetch_size}."
            )
        if self.backward_prefetch_size is not None and self.backward_prefetch_size < 0:
            raise ValueError(
                "backward_prefetch_size must be non-negative, "
                f"got {self.backward_prefetch_size}."
            )
