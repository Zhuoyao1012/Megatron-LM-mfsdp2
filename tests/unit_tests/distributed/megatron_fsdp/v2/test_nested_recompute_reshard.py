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

import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp.v2.fsdp_module import (
    FSDPModule,
    _FSDPRootContext,
    _FSDPState,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.v2.hooks import mfsdp_post_forward_hook


class _SpyFSDPModule(FSDPModule, torch.nn.Module):
    def __init__(self, ctx: _FSDPRootContext):
        super().__init__()
        self._fsdp_root_context = ctx
        self._fsdp_state = _FSDPState()
        self.reshard_calls = 0

    def reshard(self):
        self.reshard_calls += 1


def _make_context() -> _FSDPRootContext:
    return _FSDPRootContext(
        ag_stream=None,
        rs_stream=None,
        bucket_allocator=None,
    )


def test_post_forward_hook_skips_reshard_for_nested_module_during_recompute(monkeypatch):
    ctx = _make_context()
    outer_layer = _SpyFSDPModule(ctx)
    child = _SpyFSDPModule(ctx)
    ctx.backward_phase = True
    ctx.backward_module = id(outer_layer)

    monkeypatch.setattr("megatron.core.tensor_parallel.random.is_checkpointing", lambda: True)

    with torch.enable_grad():
        mfsdp_post_forward_hook(child)

    assert child.reshard_calls == 0


def test_post_forward_hook_reshards_during_overlapped_1f1b_genuine_forward(monkeypatch):
    ctx = _make_context()
    other_layer = _SpyFSDPModule(ctx)
    child = _SpyFSDPModule(ctx)
    ctx.backward_phase = True
    ctx.backward_module = id(other_layer)

    monkeypatch.setattr("megatron.core.tensor_parallel.random.is_checkpointing", lambda: False)

    with torch.enable_grad():
        mfsdp_post_forward_hook(child)

    assert child.reshard_calls == 1


def test_post_forward_hook_reshards_when_backward_done_or_not_backward_phase(monkeypatch):
    ctx = _make_context()
    outer_layer = _SpyFSDPModule(ctx)
    child = _SpyFSDPModule(ctx)

    monkeypatch.setattr("megatron.core.tensor_parallel.random.is_checkpointing", lambda: True)

    # Case 1: child already completed backward (id(child) in backward_done_modules).
    ctx.backward_phase = True
    ctx.backward_module = id(outer_layer)
    ctx.backward_done_modules.add(id(child))
    with torch.enable_grad():
        mfsdp_post_forward_hook(child)
    assert child.reshard_calls == 1

    # Case 2: normal forward pass (backward_phase=False).
    ctx.backward_done_modules.clear()
    ctx.backward_phase = False
    with torch.enable_grad():
        mfsdp_post_forward_hook(child)
    assert child.reshard_calls == 2
