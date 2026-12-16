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

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp.v2 import fsdp_module as fsdp_module_mod
from megatron.core.distributed.fsdp.src.megatron_fsdp.v2 import fully_shard
from megatron.core.distributed.fsdp.src.megatron_fsdp.v2.allocator import TracePoolAllocator
from megatron.core.distributed.fsdp.src.megatron_fsdp.v2.fsdp_module import (
    FSDPModule,
    _FSDPRootContext,
    _FSDPState,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.v2.hooks import (
    mfsdp_post_backward_final_callback,
    mfsdp_post_forward_hook,
)


@pytest.mark.parametrize(
    ("arg_name", "arg_value"),
    [
        ("shard_placement_fn", lambda param: None),
        ("offload_policy", object()),
    ],
)
def test_fully_shard_rejects_unsupported_pytorch_api_args(arg_name, arg_value):
    module = torch.nn.Linear(1, 1)

    with pytest.raises(
        NotImplementedError, match=f"Megatron FSDP v2 does not support `{arg_name}` yet."
    ):
        fully_shard(module, **{arg_name: arg_value})

    assert type(module) is torch.nn.Linear


@pytest.mark.parametrize("reshard_after_forward", [0, 1, 2])
def test_fully_shard_rejects_integer_reshard_after_forward(reshard_after_forward):
    module = torch.nn.Linear(1, 1)

    with pytest.raises(
        NotImplementedError,
        match="Megatron FSDP v2 does not support integer `reshard_after_forward` yet.",
    ):
        fully_shard(module, reshard_after_forward=reshard_after_forward)

    assert type(module) is torch.nn.Linear


def test_fully_shard_rejects_invalid_reshard_after_forward_type():
    module = torch.nn.Linear(1, 1)

    with pytest.raises(TypeError):
        fully_shard(module, reshard_after_forward="False")

    assert type(module) is torch.nn.Linear


def test_post_forward_hook_skips_reshard_when_reshard_after_forward_false():
    class _SpyFSDPModule(FSDPModule, torch.nn.Module):
        def __init__(self, ctx: _FSDPRootContext, reshard_after_forward: bool):
            super().__init__()
            self._fsdp_root_context = ctx
            self._fsdp_state = _FSDPState()
            self._fsdp_state.reshard_after_forward = reshard_after_forward
            self.reshard_calls = 0

        def reshard(self):
            self.reshard_calls += 1

    ctx = _FSDPRootContext(
        ag_stream=None,
        rs_stream=None,
        bucket_allocator=None,
    )
    retained_module = _SpyFSDPModule(ctx, reshard_after_forward=False)
    resharded_module = _SpyFSDPModule(ctx, reshard_after_forward=True)

    mfsdp_post_forward_hook(retained_module)
    mfsdp_post_forward_hook(resharded_module)

    assert retained_module.reshard_calls == 0
    assert resharded_module.reshard_calls == 1


def test_unshard_runs_backward_post_unshard_once_when_weights_retained(monkeypatch):
    class _StubParamGroup:
        def __init__(self):
            self.params = []
            self.dist_params = []
            self._unsharded = False
            self.unshard_calls = []
            self.post_unshard_calls = []
            self.reshard_calls = 0

        def weight_buffers_for_unshard(self, bwd_pass: bool = False):
            return [
                SimpleNamespace(
                    outer_dp_group="outer",
                    inner_dp_group="inner",
                    dtype=torch.float32,
                    device="cpu",
                    owner=self,
                    bwd_pass=bwd_pass,
                )
            ]

        def has_unsharded_weight_buffers(self, bwd_pass: bool = False) -> bool:
            return self._unsharded

        def post_unshard(self, bwd_pass: bool = False) -> None:
            self.post_unshard_calls.append(bwd_pass)

        def reshard(self) -> None:
            self._unsharded = False
            self.reshard_calls += 1

    class _StubFSDPModule(FSDPModule, torch.nn.Module):
        def __init__(self, param_group: _StubParamGroup):
            super().__init__()
            self._fsdp_state = _FSDPState()
            self._fsdp_state.reshard_after_forward = False
            self._fsdp_param_groups = [param_group]
            self._named_param_groups = [([], param_group)]

    def _stub_unshard_weight_buffers(
        outer_dp_group, inner_dp_group, weight_buffers, *, async_op, stream, caller_stream
    ):
        for buf in weight_buffers:
            buf.owner._unsharded = True
            buf.owner.unshard_calls.append(buf.bwd_pass)

    monkeypatch.setattr(fsdp_module_mod, "_unshard_weight_buffers", _stub_unshard_weight_buffers)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace())
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _msg: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)

    param_group = _StubParamGroup()
    module = _StubFSDPModule(param_group)
    ctx = _FSDPRootContext(
        ag_stream=None,
        rs_stream=None,
        bucket_allocator=None,
        forward_order=[module],
        unshard_done_events={id(module): None},
        unshard_pending_post={id(module): set()},
        unshard_post_done={id(module): set()},
    )
    module._fsdp_root_context = ctx

    # 1. Forward unshard gathers weights and runs forward post_unshard.
    module.unshard(async_op=False, bwd_pass=False, prefetch=False)
    assert param_group._unsharded is True
    assert param_group.unshard_calls == [False]
    assert param_group.post_unshard_calls == [False]
    assert ctx.unshard_post_done[id(module)] == {False}

    # 2. Post-forward with reshard_after_forward=False retains unsharded weights.
    mfsdp_post_forward_hook(module)
    assert param_group._unsharded is True
    assert param_group.reshard_calls == 0

    # 3. Backward unshard reuses retained weights and runs post_unshard(bwd_pass=True) once.
    module.unshard(async_op=False, bwd_pass=True, prefetch=False)
    assert param_group.unshard_calls == [False]
    assert param_group.post_unshard_calls == [False, True]
    assert ctx.unshard_post_done[id(module)] == {False, True}

    # 4. Repeated backward unshard while still unsharded is a no-op.
    module.unshard(async_op=False, bwd_pass=True, prefetch=False)
    assert param_group.unshard_calls == [False]
    assert param_group.post_unshard_calls == [False, True]

    # 5. Reshard releases weights and clears unshard_post_done.
    module.reshard()
    assert param_group._unsharded is False
    assert param_group.reshard_calls == 1
    assert ctx.unshard_post_done[id(module)] == set()

    # 6. Next forward unshard gathers weights and runs forward post_unshard again.
    module.unshard(async_op=False, bwd_pass=False, prefetch=False)
    assert param_group._unsharded is True
    assert param_group.unshard_calls == [False, False]
    assert param_group.post_unshard_calls == [False, True, False]
    assert ctx.unshard_post_done[id(module)] == {False}


def test_post_backward_final_callback_resets_flag_and_reshards_skipped_retained_child(
    monkeypatch,
):
    class _SpyFSDPModule(FSDPModule, torch.nn.Module):
        def __init__(self, is_root: bool, reshard_after_forward: bool):
            super().__init__()
            self._fsdp_state = _FSDPState()
            self._fsdp_state._is_root = is_root
            self._fsdp_state.reshard_after_forward = reshard_after_forward
            self._fsdp_pre_backward_done = False
            self.post_backward_issued = False
            self.reshard_calls = 0
            self.reduce_grad_calls = 0

        def reshard(self):
            self.reshard_calls += 1

        def reduce_grad(self, async_op: bool = False):
            self.reduce_grad_calls += 1

    waited_streams = []
    stub_stream = SimpleNamespace(wait_stream=lambda s: waited_streams.append(s))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stub_stream)

    root = _SpyFSDPModule(is_root=True, reshard_after_forward=True)
    child = _SpyFSDPModule(is_root=False, reshard_after_forward=False)
    forward_order = [root, child]
    ctx = _FSDPRootContext(
        ag_stream=None,
        rs_stream=SimpleNamespace(),
        bucket_allocator=None,
        forward_order=forward_order,
        reduce_grad_buckets={id(m): [] for m in forward_order},
        unshard_done_events={id(m): None for m in forward_order},
        unshard_pending_post={id(m): set() for m in forward_order},
        unshard_post_done={id(m): set() for m in forward_order},
    )
    root._fsdp_root_context = ctx
    child._fsdp_root_context = ctx

    # Microbatch 1: both root and child ran backward.
    root.post_backward_issued = True
    root._fsdp_pre_backward_done = True
    child.post_backward_issued = True
    child._fsdp_pre_backward_done = True
    mfsdp_post_backward_final_callback(root)

    assert root.reshard_calls == 0
    assert child.reshard_calls == 0
    assert root.post_backward_issued is False
    assert child.post_backward_issued is False

    # Microbatch 2: child retains weights after forward and skips backward.
    mfsdp_post_forward_hook(child)
    assert child.reshard_calls == 0
    root.post_backward_issued = True
    mfsdp_post_backward_final_callback(root)

    assert child.reshard_calls == 1
    assert child.reduce_grad_calls == 1
    assert root.reshard_calls == 0
    assert root.reduce_grad_calls == 0
    assert root.post_backward_issued is False
    assert child.post_backward_issued is False
    assert waited_streams == [ctx.rs_stream, ctx.rs_stream]


def test_release_memory_pool_reshards_retained_module_before_allocator_release(monkeypatch):
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _msg: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)

    events = []

    class _StubTracePoolAllocator(TracePoolAllocator):
        def __init__(self):
            pass

        def release(self):
            events.append("allocator.release")

    class _StubParamGroup:
        def __init__(self):
            self.params = []
            self.dist_params = []
            self._unsharded = True

        def has_unsharded_weight_buffers(self, bwd_pass: bool = False) -> bool:
            return self._unsharded

        def reshard(self) -> None:
            self._unsharded = False
            events.append("reshard")

        def release_grad_buffer(self) -> None:
            events.append("release_grad_buffer")

    class _StubFSDPModule(FSDPModule, torch.nn.Module):
        def __init__(self, param_groups, is_root: bool, reshard_after_forward: bool):
            super().__init__()
            self._fsdp_state = _FSDPState()
            self._fsdp_state._is_root = is_root
            self._fsdp_state.reshard_after_forward = reshard_after_forward
            self._fsdp_param_groups = param_groups
            self._named_param_groups = [([], pg) for pg in param_groups]

    child_pg = _StubParamGroup()
    root = _StubFSDPModule([], is_root=True, reshard_after_forward=True)
    child = _StubFSDPModule([child_pg], is_root=False, reshard_after_forward=False)
    root.child = child

    allocator = _StubTracePoolAllocator()
    forward_order = [root, child]
    ctx = _FSDPRootContext(
        ag_stream=None,
        rs_stream=None,
        bucket_allocator=allocator,
        forward_order=forward_order,
        unshard_done_events={id(m): None for m in forward_order},
        unshard_pending_post={id(m): set() for m in forward_order},
        unshard_post_done={id(m): set() for m in forward_order},
    )
    root._fsdp_root_context = ctx
    child._fsdp_root_context = ctx

    # Forward-only retention leaves child unsharded.
    mfsdp_post_forward_hook(child)
    assert child_pg._unsharded is True
    assert events == []

    # release_memory_pool must reshard retained weights before releasing allocator slots.
    root.release_memory_pool()
    assert child_pg._unsharded is False
    assert events == ["reshard", "release_grad_buffer", "allocator.release"]
