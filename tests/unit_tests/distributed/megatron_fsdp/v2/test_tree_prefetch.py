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

import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp.v2.dp_buffer import Placement
from megatron.core.distributed.fsdp.src.megatron_fsdp.v2.fsdp_module import (
    FSDPModule,
    _build_prefetch_units,
    _FSDPRootContext,
    _FSDPState,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.v2.hooks import (
    mfsdp_post_backward_final_callback,
)


class _StubFSDPModule(FSDPModule, torch.nn.Module):
    def __init__(self, name: str, is_root: bool = False):
        super().__init__()
        self._fsdp_module_name = name
        self._fsdp_state = _FSDPState()
        self._fsdp_state._is_root = is_root
        self._fsdp_pre_backward_done = False
        self.post_backward_issued = False
        self.reshard_calls = 0
        self.reduce_grad_calls = 0

    def reshard(self):
        self.reshard_calls += 1

    def reduce_grad(self, async_op: bool = False):
        self.reduce_grad_calls += 1


def _make_nested_context():
    root = _StubFSDPModule("", is_root=True)
    layer0 = _StubFSDPModule("layer0")
    layer0_experts = _StubFSDPModule("layer0.experts")
    layer1 = _StubFSDPModule("layer1")
    layer1_experts = _StubFSDPModule("layer1.experts")

    named_forward_modules = [
        ("", root),
        ("layer0", layer0),
        ("layer0.experts", layer0_experts),
        ("layer1", layer1),
        ("layer1.experts", layer1_experts),
    ]
    forward_order = [module for _, module in named_forward_modules]
    unit_list, module_to_unit_idx = _build_prefetch_units(named_forward_modules)
    ctx = _FSDPRootContext(
        ag_stream=None,
        rs_stream=SimpleNamespace(),
        bucket_allocator=None,
        forward_order=forward_order,
        reduce_grad_buckets={id(m): [] for m in forward_order},
        unshard_done_events={id(m): None for m in forward_order},
        unshard_pending_post={id(m): set() for m in forward_order},
        _reversed_order=list(reversed(forward_order)),
        unit_list=unit_list,
        module_to_unit_idx=module_to_unit_idx,
    )
    for module in forward_order:
        module._fsdp_root_context = ctx
    return ctx, root, layer0, layer0_experts, layer1, layer1_experts


def test_tree_prefetch_forward_order():
    ctx, root, layer0, layer0_experts, layer1, layer1_experts = _make_nested_context()

    assert ctx.get_prefetch_next_modules(root, bwd_pass=False) == [layer0, layer0_experts]
    assert ctx.get_prefetch_next_modules(layer0, bwd_pass=False) == [
        layer0_experts,
        layer1,
        layer1_experts,
    ]
    assert ctx.get_prefetch_next_modules(layer0_experts, bwd_pass=False) == [
        layer1,
        layer1_experts,
    ]
    assert ctx.get_prefetch_next_modules(layer1_experts, bwd_pass=False) == []


def test_tree_prefetch_backward_order_and_skips_completed_modules():
    ctx, root, layer0, layer0_experts, layer1, layer1_experts = _make_nested_context()

    assert ctx.get_prefetch_next_modules(layer1_experts, bwd_pass=True) == [
        layer1,
        layer0_experts,
        layer0,
    ]

    ctx.backward_done_modules.add(id(layer1))
    ctx.backward_done_modules.add(id(layer0_experts))
    assert ctx.get_prefetch_next_modules(layer1_experts, bwd_pass=True) == [layer0]


def test_tree_prefetch_falls_back_to_flat_order_when_unit_map_empty():
    ctx, root, layer0, layer0_experts, layer1, layer1_experts = _make_nested_context()
    ctx.unit_list.clear()
    ctx.module_to_unit_idx.clear()

    assert ctx.get_prefetch_next_modules(root, bwd_pass=False) == [layer0]
    assert ctx.get_prefetch_next_modules(layer0, bwd_pass=False) == [layer0_experts]
    assert ctx.get_prefetch_next_modules(layer1_experts, bwd_pass=False) == []
    assert ctx.get_prefetch_next_modules(layer1_experts, bwd_pass=True) == [layer1]
    assert ctx.get_prefetch_next_modules(root, bwd_pass=True) == []


def test_post_backward_final_callback_resets_post_backward_issued_and_pre_backward_done(
    monkeypatch,
):
    ctx, root, layer0, layer0_experts, layer1, layer1_experts = _make_nested_context()
    waited_streams = []
    stub_stream = SimpleNamespace(wait_stream=lambda s: waited_streams.append(s))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stub_stream)

    root._fsdp_state._post_backward_callback_queued = True
    ctx.backward_phase = True
    ctx.backward_module = id(layer0)
    ctx.backward_done_modules.update({id(layer1), id(layer1_experts)})

    # Simulate modules with post_backward already issued and a skipped module.
    for module in (root, layer0, layer0_experts, layer1, layer1_experts):
        module._fsdp_pre_backward_done = True
        module.post_backward_issued = True
    layer0_experts.post_backward_issued = False

    mfsdp_post_backward_final_callback(root)

    assert waited_streams == [ctx.rs_stream]
    assert root._fsdp_state._post_backward_callback_queued is False
    assert ctx.backward_phase is False
    assert ctx.backward_module is None
    assert len(ctx.backward_done_modules) == 0
    assert layer0_experts.reshard_calls == 1
    assert layer0_experts.reduce_grad_calls == 1
    for module in (root, layer0, layer0_experts, layer1, layer1_experts):
        assert module._fsdp_pre_backward_done is False
        assert module.post_backward_issued is False


def test_build_prefetch_units_root_only():
    root = _StubFSDPModule("", is_root=True)
    unit_list, module_to_unit_idx = _build_prefetch_units([("", root)])

    assert unit_list == [[root]]
    assert module_to_unit_idx == {id(root): 0}


def test_build_prefetch_units_nested_moe_subtrees():
    root = _StubFSDPModule("", is_root=True)
    layer0 = _StubFSDPModule("layer0")
    layer0_experts = _StubFSDPModule("layer0.mlp.experts")
    layer1 = _StubFSDPModule("layer1")
    layer1_experts = _StubFSDPModule("layer1.mlp.experts")

    unit_list, module_to_unit_idx = _build_prefetch_units(
        [
            ("", root),
            ("layer0", layer0),
            ("layer0.mlp.experts", layer0_experts),
            ("layer1", layer1),
            ("layer1.mlp.experts", layer1_experts),
        ]
    )

    assert unit_list == [
        [root],
        [layer0, layer0_experts],
        [layer1, layer1_experts],
    ]
    assert module_to_unit_idx == {
        id(root): 0,
        id(layer0): 1,
        id(layer0_experts): 1,
        id(layer1): 2,
        id(layer1_experts): 2,
    }


def test_build_prefetch_units_sibling_prefix_collision():
    layer1 = _StubFSDPModule("layer1")
    layer1_experts = _StubFSDPModule("layer1.experts")
    layer10 = _StubFSDPModule("layer10")
    layer10_experts = _StubFSDPModule("layer10.experts")

    unit_list, module_to_unit_idx = _build_prefetch_units(
        [
            ("layer1", layer1),
            ("layer1.experts", layer1_experts),
            ("layer10", layer10),
            ("layer10.experts", layer10_experts),
        ]
    )

    assert unit_list == [
        [layer1, layer1_experts],
        [layer10, layer10_experts],
    ]
    assert module_to_unit_idx == {
        id(layer1): 0,
        id(layer1_experts): 0,
        id(layer10): 1,
        id(layer10_experts): 1,
    }


def test_reduce_grad_zeros_skipped_cg_te_module_when_pre_backward_not_done(monkeypatch):
    class _ReduceGradModule(FSDPModule, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._fsdp_state = _FSDPState()
            self._fsdp_cg_installed = True
            self._fsdp_pre_backward_done = False

    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda *_: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace())

    module = _ReduceGradModule()
    ctx = _FSDPRootContext(
        ag_stream=None,
        rs_stream=SimpleNamespace(),
        bucket_allocator=None,
        forward_order=[module],
        reduce_grad_buckets={id(module): []},
        unshard_done_events={id(module): None},
        unshard_pending_post={id(module): set()},
        _reversed_order=[module],
    )
    module._fsdp_root_context = ctx

    param = torch.nn.Parameter(torch.ones(4))
    param.grad = None
    param._mfsdp_recorded_te_wgrad = True
    main_grad = torch.full((4,), 7.0)
    param.get_main_grad = lambda: main_grad

    param_group = SimpleNamespace(
        requires_grad=True,
        _init_dist_grads=lambda: None,
        _full_grad_buffer_has_accumulated_grad=False,
        params=[param],
        main_grad_buffer=SimpleNamespace(
            placements=[Placement.SHARD, Placement.SHARD],
            redistribute=lambda *_: None,
        ),
        mesh=SimpleNamespace(size=lambda dim: 1),
        reduce_grad=lambda **_: None,
        release_grad_buffer=lambda: None,
        dist_params=[SimpleNamespace(dtype=torch.float32, grad=None)],
        dist_grads=[None],
        mp_policy=SimpleNamespace(use_decoupled_grad=False),
        enable_full_iteration_cuda_graph=False,
    )
    module._named_param_groups = [(["weight"], param_group)]

    # Skipped CG+TE module: pre-backward did not run, so main_grad must be zero-filled.
    module._fsdp_pre_backward_done = False
    module.reduce_grad(async_op=False)
    assert torch.equal(main_grad, torch.zeros_like(main_grad))

    # Replayed CG+TE module: pre-backward ran, so recorded TE wgrad bypasses zero-fill.
    main_grad.fill_(7.0)
    module._fsdp_pre_backward_done = True
    module.reduce_grad(async_op=False)
    assert torch.equal(main_grad, torch.full_like(main_grad, 7.0))
