"""GDN boundary history must belong to the current request and forward."""

from types import SimpleNamespace

import pytest
import torch

from sglang_dspine.qwen4.tail_and_commit import _commit_verify_states_kernel
from sglang_dspine.qwen4.worker import Qwen4DSpine2Worker

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
D, WIDTH = 2048, 8


class _Request:
    rid = "reused"


class _Layer(torch.nn.Module):
    def forward(self, x, batch):
        return x


class _State:
    _clear_extend_taps = Qwen4DSpine2Worker._clear_extend_taps
    _commit_extend_states = Qwen4DSpine2Worker._commit_extend_states

    def __init__(self, device):
        self.device = torch.device(device)
        self.cfg = SimpleNamespace(hidden_size=D)
        self._slot_owners = {}
        self._hooks = []
        self._qsa_lids = ()
        self._use_hook_aux_capture = False
        self._extend_aux_taps = {}
        self._extend_gdn_x = {}
        self._extend_qsa_idx = {}
        self._verify_cap_rows = 2 * WIDTH
        self._verify_gdn_rows = torch.zeros(2, dtype=torch.int32, device=device)
        self._verify_gdn_x = {lid: self.full(2 * WIDTH, D, 99) for lid in (34, 38)}
        self.layers = {lid: _Layer() for lid in (34, 38)}
        model = SimpleNamespace(
            layers={
                lid: SimpleNamespace(linear_attn=m) for lid, m in self.layers.items()
            }
        )
        Qwen4DSpine2Worker._install_target_hooks(
            self, SimpleNamespace(model=model, logits_processor=torch.nn.Identity())
        )
        self._req_h_prev = self.full(3, D, 0)
        self._req_aux_prev = self.full(3, 5 * D, 0)
        self._req_mrope_delta = torch.zeros(3, dtype=torch.long, device=device)
        self._dummy_gdn_ext = self.full(1, D, 0)
        self._req_bnd34 = self.full(9, D, 99).view(3, 3, D)
        self._req_bnd38 = self.full(9, D, -99).view(3, 3, D)
        self._req_bnd_val = torch.ones((3, 3), dtype=torch.bool, device=device)
        self.model_runner = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token=None)
        )

    def full(self, rows, cols, value):
        return torch.full((rows, cols), value, dtype=torch.bfloat16, device=self.device)

    def tap(self, layer, x, verify):
        mode = SimpleNamespace(is_target_verify=lambda: verify)
        self.layers[layer](x, SimpleNamespace(forward_mode=mode))

    def extend(self, request, value, missing=()):
        batch = SimpleNamespace(
            reqs=[request],
            extend_lens=[1],
            req_pool_indices=torch.tensor([1], device=self.device),
            req_pool_indices_cpu=torch.tensor([1]),
            seq_lens=torch.tensor([501], device=self.device),
        )
        self._extend_final_hid = self.full(1, D, 3)
        for layer in self.layers:
            if layer not in missing:
                x = self.full(1, D, value if layer == 34 else -value)
                self.tap(layer, x, False)
        self._commit_extend_states(batch, self.full(1, 5 * D, 4))

    def verify(self):
        _commit_verify_states_kernel[(2, 6)](
            self.full(2 * WIDTH, D, 5),
            self.full(2 * WIDTH, 5 * D, 6),
            self._verify_gdn_x[34],
            self._verify_gdn_x[38],
            torch.tensor([1, 2], device=self.device),
            torch.tensor([1, 2], device=self.device, dtype=torch.int32),
            torch.tensor([502, 503], device=self.device),
            self._req_h_prev,
            self._req_aux_prev,
            self._req_bnd34,
            self._req_bnd38,
            self._req_bnd_val,
            B_VER=WIDTH,
            D=D,
            gdn_rows_ptr=self._verify_gdn_rows,
            num_warps=8,
        )

    def check(self, slot, expected):
        assert self._req_bnd_val[slot].tolist() == [v != 0 for v in expected]
        ref = torch.tensor(expected, dtype=torch.bfloat16, device=self.device)
        ref = ref[:, None].expand(-1, D)
        assert torch.equal(self._req_bnd34[slot], ref)
        assert torch.equal(self._req_bnd38[slot], -ref)


def test_verify_records_only_observed_gdn_layers():
    state = _State("cpu")
    state.tap(34, state.full(WIDTH, D, 7), True)
    state.tap(38, state.full(1, D, 8), False)
    assert state._verify_gdn_rows.tolist() == [WIDTH, 0]
    assert set(state._extend_gdn_x) == {38}
    with pytest.raises(RuntimeError, match="capacity"):
        state.tap(38, state.full(2 * WIDTH + 1, D, 8), True)


@CUDA
@pytest.mark.parametrize("missing", [(34,), (38,), (34, 38)])
def test_incomplete_extend_invalidates_reused_slot_and_chunk_history(missing):
    state = _State("cuda")
    first, second = _Request(), _Request()
    state.extend(first, 7)
    state.check(1, [0, 0, 7])
    state.extend(first, 8)
    state.check(1, [0, 7, 8])
    state.extend(second, 9, missing)
    state.check(1, [0, 0, 0])
    assert (state._req_h_prev[1] == 3).all()
    assert (state._req_aux_prev[1] == 4).all()
    state.extend(second, 10)
    state.check(1, [0, 0, 10])
    state.extend(second, 11, missing)
    state.check(1, [0, 0, 0])
    state.check(0, [99, 99, 99])


@CUDA
@pytest.mark.parametrize("short_layer,rows", [(34, 0), (38, 0), (38, WIDTH)])
def test_verify_replay_drops_stale_rows_and_resumes(short_layer, rows):
    state = _State("cuda")
    x = {34: state.full(2 * WIDTH, D, 7), 38: state.full(2 * WIDTH, D, -7)}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for layer, values in x.items():
            count = rows if layer == short_layer else 2 * WIDTH
            if count:
                state.tap(layer, values[:count], True)

    # The preceding forward populated both layers. The next graph may only
    # cover one layer or one request, even though both buffers still exist.
    state._verify_gdn_rows.fill_(2 * WIDTH)
    state._verify_gdn_rows.zero_()
    graph.replay()
    state.verify()
    state.check(1, [99, 99, 7] if rows else [0, 0, 0])
    state.check(2, [0, 0, 0])
    state.check(0, [99, 99, 99])
    assert (state._req_h_prev[2] == 5).all()
    assert (state._req_aux_prev[2] == 6).all()

    state._verify_gdn_rows.zero_()
    for layer, sign in ((34, 1), (38, -1)):
        state.tap(layer, state.full(2 * WIDTH, D, 12 * sign), True)
    state.verify()
    state.check(1, [99, 7, 12] if rows else [0, 0, 12])
    state.check(2, [0, 12, 12])
