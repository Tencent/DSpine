"""Offline release checks, including old and current checkpoints with the same architecture name."""

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang_dspine import __version__
from sglang_dspine.qwen4.config import (
    Qwen4DSpine2Config,
    _dspine2_shapes,
    resolve_dspine2_snapshot,
    server_args_uses_qwen4_dspine2,
)

ROOT = Path(__file__).resolve().parents[1]
DRAFT_REPO = "example/Qwen4-35B-A3B-DSpine2"


def dspine2_config():
    return {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "vocab_size": 248320,
        "block_size": 8,
        "num_proposals": 7,
        "dflash_config": {
            "target_layer_ids": [19, 23, 27, 31, 35],
            "zero_draft_kv": True,
        },
        "dspine2_config": {
            "version": 2,
            "clsm_gate_mode": "static",
            "qsp_minimal_spine": True,
            "qsp_hop_layers": [3, 4],
            "tail_intermediate_size": 4096,
            "tail_use_self_attn": False,
            "tail_use_lm_head_emb": False,
        },
    }


def test_version_and_cuda_source_distribution():
    info = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert info["project"]["version"] == __version__
    files = info["tool"]["setuptools"]["package-data"]["sglang_dspine.qwen4"]
    assert "verify_row.cu" in files
    assert (ROOT / "sglang_dspine/qwen4/verify_row.cu").is_file()
    assert "sglang_dspine/qwen4/verify_row.cu" in (ROOT / "MANIFEST.in").read_text()


def test_local_snapshot_never_requests_hub(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(dspine2_config()))
    (tmp_path / "model.safetensors").touch()
    with patch("huggingface_hub.hf_hub_download") as fetch:
        assert resolve_dspine2_snapshot(str(tmp_path)) == tmp_path
        with pytest.raises(FileNotFoundError):
            resolve_dspine2_snapshot(str(tmp_path / "missing"))
        fetch.assert_not_called()


def test_hub_rejects_legacy_before_weight_requests(tmp_path):
    config = tmp_path / "config.json"
    data = dspine2_config()
    data["dspine2_config"]["clsm_use_sink_gate"] = True
    config.write_text(json.dumps(data))
    with (
        patch("huggingface_hub.hf_hub_download", return_value=str(config)) as fetch,
        patch("huggingface_hub.list_repo_files") as listing,
    ):
        with pytest.raises(ValueError, match="Legacy"):
            resolve_dspine2_snapshot("example/legacy-checkpoint", "branch")
    fetch.assert_called_once_with(
        "example/legacy-checkpoint", "config.json", revision="branch"
    )
    listing.assert_not_called()


@pytest.mark.parametrize("sharded", [False, True])
def test_hub_fetches_only_selected_weights_at_config_commit(tmp_path, sharded):
    commit = "1" * 40
    root = tmp_path / "snapshots" / commit
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(dspine2_config()))
    files = ["config.json", "training.pt", "other/old.safetensors"]
    expected = ["config.json"]
    if sharded:
        mapping = {"a": "part1.safetensors", "b": "part2.safetensors"}
        index = "model.safetensors.index.json"
        (root / index).write_text(json.dumps({"weight_map": mapping}))
        files.extend([index, *mapping.values(), "unlisted.safetensors"])
        expected.extend([index, *mapping.values()])
    else:
        files.append("model.safetensors")
        expected.append("model.safetensors")
    requests = []

    def fetch(repo, name, *, revision):
        assert repo == DRAFT_REPO
        assert revision == ("branch" if name == "config.json" else commit)
        requests.append(name)
        if name.endswith(".safetensors"):
            (root / name).touch()
        return str(root / name)

    with (
        patch("huggingface_hub.constants.HF_HUB_OFFLINE", False),
        patch("huggingface_hub.hf_hub_download", side_effect=fetch),
        patch("huggingface_hub.list_repo_files", return_value=files) as listing,
    ):
        assert resolve_dspine2_snapshot(DRAFT_REPO, "branch") == root
    listing.assert_called_once_with(DRAFT_REPO, revision=commit)
    assert requests == expected


def test_hub_snapshot_rejects_changed_commit_and_supports_offline(tmp_path):
    root = tmp_path / ("a" * 40)
    root.mkdir()
    config = root / "config.json"
    config.write_text(json.dumps(dspine2_config()))
    (root / "model.safetensors").touch()
    with (
        patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
        patch("huggingface_hub.hf_hub_download", return_value=str(config)),
        patch("huggingface_hub.list_repo_files") as listing,
    ):
        assert resolve_dspine2_snapshot(DRAFT_REPO, root.name) == root
        with pytest.raises(ValueError, match="pin"):
            resolve_dspine2_snapshot(DRAFT_REPO, "b" * 40)
        listing.assert_not_called()
    with (
        patch("huggingface_hub.constants.HF_HUB_OFFLINE", False),
        patch("huggingface_hub.list_repo_files", return_value=["model.safetensors"]),
        patch(
            "huggingface_hub.hf_hub_download",
            side_effect=[str(config), str(tmp_path / ("b" * 40) / "model.safetensors")],
        ),
    ):
        with pytest.raises(ValueError, match="Unexpected DSpine2 snapshot"):
            resolve_dspine2_snapshot(DRAFT_REPO)


def test_explicit_v2_does_not_silently_fall_back():
    args = SimpleNamespace(
        speculative_algorithm="DSPINE2",
        speculative_draft_model_path="example/unresolved",
    )
    assert server_args_uses_qwen4_dspine2(args)


@pytest.mark.parametrize(
    "key,value",
    [
        ("qsp_enable_dynamic_clusters", True),
        ("qsp_enable_query_steer", True),
        ("qsp_enable_tail_innovation", True),
        ("clsm_use_sink_gate", True),
        ("clsm_gate_mode", "dynamic"),
        ("tail_intermediate_size", 2048),
        ("tail_use_lm_head_emb", True),
        ("qsp_hop_layers", [0, 1, 2, 3]),
        ("qsp_minimal_spine", "false"),
        ("pass1_topk_cand", 1000),
        ("w_loc", 0),
        ("w_loc", 257),
        ("k_sel", 4096),
        ("num_proposals", 6),
        ("block_size", 16),
        ("gdn_layer_map", [None, None, 33, 35, 39]),
        ("qsa_num_heads", 8),
    ],
)
def test_incompatible_layout_fails_early(key, value):
    data = dspine2_config()
    data["dspine2_config"][key] = value
    with pytest.raises(ValueError, match=key):
        Qwen4DSpine2Config.for_serving(data)


def test_explicit_features_and_conflicting_metadata():
    data = dspine2_config()
    del data["dspine2_config"]["qsp_minimal_spine"]
    with pytest.raises(ValueError, match="qsp_minimal_spine"):
        Qwen4DSpine2Config.for_serving(data)
    data = dspine2_config()
    data["dflash_config"]["block_size"] = 4
    with pytest.raises(ValueError, match="block_size"):
        Qwen4DSpine2Config.for_serving(data)


def test_small_vocab_is_for_kernel_tests_only():
    data = dspine2_config()
    data["vocab_size"] = 16384
    assert Qwen4DSpine2Config.from_hf_config(data).vocab_size == 16384
    with pytest.raises(ValueError, match="vocabulary"):
        Qwen4DSpine2Config.for_serving(data)


def test_checkpoint_compatibility_before_device_packing():
    torch = pytest.importorskip("torch")
    cfg = Qwen4DSpine2Config.for_serving(dspine2_config())
    expected = _dspine2_shapes(cfg)
    assert len(expected) == 181
    weights = {
        key: torch.empty(shape, device="meta", dtype=torch.bfloat16)
        for key, shape in expected.items()
    }
    weights["bridge.core_ids"] = torch.arange(cfg.qsp_core_k)
    cfg.validate_weights(weights)
    for name, wrong_shape in [
        ("tail_corrector.gate_proj.weight", (2048, 6144)),
        ("bridge.raw_inv_temp", (4,)),
        ("layers.0.qsa_reader.q_proj.weight", (4096, 2048)),
    ]:
        with pytest.raises(ValueError, match=name):
            cfg.validate_weights(
                {**weights, name: torch.empty(wrong_shape, device="meta")}
            )
    missing = weights.copy()
    del missing["norm.weight"]
    with pytest.raises(ValueError, match="norm.weight"):
        cfg.validate_weights(missing)
    with pytest.raises(ValueError, match="Unexpected"):
        cfg.validate_weights(
            {**weights, "tail_corrector.lm_norm.weight": torch.ones(1)}
        )
    for invalid in (-1, cfg.vocab_size, 1):
        weights["bridge.core_ids"][0] = invalid
        with pytest.raises(ValueError, match="core_ids"):
            cfg.validate_weights(weights)
