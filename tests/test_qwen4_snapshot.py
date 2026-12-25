"""Offline tests for Qwen4 DSpine2 weight selection and snapshot loading."""

import json
import pytest

from sglang_dspine.qwen4.config import (
    _local_weights,
    load_dspine2_weights,
)

INDEX = "model.safetensors.index.json"


@pytest.mark.parametrize(
    "names",
    [
        ["new.safetensors", "old.safetensors"],
        ["checkpoint.pt", "pytorch_model.bin"],
        ["model-00001-of-00002.safetensors"],
    ],
)
def test_no_unindexed_merging(tmp_path, names):
    for name in names:
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        _local_weights(tmp_path)


@pytest.mark.parametrize(
    "value", [None, {}, [], "../other.safetensors", "/tmp/file.safetensors", "old.pt"]
)
def test_invalid_index_rejected(tmp_path, value):
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": {"test": value}}))
    with pytest.raises(ValueError, match="Invalid DSpine2 shard"):
        _local_weights(tmp_path)


def test_index_requires_unique_names_and_all_shards(tmp_path):
    index = tmp_path / INDEX
    index.write_text('{"weight_map":{"x":"a.safetensors","x":"b.safetensors"}}')
    with pytest.raises(ValueError, match="Duplicate key"):
        _local_weights(tmp_path)
    index.write_text('{"weight_map":{"x":"a.safetensors","y":"b.safetensors"}}')
    (tmp_path / "a.safetensors").touch()
    with pytest.raises(FileNotFoundError, match="b.safetensors"):
        _local_weights(tmp_path)
    (tmp_path / "b.safetensors").touch()
    (tmp_path / "model.safetensors").touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        _local_weights(tmp_path)


def test_only_indexed_shards_loaded_and_exact_keys_checked(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    mapping = {"model.a": "a.safetensors", "b": "b.safetensors"}
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": mapping}))
    (tmp_path / "unlisted.safetensors").write_bytes(b"must never be opened")
    for i, (key, shard) in enumerate(mapping.items()):
        st.save_file({key: torch.tensor([i])}, tmp_path / shard)
    weights = load_dspine2_weights(tmp_path, "cpu")
    assert {k: v.item() for k, v in weights.items()} == {"a": 0, "b": 1}
    mapping["model.a"], mapping["b"] = mapping["b"], mapping["model.a"]
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError, match="does not match"):
        load_dspine2_weights(tmp_path, "cpu")


@pytest.mark.parametrize("name", ["weights.pt", "pytorch_model.bin"])
def test_single_legacy_tensor_file(tmp_path, name):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    weights = {"model.norm.weight": torch.arange(4)}
    torch.save({"model": weights} if name.endswith(".pt") else weights, tmp_path / name)
    actual = load_dspine2_weights(tmp_path, "cpu")
    assert torch.equal(actual["norm.weight"], weights["model.norm.weight"])
