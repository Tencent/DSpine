import json

import pytest

pytest.importorskip("mlx.core")

from dspine_mlx.qwen4 import loader  # noqa: E402


def write(tmp_path, **change):
    text = {**loader.TARGET_SHAPE, **change}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text}))


def test_qwen4_35b_build_is_accepted(tmp_path):
    write(tmp_path)
    assert loader.resolve_target(str(tmp_path)) == tmp_path.resolve()


@pytest.mark.parametrize(
    "key,value", [("model_type", "qwen3_5_text"), ("num_hidden_layers", 64)]
)
def test_other_models_are_refused_before_download(tmp_path, monkeypatch, key, value):
    import huggingface_hub

    write(tmp_path, **{key: value})
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda repo, name: str(tmp_path / name)
    )
    monkeypatch.setattr(loader, "resolve", lambda p: pytest.fail("downloaded"))
    with pytest.raises(ValueError, match=key):
        loader.resolve_target("org/other-model")


@pytest.mark.parametrize(
    "installed,engine", [("0.8.7", "omlx"), ("0.8.6", "mlx-vlm"), (None, "mlx-vlm")]
)
def test_default_engine(monkeypatch, installed, engine):
    def version(name):
        if installed is None:
            raise loader.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(loader, "version", version)
    assert loader.default_engine() == engine
