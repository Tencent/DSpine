"""CPU checks for runtime confidence calibration maps, prefix slicing, and lookup tables."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from sglang_dspine.verification import calibration as cal_mod
from sglang_dspine.verification.calibration import (
    FORMAT,
    SAMPLED_PROBABILITY_SOURCE,
    ConfidenceCalibrator,
    load_calibration_models,
    load_calibration_tables,
)


def _numpy_reference(model: dict, raw: np.ndarray) -> np.ndarray:
    raw = np.clip(np.asarray(raw, dtype=np.float64), 0.0, 1.0)
    kind = model["kind"]
    if kind == "identity":
        return raw
    if kind == "table":
        table = np.asarray(model["probabilities"], dtype=np.float64)
        if "boundaries" in model:
            idx = np.searchsorted(np.asarray(model["boundaries"], dtype=np.float64), raw, side="left")
        else:
            idx = np.clip((raw * table.shape[-1]).astype(int), 0, table.shape[-1] - 1)
        return table[np.arange(raw.shape[-1]), idx]
    eps = float(model.get("eps", 1e-6))
    p = np.clip(raw, eps, 1.0 - eps)
    logits = np.log(p) - np.log1p(-p)
    if kind == "temperature":
        z = logits / np.asarray(model["temperature"], dtype=np.float64)
    elif kind == "logit":
        z = logits * np.asarray(model["scale"], dtype=np.float64) + np.asarray(model["offset"], dtype=np.float64)
    else:
        raise ValueError(kind)
    return np.exp(-np.logaddexp(0.0, -z))


def test_parametric_and_table_calibrators_match_reference_and_preserve_order():
    probe = np.array(
        [[0.0, 0.5, 1.0], [1.0, 0.0, 0.25], [0.8, 0.99, 0.6]],
        dtype=np.float32,
    )
    grid_1d = np.broadcast_to(np.linspace(0.0, 1.0, 101, dtype=np.float32)[:, None], (101, 3)).copy()
    models = [
        {"kind": "identity", "gamma": 3},
        {"kind": "temperature", "gamma": 3, "temperature": [0.8, 1.25, 2.0], "eps": 1e-6},
        {"kind": "logit", "gamma": 3, "scale": [0.45, 0.45, 0.45], "offset": [0.2, -0.3, -0.7], "eps": 1e-6},
        {
            "kind": "table",
            "gamma": 3,
            "probabilities": np.linspace(0.05, 0.98, 16).reshape(1, 16).repeat(3, axis=0).tolist(),
            "monotonic": True,
        },
    ]
    for spec in models:
        cal = ConfidenceCalibrator(spec)
        expected = _numpy_reference(spec, probe)
        actual = cal(torch.tensor(probe)).numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(
            cal.prefix_survival(torch.tensor(probe)).numpy(),
            np.cumprod(expected, axis=1),
            atol=1e-5,
            rtol=1e-5,
        )
        curve = cal(torch.tensor(grid_1d)).numpy()
        assert np.all(np.diff(curve, axis=0) >= -1e-7)
        assert torch.all(torch.diff(cal.prefix_survival(torch.tensor(probe)), dim=-1) <= 0)


def test_logit_grid_boundaries_keep_float64_precision_near_one():
    eps = 1e-6
    bins = 1024
    limit = math.log((1.0 - eps) / eps)
    logits = np.linspace(-limit, limit, bins, dtype=np.float64)
    reps = 1.0 / (1.0 + np.exp(-logits))
    reps[0], reps[-1] = 0.0, 1.0
    boundaries = (1.0 / (1.0 + np.exp(-0.5 * (logits[1:] + logits[:-1])))).tolist()
    parametric = {"kind": "logit", "gamma": 3, "scale": [0.216] * 3, "offset": [-0.3, 0.1, 0.5], "eps": eps}
    probs = _numpy_reference(parametric, np.broadcast_to(reps[:, None], (bins, 3))).T.tolist()
    table = {
        "kind": "table",
        "gamma": 3,
        "probabilities": probs,
        "boundaries": boundaries,
        "monotonic": True,
    }
    runtime = ConfidenceCalibrator(table)
    assert runtime.boundaries.dtype == torch.float64
    edge = np.asarray(boundaries[::31], dtype=np.float32)
    probe = np.r_[0.0, 1.0, edge, np.nextafter(edge, np.float32(0.0)), np.nextafter(edge, np.float32(1.0))].astype(
        np.float32
    )
    raw = np.broadcast_to(probe[:, None], (len(probe), 3)).copy()
    np.testing.assert_allclose(runtime(torch.tensor(raw)).numpy(), _numpy_reference(table, raw), atol=1e-7)


def test_packaged_calibration_artifact_loads_cleanly_and_slices_prefixes():
    cal_path = Path(cal_mod.__file__).with_name("calibration.json")
    artifact = json.loads(cal_path.read_text(encoding="utf-8"))
    assert artifact["format"] == FORMAT
    assert artifact["confidence_sources"]["sampled"] == SAMPLED_PROBABILITY_SOURCE
    assert set(artifact) == {
        "format",
        "gamma",
        "lookup_grid",
        "lookup_bins",
        "confidence_source",
        "confidence_sources",
        "families",
    }

    full_models = load_calibration_models(artifact, gamma=15)
    full_tables = load_calibration_tables(artifact, gamma=15)
    assert set(full_models) == {"greedy", "sampled"}
    for gamma in (1, 4, 7, 15):
        sliced = load_calibration_models(artifact, gamma=gamma)
        probe = torch.linspace(0.05, 0.95, 17, dtype=torch.float32).unsqueeze(-1).expand(17, gamma)
        for mode in ("greedy", "sampled"):
            assert sliced[mode].probabilities.shape == (gamma, artifact["lookup_bins"])
            torch.testing.assert_close(
                sliced[mode].probabilities, full_tables[mode][:gamma]
            )
            full_probe = torch.cat([probe, torch.full((17, 15 - gamma), 0.5)], dim=-1)
            torch.testing.assert_close(
                sliced[mode](probe), full_models[mode](full_probe)[:, :gamma]
            )


def test_runtime_rejects_invalid_fitted_parameters():
    with pytest.raises(ValueError, match="positive"):
        ConfidenceCalibrator({"kind": "temperature", "gamma": 1, "temperature": [0]})
    with pytest.raises(ValueError, match="positive"):
        ConfidenceCalibrator({"kind": "logit", "gamma": 1, "scale": [-0.5], "offset": [0.0]})
    with pytest.raises(ValueError, match="decreases"):
        ConfidenceCalibrator({"kind": "table", "gamma": 1, "probabilities": [[0.8, 0.2]], "monotonic": True})
    with pytest.raises(ValueError, match="boundaries"):
        ConfidenceCalibrator(
            {"kind": "table", "gamma": 1, "probabilities": [[0.2, 0.8]], "boundaries": [0.8, 0.2]}
        )
