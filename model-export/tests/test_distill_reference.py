"""检查入库的蒸馏 DiT 开环夹具，无需外部权重。"""

import numpy as np
import pytest
import torch
from dit.sampler import make_t_span
from tools import common
from tools.record_distill_dit import REFERENCE, load_inputs, verify


def test_distill_reference():
    inputs = load_inputs()
    with np.load(REFERENCE) as data:
        for key, expected in inputs.items():
            np.testing.assert_array_equal(data[key], expected, strict=True)
        ref = data["latent_ref"]
        assert ref.shape == (len(inputs["mu"]), 64, 4) and ref.dtype == np.float32  # [N,64,patch_size]
        assert np.isfinite(ref).all() and np.all(np.linalg.norm(ref, axis=(1, 2)) > 0)
        assert data["cfg_value"].item() == 2.0
        assert data["sway_sampling_coef"].item() == 1.0
        assert data["distill_use_dt"].item() == 0
        grid = make_t_span(10, 1.0, "cpu", torch.float32).numpy()
        np.testing.assert_array_equal(data["t_span"], grid)
        assert data["checkpoint_sha256"].item() == common.DISTILL_DIT_SHA256


def test_reject_wrong_reference():
    with np.load(REFERENCE) as saved:
        data = dict(saved)
    data["latent_ref"][0, 0, 0] += 0.01
    with pytest.raises(AssertionError):
        verify(REFERENCE, data)


def test_checkpoint_digest(tmp_path, monkeypatch):
    from tools.export_weights import collect_dit_distill

    checkpoint = tmp_path / "model.safetensors"
    monkeypatch.setattr(common, "DISTILL_DIT_SAFETENSORS", checkpoint)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        collect_dit_distill(checkpoint)
