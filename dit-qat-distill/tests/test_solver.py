"""求解器对拍：时间网格与 assets/mock 一致；真实检查点逐帧（B=1、CPU FP32）复现 latent_ref。"""

import numpy as np
import pytest
import torch
from dit_qat import model, solver
from dit_qat.env import DEFAULT_CKPT_SHA256, MOCK_NPZ, N_TIMESTEPS, setup_determinism


@pytest.fixture(scope="module")
def mock():
    if not MOCK_NPZ.exists():
        pytest.skip("assets/mock/references/cfg/k12_single_v1/dit.npz 不存在")
    with np.load(MOCK_NPZ) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def teacher(mock):
    if not model.DEFAULT_CKPT.exists():
        pytest.skip("默认检查点不存在")
    assert str(mock["checkpoint_sha256"]) == DEFAULT_CKPT_SHA256, "mock 参考须由默认检查点生成"
    setup_determinism(4)
    est = model.build_locdit()
    model.load_checkpoint(est)
    est.eval()
    for p in est.parameters():
        p.requires_grad_(False)
    return est


def test_t_span_matches_mock(mock):
    ts = solver.make_t_span()
    assert ts.shape == (N_TIMESTEPS + 1,) and ts.dtype == torch.float32
    assert np.array_equal(ts.numpy(), mock["t_span"]), "时间网格须与参考逐位一致"
    assert ts[0] == 1.0 and ts[-1] == 0.0 and bool(torch.all(ts.diff() < 0))


def test_window_bounds():
    x, mu, cond = torch.randn(1, 64, 4), torch.randn(1, 64), torch.randn(1, 64, 4)
    with pytest.raises(ValueError):
        solver.rollout_window(None, x, mu, cond, 8, 3)


def _run_frames(est, data, idx):
    outs = []
    for i in idx:
        mu, cond, x0 = (torch.from_numpy(np.ascontiguousarray(data[k][i : i + 1])) for k in ("mu", "cond", "x0"))
        with torch.no_grad():
            outs.append(solver.rollout(est, mu, cond, x0)[-1].numpy())
    return np.concatenate(outs)


def test_solver_reproduces_reference_first_frames(teacher, mock):
    idx = list(range(4))
    got = _run_frames(teacher, mock, idx)
    diff = np.abs(got - mock["latent_ref"][:4]).max()
    assert diff <= 1e-6, f"前 4 帧 max|Δ|={diff:.3e}"


@pytest.mark.slow
def test_solver_reproduces_reference_all_frames(teacher, mock):
    got = _run_frames(teacher, mock, range(len(mock["mu"])))
    diff = np.abs(got - mock["latent_ref"]).max()
    g, r = got.reshape(len(got), -1), mock["latent_ref"].reshape(len(got), -1)
    cos = np.sum(g * r, 1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(r, axis=1))
    assert diff <= 1e-6 and cos.min() >= 0.999999, f"{len(got)} 帧 max|Δ|={diff:.3e} min cos={cos.min():.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="无 CUDA")
def test_solver_cuda_close_to_cpu_reference(teacher, mock):
    dev = torch.device("cuda")
    est = teacher.to(dev)
    got, refs = [], []
    with torch.no_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for i in range(8):
            mu, cond, x0 = (
                torch.from_numpy(np.ascontiguousarray(mock[k][i : i + 1])).to(dev) for k in ("mu", "cond", "x0")
            )
            got.append(solver.rollout(est, mu, cond, x0)[-1].cpu().numpy())
            refs.append(mock["latent_ref"][i : i + 1])
    got, refs = np.concatenate(got), np.concatenate(refs)
    g, r = got.reshape(8, -1), refs.reshape(8, -1)
    cos = np.sum(g * r, 1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(r, axis=1))
    assert cos.min() >= 0.99999 and np.abs(got - refs).max() <= 1e-4
