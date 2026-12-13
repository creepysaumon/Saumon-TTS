"""Choix de l'accélérateur (NVIDIA, AMD, Intel, Apple, processeur) avec un torch simulé."""

from types import SimpleNamespace

import pytest

from saumon_tts import accel


def fake_torch(cuda=False, xpu=None, mps=False, hip=None, cuda_name="Carte", xpu_name="Intel Arc A770"):
    t = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda i: cuda_name),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        version=SimpleNamespace(hip=hip, cuda=None if hip else "12.8"),
    )
    if xpu is not None:  # les vieux torch n'ont pas torch.xpu
        t.xpu = SimpleNamespace(is_available=lambda: xpu, get_device_name=lambda i: xpu_name)
    return t


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, "cpu"),
        ({"cuda": True}, "cuda"),
        ({"cuda": True, "hip": "6.4"}, "cuda"),
        ({"xpu": True}, "xpu"),
        ({"xpu": False}, "cpu"),
        ({"mps": True}, "mps"),
        ({"cuda": True, "xpu": True, "mps": True}, "cuda"),
        ({"xpu": True, "mps": True}, "xpu"),
    ],
)
def test_auto_picks_best(kwargs, expected):
    assert accel.pick_device(fake_torch(**kwargs), "auto") == expected


def test_requested_device_used_when_available():
    assert accel.pick_device(fake_torch(cuda=True, xpu=True), "xpu") == "xpu"
    assert accel.pick_device(fake_torch(cuda=True), "cpu") == "cpu"


def test_unavailable_request_falls_back_to_auto():
    assert accel.pick_device(fake_torch(mps=True), "cuda") == "mps"
    assert accel.pick_device(fake_torch(), "xpu") == "cpu"
    assert accel.pick_device(fake_torch(cuda=True), "n'importe quoi") == "cuda"


def test_broken_driver_counts_as_unavailable():
    def boom():
        raise RuntimeError("pilote cassé")

    t = fake_torch(xpu=True)
    t.cuda.is_available = boom
    assert accel.pick_device(t, "auto") == "xpu"


def test_torch_without_mps_backend():
    t = fake_torch()
    del t.backends.mps
    assert not accel.is_available(t, "mps")


@pytest.mark.parametrize(
    "kwargs, device, expected",
    [
        ({"cuda": True, "cuda_name": "RTX 5080"}, "cuda", "GPU NVIDIA (CUDA) : RTX 5080"),
        ({"cuda": True, "hip": "6.4", "cuda_name": "Radeon RX 7900 XTX"}, "cuda", "GPU AMD (ROCm) : Radeon RX 7900 XTX"),
        ({"xpu": True}, "xpu", "GPU Intel (XPU) : Intel Arc A770"),
        ({"mps": True}, "mps", "GPU Apple Silicon (Metal)"),
        ({}, "cpu", "Processeur (lent)"),
    ],
)
def test_describe(kwargs, device, expected):
    assert accel.describe(fake_torch(**kwargs), device) == expected


def test_describe_without_name():
    t = fake_torch(cuda=True)
    t.cuda.get_device_name = lambda i: (_ for _ in ()).throw(RuntimeError())
    assert accel.describe(t, "cuda") == "GPU NVIDIA (CUDA)"


def test_mps_fallback_enabled(monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    accel.prepare_environment()
    import os

    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"


def test_keep_full_speed():
    """Demande à Windows de ne pas brider l'appli en arrière-plan ; sans effet ailleurs."""
    import sys

    from saumon_tts import accel

    assert accel.keep_full_speed() is (sys.platform == "win32")


@pytest.mark.parametrize("used, expected", [(0, 15.0), (13, 3.0)])
def test_free_memory_counts_other_programs(monkeypatch, used, expected):
    """Windows : le pilote annonce 15 Go libres alors qu'un jeu en occupe 13 sur 16."""
    info = SimpleNamespace(mem_get_info=lambda: (15 * 2**30, 16 * 2**30))
    monkeypatch.setattr(accel, "windows_memory_used", lambda: used * 2**30)
    assert accel.free_memory(SimpleNamespace(cuda=info), "cuda") == expected


def test_free_memory_unknown():
    assert accel.free_memory(None, "cpu") is None and accel.free_memory(None, "mps") is None
    assert accel.free_memory(SimpleNamespace(), "xpu") is None  # carte muette : pas de plantage


def test_windows_counter_never_fails():
    assert accel.windows_memory_used() >= 0


@pytest.mark.parametrize("error, expected", [
    (RuntimeError("CUDA error: an illegal memory access was encountered"), "carte"),
    (RuntimeError("cuDNN error: CUDNN_STATUS_EXECUTION_FAILED"), "carte"),
    (RuntimeError("HIP error: the operation cannot be performed"), "carte"),
    (RuntimeError("level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)"), "carte"),
    (RuntimeError("Invalid buffer size: 12.00 GiB"), "carte"),
    (TypeError("Cannot convert a MPS Tensor to float64 dtype"), "carte"),
    (NotImplementedError("The operator 'aten::x' is not currently implemented"), "absente"),
    (RuntimeError('"addmm_impl" not implemented for \'Half\''), "absente"),
    (RuntimeError("tensor a (3) must match tensor b (4)"), "inconnue"),
    (FileNotFoundError("C:/gpu/voix.wav"), "non"), (ConnectionResetError("cuda"), "non"),
    (accel.DownloadError("cuda"), "non"), (AssertionError("400 tokens"), "non"), (KeyError("xx"), "non"),
])
def test_card_problem(error, expected):
    assert accel.card_problem(error) == expected


def test_card_problem_out_of_memory():
    import torch

    assert accel.card_problem(torch.OutOfMemoryError("plein")) == "carte"


def test_retry_delay_grows_up_to_30_minutes(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(accel, "time", SimpleNamespace(monotonic=lambda: now[0]))
    retry, waits = accel.CardRetry(), []
    for _ in range(7):
        retry.failed()
        start = now[0]
        while not retry.ready():
            now[0] += 10
        waits.append(now[0] - start)
    assert waits == [120, 240, 480, 960, 1800, 1800, 1800]
    retry.worked()
    retry.failed(for_good=True)
    now[0] += 1e9
    assert not retry.ready()
