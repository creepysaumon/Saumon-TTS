"""Choix de l'accélérateur de calcul : GPU NVIDIA, AMD, Intel, Apple Silicon ou processeur.

PyTorch expose les cartes NVIDIA (CUDA) et AMD (ROCm) sous le même nom « cuda » ;
les GPU Intel sous « xpu » et les puces Apple sous « mps ». install.bat / install.sh
installent la variante de PyTorch qui correspond à la carte détectée.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)

# Ordre de préférence en mode automatique.
DEVICES = ("cuda", "xpu", "mps", "cpu")


def prepare_environment() -> None:
    """À appeler avant le premier import de torch."""
    # Sur Apple Silicon, les opérations que Metal ne sait pas faire passent sur le
    # processeur au lieu de faire échouer la synthèse.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def is_available(torch, device: str) -> bool:
    try:
        if device == "cpu":
            return True
        if device == "cuda":
            return bool(torch.cuda.is_available())
        if device == "xpu":
            return hasattr(torch, "xpu") and bool(torch.xpu.is_available())
        if device == "mps":
            backend = getattr(getattr(torch, "backends", None), "mps", None)
            return backend is not None and bool(backend.is_available())
    except Exception as exc:  # pilote absent ou cassé : on considère le GPU indisponible
        log.warning("Test du périphérique %s impossible : %s", device, exc)
    return False


def pick_device(torch, requested: str = "auto") -> str:
    """Le périphérique demandé s'il est disponible, sinon le meilleur disponible."""
    if requested in DEVICES and requested != "auto":
        if is_available(torch, requested):
            return requested
        log.warning("Périphérique « %s » indisponible : choix automatique.", requested)
    for device in DEVICES:
        if is_available(torch, device):
            return device
    return "cpu"


def describe(torch, device: str) -> str:
    """Nom lisible de l'accélérateur, par ex. « GPU AMD (ROCm) : Radeon RX 7900 XTX »."""
    if device == "cuda":
        kind = "GPU AMD (ROCm)" if getattr(torch.version, "hip", None) else "GPU NVIDIA (CUDA)"
        name = _safe(lambda: torch.cuda.get_device_name(0))
    elif device == "xpu":
        kind, name = "GPU Intel (XPU)", _safe(lambda: torch.xpu.get_device_name(0))
    elif device == "mps":
        kind, name = "GPU Apple Silicon (Metal)", ""
    else:
        return "Processeur (lent)"
    return f"{kind} : {name}" if name else kind


def _safe(fn) -> str:
    try:
        return str(fn() or "")
    except Exception:
        return ""


def keep_full_speed() -> bool:
    """Windows bride les programmes en arrière-plan (mode « efficacité ») : pendant un stream,
    la synthèse devient deux fois plus lente. On demande à ne pas l'être, pour l'appli seule."""
    import sys

    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        state = PowerThrottling(1, 1, 0)  # vitesse d'exécution : jamais bridée
        return bool(kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))
    except (OSError, AttributeError):  # Windows trop ancien
        return False
