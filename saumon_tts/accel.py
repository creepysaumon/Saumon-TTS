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


def windows_memory_used() -> int:
    """Octets occupés sur la carte graphique par tous les programmes, d'après les compteurs de
    Windows (toutes marques). Avec plusieurs cartes : la plus occupée. 0 si on ne sait pas."""
    import sys

    if sys.platform != "win32":
        return 0
    import ctypes
    from ctypes import wintypes

    class Item(ctypes.Structure):  # PDH_FMT_COUNTERVALUE_ITEM_W, valeur entière
        _fields_ = [("name", wintypes.LPWSTR), ("status", wintypes.DWORD), ("value", ctypes.c_longlong)]

    query, counter = ctypes.c_void_p(), ctypes.c_void_p()
    try:
        pdh = ctypes.WinDLL("pdh")
        if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)):
            return 0
    except (OSError, AttributeError):
        return 0
    try:
        path = "\\GPU Adapter Memory(*)\\Dedicated Usage"
        if (pdh.PdhAddEnglishCounterW(query, path, None, ctypes.byref(counter))
                or pdh.PdhCollectQueryData(query)):
            return 0
        size, count, large = wintypes.DWORD(0), wintypes.DWORD(0), 0x400  # PDH_FMT_LARGE
        pdh.PdhGetFormattedCounterArrayW(counter, large, ctypes.byref(size), ctypes.byref(count), None)
        if not size.value:
            return 0
        buffer = ctypes.create_string_buffer(size.value)
        if pdh.PdhGetFormattedCounterArrayW(counter, large, ctypes.byref(size), ctypes.byref(count), buffer):
            return 0
        items = ctypes.cast(buffer, ctypes.POINTER(Item))
        return max((items[i].value for i in range(count.value)), default=0)
    finally:
        pdh.PdhCloseQuery(query)


def free_memory(torch, device: str) -> float | None:
    """Mémoire graphique libre (Go), tous programmes compris. None si la carte ne le dit pas
    (Apple : mémoire partagée avec le processeur) ou sans carte graphique."""
    try:
        if device in ("cuda", "xpu"):
            free, total = getattr(torch, device).mem_get_info()
            # Sous Windows, le pilote oublie les autres programmes (un jeu, le moteur léger).
            return min(free, total - windows_memory_used()) / 2**30
    except Exception as exc:  # certains GPU Intel ne savent pas répondre
        log.info("Mémoire graphique libre inconnue : %s", exc)
    return None


def release_memory(torch, device: str) -> None:
    """Rend à la carte la mémoire que PyTorch gardait en réserve."""
    if device in ("cuda", "xpu"):
        _safe(getattr(torch, device).empty_cache)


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
