"""Poids compressés en mémoire graphique, en PyTorch seul (donc sur toutes les cartes).

Un gros modèle passe l'essentiel de sa mémoire dans les poids de ses couches linéaires. On les
garde en 8 bits (ou 4) et on ne décompresse que ceux de la couche en cours de calcul. Les poids
en 4 bits peuvent même rester dans la mémoire du PC : chaque couche les envoie à la carte au
moment de s'en servir (keep_in_ram).
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torch import nn

GROUP = 32        # poids qui partagent la même échelle, en 4 bits
MIN_SIZE = 60000  # une couche plus petite ne rapporterait presque rien


class Compact8(nn.Module):
    """Couche linéaire en 8 bits, une échelle par ligne."""

    def __init__(self, weight, bias, dtype):
        super().__init__()
        weight = weight.float()
        scale = weight.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
        self.register_buffer("packed", (weight / scale).round().to(torch.int8))
        self.register_buffer("scale", scale.to(dtype))
        self.register_buffer("bias", None if bias is None else bias.detach().to(dtype))

    def weight(self):
        return self.packed.to(self.scale.dtype).mul_(self.scale)

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)


class Compact4(nn.Module):
    """Couche linéaire en 4 bits, une échelle et un minimum par groupe de GROUP poids."""

    def __init__(self, weight, bias, dtype):
        super().__init__()
        self.shape, self.dtype = weight.shape, dtype
        groups = weight.float().reshape(-1, GROUP)
        low, high = groups.amin(1, keepdim=True), groups.amax(1, keepdim=True)
        scale = ((high - low) / 15).clamp(min=1e-8)
        q = ((groups - low) / scale).round().clamp(0, 15).to(torch.uint8)
        # Poids 0 à 15 du groupe dans les 4 bits de droite, 16 à 31 dans ceux de gauche.
        half = GROUP // 2
        packed = q[:, :half] | (q[:, half:] << 4)
        # Tout dans un seul bloc d'octets : un seul envoi à la carte par couche.
        self.register_buffer("block", torch.cat(
            [packed.flatten(), scale.to(dtype).flatten().view(torch.uint8), low.to(dtype).flatten().view(torch.uint8)]))
        self.register_buffer("bias", None if bias is None else bias.detach().to(dtype))

    def weight(self, device=None):
        block = self.block.to(device, non_blocking=True) if device is not None else self.block
        size = self.shape.numel() // 2
        packed = block[:size].view(-1, GROUP // 2)
        scale, low = block[size:].view(self.dtype).view(2, -1, 1)
        q = torch.cat((packed & 15, packed >> 4), 1).to(self.dtype)
        return torch.addcmul(low, q, scale).view(self.shape)

    def forward(self, x):
        return F.linear(x, self.weight(x.device), self.bias)


def compress(module: nn.Module, bits: int, dtype) -> None:
    """Remplace les grosses couches linéaires de `module` par leur version compressée."""
    for name, child in list(module.named_children()):
        conv1d = type(child).__name__ == "Conv1D"  # couche linéaire de GPT-2, poids transposés
        if not (isinstance(child, nn.Linear) or conv1d) or child.weight.numel() < MIN_SIZE:
            compress(child, bits, dtype)
            continue
        weight = child.weight.detach()
        if conv1d:
            weight = weight.t().contiguous()
        small = bits == 4 and weight.shape[1] % GROUP == 0
        setattr(module, name, (Compact4 if small else Compact8)(weight, child.bias, dtype))
        child.weight = None  # rendu tout de suite : la version d'origine ne sert plus


def keep_in_ram(module: nn.Module) -> None:
    """Les poids en 4 bits restent dans la mémoire du PC, même après module.to(carte)."""
    for layer in module.modules():
        if isinstance(layer, Compact4):
            block = layer.block.pin_memory()  # mémoire que la carte lit directement
            del layer.block
            layer.__dict__["block"] = block   # plus un « buffer » : .to() ne le déplace pas


def link_speed(device: str, enough: float, patience: float = 1.5) -> float:
    """Vitesse d'envoi du PC vers la carte, en Go/s. La liaison d'une carte au repos tourne au
    ralenti et met un moment à accélérer : on insiste, jusqu'à `patience` secondes."""
    size = 64 * 2**20
    data = torch.empty(size, dtype=torch.uint8).pin_memory()
    best, begin = 0.0, time.perf_counter()
    while best < enough and time.perf_counter() - begin < patience:
        start = time.perf_counter()
        data.to(device)
        best = max(best, size / 2**30 / (time.perf_counter() - start))
    return best
