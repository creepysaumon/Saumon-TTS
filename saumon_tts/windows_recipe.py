"""Ce que l'installation Windows met dans python/ : versions, adresses, empreintes.

Seulement des valeurs. La mise à jour compare ce fichier : s'il change, l'installation est
refaite chez tous les utilisateurs. Si tu changes une version ici, augmente aussi RECIPE :
c'est lui qui rattrape ceux qui sautent des versions (voir windows_install.outdated).
"""

# 1 = ce qu'installait install.bat jusqu'à la version 0.4.0
RECIPE = 1

# version courte : (version complète, empreinte SHA-256 du zip « embed-amd64 » de python.org)
PYTHON = {
    "3.11": ("3.11.9", "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b"),
    "3.12": ("3.12.10", "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"),
}
PYTHON_URL = "https://www.python.org/ftp/python/{version}/python-{version}-embed-amd64.zip"
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

_TORCH = ["torch==2.8.0", "torchaudio==2.8.0", "--index-url"]
_WHL = "https://download.pytorch.org/whl/"
_ROCM = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"

# carte : (Python, fin du numéro de version de PyTorch, place à prévoir en Go, commandes pip)
TORCH = {
    "cpu": ("3.11", "+cpu", 4, [[*_TORCH, _WHL + "cpu"]]),
    "cuda": ("3.11", "+cu128", 10, [[*_TORCH, _WHL + "cu128"]]),
    "xpu": ("3.11", "+xpu", 10, [[*_TORCH, _WHL + "xpu"]]),
    # PyTorch pour AMD sous Windows n'existe que pour Python 3.12 (et PyTorch 2.9.1).
    "rocm": ("3.12", "+rocm7.2.1", 12, [
        [_ROCM + "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
         _ROCM + "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
         _ROCM + "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl"],
        ["--no-build-isolation", _ROCM + "rocm-7.2.1.tar.gz"],
        [_ROCM + "torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
         _ROCM + "torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"],
        # Moteur classique (coqui-tts) : exige torchcodec à partir de PyTorch 2.9
        ["torchcodec>=0.8,<0.9"],
    ]),
}
