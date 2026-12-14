# Choisit la variante de PyTorch a installer selon la carte graphique.
# Ne sert plus qu'a l'install.bat des versions jusqu'a 0.4.0, pendant leur mise a jour : ne pas retirer.
# Les nouvelles versions utilisent saumon_tts/windows_install.py (choose_torch).
# Affiche une ligne : <variante>|<nom de la carte>   variante = cuda, rocm, xpu ou cpu
# La variable d'environnement SAUMON_TORCH (cuda, rocm, xpu, cpu) force le choix.
# -Names (pour les tests) remplace la liste des cartes lue dans Windows.
param([string[]]$Names)
$ErrorActionPreference = 'SilentlyContinue'
$testing = $PSBoundParameters.ContainsKey('Names')
if ($testing) { $cards = @($Names -split ';' | Where-Object { $_ }) }
else { $cards = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name } | Where-Object { $_ }) }
$forced = "$env:SAUMON_TORCH".Trim().ToLower()
if ($forced -in @('cuda', 'rocm', 'xpu', 'cpu')) { "$forced|choix force (SAUMON_TORCH)"; exit 0 }

$nvidia = $cards | Where-Object { $_ -match 'NVIDIA' } | Select-Object -First 1
if ($nvidia -or (-not $testing -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue))) { "cuda|$nvidia"; exit 0 }

# PyTorch ROCm pour Windows (AMD) : Radeon RX 7700 et plus, RX 9000, PRO W7700 et plus, AI PRO R9700.
$amd = $cards | Where-Object { $_ -match 'Radeon' -and $_ -match 'RX\s*(9\d{3}|7[7-9]\d{2})|PRO\s*W7[7-9]00|R9700' } | Select-Object -First 1
if ($amd) { "rocm|$amd"; exit 0 }

# GPU Intel Arc (cartes A/B et puces Core Ultra).
$intel = $cards | Where-Object { $_ -match 'Intel' -and $_ -match 'Arc' } | Select-Object -First 1
if ($intel) { "xpu|$intel"; exit 0 }

$other = $cards | Where-Object { $_ -match 'Radeon|AMD' } | Select-Object -First 1
if ($other) { "cpu|$other (non prise en charge par PyTorch sous Windows)"; exit 0 }
"cpu|"
