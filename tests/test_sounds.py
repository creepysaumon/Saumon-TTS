"""Bruitages : « (fart) »."""

import numpy as np
import pytest

from saumon_tts import sounds
from saumon_tts.engine import SAMPLE_RATE


@pytest.mark.parametrize("seed", range(30))
def test_fart_is_clean(seed):
    audio = sounds.fart(SAMPLE_RATE, np.random.default_rng(seed))
    assert audio.dtype == np.float32 and np.isfinite(audio).all()
    assert 0.2 * SAMPLE_RATE < audio.size < 3.3 * SAMPLE_RATE
    assert 0.5 < np.abs(audio).max() <= 1.0
    # son grave : l'essentiel de l'énergie sous 1,5 kHz
    spec = np.abs(np.fft.rfft(audio)) ** 2
    freqs = np.fft.rfftfreq(audio.size, 1 / SAMPLE_RATE)
    assert spec[freqs < 1500].sum() / spec.sum() > 0.8


def test_farts_are_all_different():
    farts = [sounds.make_sound("fart", SAMPLE_RATE) for _ in range(8)]
    sizes = {f.size for f in farts}
    assert len(sizes) == 8  # longueurs toutes différentes
