import numpy as np
import os
from ligotools.utils import whiten, write_wavfile, reqshift

# ------------------------------------------------------------
# Basic synthetic data for quick checks
# ------------------------------------------------------------
def test_whiten_output_shape():
    """whiten() should return an array with the same shape as the input."""
    strain = np.random.randn(4096)
    freqs = np.fft.rfftfreq(len(strain), 1/4096)
    interp_psd = lambda f: np.ones_like(f)
    dt = 1/4096
    white = whiten(strain, interp_psd, dt)
    assert white.shape == strain.shape
    assert not np.isnan(white).any()

def test_reqshift_frequency_shift():
    """reqshift() should shift frequencies correctly (energy preserved)."""
    fs = 4096
    t = np.linspace(0, 1, fs)
    tone = np.sin(2*np.pi*100*t)
    shifted = reqshift(tone, fshift=200, sample_rate=fs)
    assert shifted.shape == tone.shape
    # energy should remain roughly the same
    ratio = np.abs(np.mean(shifted**2) / np.mean(tone**2))
    assert 0.5 < ratio < 2.0

def test_write_wavfile_creates_file(tmp_path):
    """write_wavfile() should create a valid wav file."""
    fs = 4096
    data = np.sin(2*np.pi*100*np.linspace(0, 1, fs))
    fname = tmp_path / "test.wav"
    write_wavfile(str(fname), fs, data)
    # file should exist and be non-empty
    assert fname.exists()
    assert fname.stat().st_size > 0
