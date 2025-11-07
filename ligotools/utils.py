import numpy as np
from scipy.io import wavfile

def write_wavfile(filename, fs, data):
    d = np.int16(data / np.max(np.abs(data)) * 32767 * 0.9)
    wavfile.write(filename, int(fs), d)

def whiten(strain, interp_psd, dt):
    Nt = len(strain)
    freqs = np.fft.rfftfreq(Nt, dt)
    freq1 = np.linspace(0, 2048, Nt // 2 + 1)

    hf = np.fft.rfft(strain)
    norm = 1.0 / np.sqrt(interp_psd(freqs) / 2.0)
    white_hf = hf * norm
    white_ht = np.fft.irfft(white_hf, n=Nt)
    return white_ht

def reqshift(data, fshift=100, sample_rate=4096):
    """Frequency shift the signal by a constant."""
    x = np.fft.rfft(data)
    T = len(data) / float(sample_rate)
    df = 1.0 / T
    nbins = int(fshift / df)
    y = np.roll(x, nbins)
    y[0:nbins] = 0
    z = np.fft.irfft(y)
    return z