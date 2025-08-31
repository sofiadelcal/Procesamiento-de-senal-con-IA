import numpy as np
import torch
from torch.utils.data import Dataset

def db_to_linear(db):
    return 10.0 ** (db / 10.0)

def add_awgn(clean, snr_db):
    # Retorna señal ruidosa con SNR (dB) aproximado
    p_signal = np.mean(clean**2) + 1e-12
    p_noise = p_signal / db_to_linear(snr_db)
    noise = np.random.randn(*clean.shape) * np.sqrt(p_noise)
    return clean + noise

def synth_clean_wave(sample_rate: int, length: int):
    """ Genera suma de 1–3 senoidales aleatorias con envolvente suave. """
    t = np.arange(length) / float(sample_rate)
    ntones = np.random.randint(1, 4)
    y = np.zeros_like(t)
    for _ in range(ntones):
        f = np.random.uniform(200, 3000)  # Hz
        amp = np.random.uniform(0.3, 0.9)
        phase = np.random.uniform(0, 2*np.pi)
        y += amp * np.sin(2*np.pi*f*t + phase)
    # Envolvente (fade in/out)
    fade_len = int(0.02 * sample_rate)
    window = np.ones_like(y)
    window[:fade_len] = np.linspace(0.0, 1.0, fade_len)
    window[-fade_len:] = np.linspace(1.0, 0.0, fade_len)
    y *= window
    # Normaliza
    y /= (np.max(np.abs(y)) + 1e-9)
    return y.astype(np.float32)

class OnTheFlySineDataset(Dataset):
    """
    Genera (noisy, clean) en cada __getitem__.
    """
    def __init__(self, n_samples=4000, sample_rate=16000, segment_len=8192, snr_db_min=-5, snr_db_max=10):
        self.n = n_samples
        self.fs = sample_rate
        self.L = segment_len
        self.snr_min = snr_db_min
        self.snr_max = snr_db_max

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        clean = synth_clean_wave(self.fs, self.L)
        snr = np.random.uniform(self.snr_min, self.snr_max)
        noisy = add_awgn(clean, snr).astype(np.float32)
        # To torch tensors (B, C, T)
        clean_t = torch.from_numpy(clean).unsqueeze(0)              # float32
        noisy_t = torch.from_numpy(noisy).unsqueeze(0)              # float32
        return noisy_t, clean_t
