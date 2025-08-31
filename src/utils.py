import numpy as np
import soundfile as sf

def save_wav(path, y, sr):
    # Asegura rango -1..1 y tipo float32
    y = np.asarray(y, dtype=np.float32)
    mx = max(1e-9, float(np.max(np.abs(y))))
    y = y / mx if mx > 1.0 else y
    sf.write(path, y, sr, subtype="PCM_16")

def chunk_overlap(x, chunk, hop):
    """Itera sobre x devolviendo ventanas con solapamiento."""
    for start in range(0, max(1, len(x) - chunk + 1), hop):
        yield start, x[start:start+chunk]
