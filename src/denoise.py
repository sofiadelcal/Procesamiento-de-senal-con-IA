import argparse
import os
import numpy as np
import soundfile as sf
import torch
from model import DenoisingAutoencoder
from utils import chunk_overlap, save_wav

def load_wav(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim == 2:
        y = y.mean(axis=1)  # a mono
    return y, sr

def denoise_file(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Carga modelo
    net = DenoisingAutoencoder().to(device)
    sd = torch.load(args.checkpoint, map_location=device)
    net.load_state_dict(sd)
    net.eval()

    y, sr = load_wav(args.input)
    if sr != args.sample_rate:
        raise ValueError(f"El sample_rate de entrada {sr} != --sample_rate {args.sample_rate}. "
                         "Re-muestrea tu archivo a 16 kHz o ajusta --sample_rate.")

    # Procesa por ventanas solapadas y recombina (overlap-add)
    L = args.segment_len
    hop = L // 2  # 50% solape
    out = np.zeros_like(y, dtype=np.float32)
    win = np.hanning(L).astype(np.float32)
    acc = np.zeros_like(y, dtype=np.float32)

    with torch.no_grad():
        for start, seg in chunk_overlap(y, L, hop):
            if len(seg) < L:
                pad = np.zeros(L, dtype=np.float32)
                pad[:len(seg)] = seg
                seg = pad
            seg_t = torch.from_numpy(seg).view(1, 1, -1).to(device)
            den = net(seg_t).cpu().view(-1).numpy()
            # solapado
            out[start:start+L] += den[:min(L, len(out)-start)] * win[:min(L, len(out)-start)]
            acc[start:start+L] += win[:min(L, len(out)-start)]

    acc = np.where(acc < 1e-6, 1.0, acc)
    out = out / acc
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    save_wav(args.output, out, args.sample_rate)
    print(f"Guardado: {args.output}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="ruta a audio .wav (mono)")
    ap.add_argument("--output", default="assets/denoised.wav")
    ap.add_argument("--checkpoint", default="checkpoints/model.pt")
    ap.add_argument("--sample_rate", type=int, default=16000)
    ap.add_argument("--segment_len", type=int, default=8192)
    args = ap.parse_args()
    denoise_file(args)

if __name__ == "__main__":
    main()
