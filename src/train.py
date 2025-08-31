import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from model import DenoisingAutoencoder
from dataset import OnTheFlySineDataset
from utils import save_wav

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = OnTheFlySineDataset(n_samples=args.n_train, sample_rate=args.sample_rate,
                              segment_len=args.segment_len, snr_db_min=-5, snr_db_max=10)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    net = DenoisingAutoencoder().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    crit = nn.MSELoss()

    losses = []
    net.train()
    for epoch in range(1, args.epochs + 1):
        runloss = 0.0
        for noisy, clean in dl:
            noisy = noisy.to(device)   # (B, 1, T)
            clean = clean.to(device)
            opt.zero_grad()
            out = net(noisy)
            loss = crit(out, clean)
            loss.backward()
            opt.step()
            runloss += loss.item()
        runloss /= len(dl)
        losses.append(runloss)
        print(f"Epoch {epoch}/{args.epochs} - loss={{runloss:.6f}}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(net.state_dict(), "checkpoints/model.pt")

    # Curva de pérdida (una figura, sin subplots, sin colores específicos)
    os.makedirs("assets", exist_ok=True)
    plt.figure()
    plt.plot(losses, label="train MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("assets/loss.png", dpi=150)
    plt.close()

    # Pequeña demo: genera un ejemplo y guarda WAVs + figura de comparación
    net.eval()
    with torch.no_grad():
        noisy, clean = ds[0]
        noisy = noisy.unsqueeze(0).to(device)   # (1, 1, T)
        clean = clean.unsqueeze(0).to(device)
        den = net(noisy).cpu().squeeze().numpy()
        noisy_np = noisy.cpu().squeeze().numpy()
        clean_np = clean.cpu().squeeze().numpy()

    save_wav("assets/clean.wav", clean_np, args.sample_rate)
    save_wav("assets/noisy.wav", noisy_np, args.sample_rate)
    save_wav("assets/denoised.wav", den, args.sample_rate)

    # Figura única con 3 curvas (sin subplots)
    plt.figure()
    N = len(clean_np)
    t = np.arange(N) / float(args.sample_rate)
    plt.plot(t, clean_np, label="Clean")
    plt.plot(t, noisy_np, label="Noisy")
    plt.plot(t, den, label="Denoised")
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.title("Clean vs Noisy vs Denoised")
    plt.legend()
    plt.tight_layout()
    plt.savefig("assets/demo_plot.png", dpi=150)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample_rate", type=int, default=16000)
    ap.add_argument("--segment_len", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    train(args)

if __name__ == "__main__":
    main()
