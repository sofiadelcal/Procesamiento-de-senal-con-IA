import torch
import torch.nn as nn

class DenoisingAutoencoder(nn.Module):
    """
    Autoencoder convolucional 1D simple para denoise de audio mono.
    Entrada/salida: (batch, 1, T)
    """
    def __init__(self):
        super().__init__()
        # Encoder
        self.enc = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, stride=2, padding=7),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=15, stride=2, padding=7),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=15, stride=2, padding=7),
            nn.ReLU(inplace=True),
        )
        # Decoder (inversa aproximada del encoder)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=15, stride=2, padding=7, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(32, 16, kernel_size=15, stride=2, padding=7, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(16, 1, kernel_size=15, stride=2, padding=7, output_padding=1),
        )

    def forward(self, x):
        z = self.enc(x)
        y = self.dec(z)
        return y
