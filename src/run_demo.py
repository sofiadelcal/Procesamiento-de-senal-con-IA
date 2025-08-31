# Genera un dataset sintético, entrena 1–3 épocas y deja todo listo para screenshot.
import subprocess, sys

if __name__ == "__main__":
    # Llama internamente a train.py con hiperparámetros "rápidos"
    cmd = [sys.executable, "src/train.py", "--epochs", "3", "--batch_size", "64", "--n_train", "2000", "--segment_len", "8192"]
    print("Ejecutando:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print("\nListo. Revisa la carpeta assets/ para loss.png y demo_plot.png, y checkpoints/ para el modelo.")
