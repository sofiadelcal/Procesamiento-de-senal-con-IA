# Denoising Autoencoder 1D para Audio (PyTorch)

Modelo básico de **IA para procesamiento de señales**: un *autoencoder deconvolutivo 1D* que
reduce ruido en audio de una sola pista (mono). Incluye scripts para **entrenar** y
**aplicar** el modelo a tus propios `.wav`.

> Ideal como entrega académica: código en Python + PyTorch, instrucciones reproducibles, y
> recursos para generar una **captura de ejecución** (`assets/loss.png` y `assets/demo_plot.png`) tras correr el demo.

---

## Estructura

```
signal-ai-denoiser/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ src/
│  ├─ model.py
│  ├─ dataset.py
│  ├─ utils.py
│  ├─ train.py
│  ├─ denoise.py
│  └─ run_demo.py
├─ checkpoints/          # (se crea al entrenar; guarda model.pt)
└─ assets/               # (salidas: WAVs y gráficas)
```

## Requisitos

- Python 3.9+
- Recomendado: entorno virtual `venv` o `conda`

Instala dependencias:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

## 1) Demo rápido (genera datos sintéticos, entrena poco y guarda salidas)

```bash
python src/run_demo.py
```

Al terminar verás en `assets/`:
- `clean.wav`, `noisy.wav`, `denoised.wav` (audios de ejemplo)
- `loss.png` (curva de pérdida)
- `demo_plot.png` (gráfica comparativa onda limpia/ruidosa/filtrada)

> **Captura de ejecución:** puedes usar una screenshot del terminal corriendo `run_demo.py`
> y/o las gráficas generadas en `assets/`.

## 2) Entrenamiento “completo” (parámetros editables)

```bash
python src/train.py --epochs 5 --batch_size 64 --n_train 4000 --segment_len 8192
```

Ajusta `--epochs`, `--n_train`, etc. El modelo final queda en `checkpoints/model.pt`.

## 3) Denoisar tu propio archivo WAV

```bash
python src/denoise.py --input ruta/a/tu_audio.wav --output assets/tu_audio_denoised.wav     --checkpoint checkpoints/model.pt --sample_rate 16000 --segment_len 8192
```

> Para mejores resultados, usa 16 kHz mono. Si no lo está, re-muestrea previamente (p. ej. con Audacity).

---

## ¿Cómo funciona el modelo? (resumen)
Usamos un **autoencoder convolucional 1D**:
- **Encoder**: Conv1D con *stride* para comprimir temporalmente y extraer características.
- **Decoder**: ConvTranspose1D (deconvoluciones) para reconstruir la señal limpia.
- **Pérdida**: MSE entre salida y señal limpia.
- **Datos**: fragmentos de audio con ruido sintético (SNR aleatorio).

Durante `run_demo.py`, se generan ondas limpias (sumas de senos) y se les añade ruido;
con unas pocas épocas ya se ve mejora básica.

---

## Subir a GitHub (ejemplo)

```bash
git init
git add -A
git commit -m "Initial commit: 1D audio denoiser (PyTorch)"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/signal-ai-denoiser.git
git push -u origin main
```

> Luego entrega el **enlace del repositorio** y adjunta la **captura de la ejecución**.

---

## Licencia
MIT
