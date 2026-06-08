# DefectVision

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-ff4b4b)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

<p align="center">
  <img src="assets/banner.png" alt="DefectVision Banner" width="800"/>
</p>

**DefectVision** detects defects on **MVTec AD cable** images using a convolutional autoencoder trained on **normal (good) cables only**. High reconstruction error flags anomalies; a heatmap shows where the defect occurs.

---

## How It Works

| Step | Description |
|------|-------------|
| 🎓 **Train** | Autoencoder learns to reconstruct normal images (MSE loss, no defect labels) |
| 📊 **Score** | Per-pixel reconstruction error → mean error per image |
| 🗺️ **Localize** | Error map highlights defective regions |

```
Normal image  →  low error   →  GOOD ✅
Defect image  →  high error  →  DEFECT ❌ + heatmap
```

---

## Demo

<p align="center">
  <img src="assets/results/demo_screenshot.png" alt="Demo Screenshot" width="700"/>
</p>

*Placeholder — run the Streamlit app and save a screenshot to `assets/results/demo_screenshot.png`.*

---

## Architecture

<p align="center">
  <img src="assets/architecture.png" alt="Architecture Diagram" width="700"/>
</p>

**Convolutional Autoencoder (from scratch)**

- **Encoder:** 4× (Conv2d → BatchNorm → LeakyReLU → MaxPool)
- **Bottleneck:** Flatten → Linear → `latent_dim` → Linear → Unflatten
- **Decoder:** 4× (ConvTranspose2d → BatchNorm → ReLU) → RGB output
- **Anomaly score:** mean |original − reconstructed| per image

---

## Installation

```bash
git clone https://github.com/yourusername/defectvision.git
cd defectvision
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Requirements:** Python 3.11, PyTorch 2.x, CUDA optional.

---

## Usage

### 1. Prepare Data

Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) **cable** and place it under `data/raw/`:

```
data/raw/cable/train/good/
data/raw/cable/test/good/
data/raw/cable/test/<defect_types>/
```

```bash
python scripts/prepare_data.py
```

### 2. Train (good images only)

```bash
python scripts/train.py
python scripts/train.py --resume
python scripts/train.py --epochs 50
```

### 3. Evaluate

```bash
python scripts/evaluate.py
python scripts/evaluate.py --threshold 0.015
```

### 4. Predict Single Image

```bash
python scripts/predict.py --image path/to/image.jpg
python scripts/predict.py --image path/to/image.jpg --save
```

### 5. Streamlit Web App

```bash
streamlit run app/app.py
```

Open `http://localhost:8501` (port configurable in `config.yaml`).

---

## Dataset

**[MVTec AD — cable](https://www.mvtec.com/company/research/datasets/mvtec-ad)** only.

| Setting | Value |
|---------|-------|
| Product | Cable |
| Training data | `train/good/` only (85% train / 15% val split) |
| Test data | `test/good/` + all cable defect subfolders |

---

## Results

| Metric | Value |
|--------|-------|
| Accuracy | *Run evaluation* |
| Precision | *Run evaluation* |
| Recall | *Run evaluation* |
| F1 Score | *Run evaluation* |
| AUC-ROC | *Run evaluation* |

After evaluation, see `reports/summary.md` and plots in `assets/results/`.

---

## Project Structure

```
defectvision/
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_experiments.ipynb
│   └── 02_evaluation.ipynb
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── augmentation.py
│   └── utils.py
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── app/
│   ├── app.py
│   └── utils.py
├── models/
│   └── checkpoints/
├── assets/
│   └── results/
├── reports/
│   └── summary.md
├── config.yaml
├── requirements.txt
└── README.md
```

All hyperparameters live in **`config.yaml`** — no hardcoded training values in source code.

---

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `01_experiments.ipynb` | Data exploration, augmentation preview, training, reconstructions |
| `02_evaluation.ipynb` | Metrics, ROC, threshold analysis, baseline comparison |

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  Built with PyTorch · MVTec AD · Streamlit
</p>
