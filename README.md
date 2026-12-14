# Explainable Pneumonia Detection from Chest X-rays

A chest X-ray pneumonia screening model that shows where it looked, tested on data from a second hospital.

**Live demo:** https://ss0032-commits.github.io/pneumonia-xai/ — the model runs in your browser; the image never leaves your device.

> Decision support only. This is a student research prototype, not a medical device.

## Results

| Model | Kermany test AUC | Recall | Specificity | RSNA (external) AUC | RSNA recall |
| --- | --- | --- | --- | --- | --- |
| ResNet50 | 0.979 | 0.992 | 0.718 | 0.934 | 0.922 |
| **DenseNet121** | **0.981** | **0.997** | 0.722 | **0.943** | 0.887 |
| EfficientNet-B0 | 0.975 | 0.974 | **0.833** | 0.926 | 0.851 |

- **Internal test** (Kermany, 624 X-rays): DenseNet121 missed 1 of 390 pneumonia cases.
- **New hospital** (RSNA, 2,000 adult X-rays, same threshold): AUC drops under 0.05, but recall falls 7–12 points. A threshold tuned at one site must be re-checked on local data.
- **Explanations** (Grad-CAM, Grad-CAM++ vs automatic lung masks): heatmaps put 1.2–1.3× more energy on the lungs than chance on Kermany and 1.3–1.6× on RSNA, but more than half lies outside the lungs. The most accurate model (DenseNet121) has the least lung-focused explanations.

![Internal vs external performance](figures/06_internal_vs_external.jpg)

## What is in this repository

| Folder | Contents |
| --- | --- |
| `notebooks/` | `Pneumonia_XAI_Project.ipynb`: the whole pipeline for Google Colab, step by step |
| `app/` | Gradio app (`app.py`) with Grad-CAM heatmap and PDF summary, plus `config.json` |
| `docs/` | The project website with the in-browser demo (served by GitHub Pages) |
| `results/` | Result tables (CSV) and the chosen thresholds |
| `figures/` | All figures used in the report |
| `report/` | Project report (Word) |

## Method

1. **Data:** Kermany paediatric chest X-ray dataset (5,856 images), re-split by patient ID. 149 patients that also appear in the original test folder (457 images) were removed from training. External test: 1,000 Normal and 1,000 Lung Opacity images from the RSNA Pneumonia Detection Challenge.
2. **Models:** ResNet50, DenseNet121 and EfficientNet-B0 from ImageNet weights; 3 epochs on the new head (lr 1e-3), then up to 10 on all layers (lr 1e-4, cosine), weighted cross-entropy, 224 × 224, no flips.
3. **Threshold:** highest cut-off with validation recall ≥ 0.95; test sets never used to choose.
4. **Explanations:** Grad-CAM and Grad-CAM++ (`pytorch-grad-cam`), scored against lung masks from `torchxrayvision`.
5. **Deployment:** a Gradio app, and a static website running the model with ONNX Runtime Web.

## Run it yourself

**Notebook:** open `notebooks/Pneumonia_XAI_Project.ipynb` in Google Colab, select a T4 GPU, and run the cells in order. You need a free Kaggle API key (`kaggle.json`) and to accept the RSNA competition rules on Kaggle.

**Gradio app:** the trained weights (`model.pt`, about 28 MB) are not in this repository because of GitHub's file-size limits. The notebook saves them to Google Drive (`pneumonia_project/app/model.pt`). Put `model.pt` next to `app.py`, then:

```bash
cd app
pip install -r requirements.txt
GRADIO_SHARE=1 python app.py
```

**Website locally:** `cd docs && python3 -m http.server 8000`, then open http://localhost:8000.

## Team

Shiv Sharma (RA2311003012377) and Soham Singh (RA2311003012391), Batch B414. Guide: Dr. M. Janani, Department of Computing Technologies, School of Computing, SRM Institute of Science and Technology.

## Data and references

- Kermany et al. (2018), *Identifying medical diagnoses and treatable diseases by image-based deep learning*, Cell.
- RSNA Pneumonia Detection Challenge (2018), Kaggle; Shih et al. (2019), Radiology: Artificial Intelligence.
- Selvaraju et al. (2017), Grad-CAM; Chattopadhay et al. (2018), Grad-CAM++.
- Cohen et al. (2022), TorchXRayVision.
- ONNX Runtime Web (Microsoft, MIT licence) is included in `docs/ort/`.
