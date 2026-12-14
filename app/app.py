"""Pneumonia Screening Assistant - Gradio web app.
Needs in the same folder: model.pt, config.json (both exported by the notebook, Part 9).
Run locally / in Colab:   GRADIO_SHARE=1 python app.py
On Hugging Face Spaces it starts automatically.
"""
import os, json, tempfile, datetime
import numpy as np
import torch, torch.nn as nn
import gradio as gr
from PIL import Image
from torchvision import models, transforms as T
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from fpdf import FPDF

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "config.json")))
NAME, THR, SIZE = CFG["model_name"], CFG["threshold"], CFG["img_size"]


def build_model(name):
    if name == "resnet50":
        m = models.resnet50(weights=None); m.fc = nn.Linear(2048, 2)
    elif name == "densenet121":
        m = models.densenet121(weights=None); m.classifier = nn.Linear(1024, 2)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None); m.classifier[1] = nn.Linear(1280, 2)
    else:
        raise ValueError(name)
    return m


def target_layer(m, name):
    return {"resnet50": lambda: m.layer4[-1],
            "densenet121": lambda: m.features.denseblock4,
            "efficientnet_b0": lambda: m.features[-1]}[name]()


model = build_model(NAME)
model.load_state_dict(torch.load(os.path.join(HERE, "model.pt"), map_location="cpu"))
model.eval()
LAYER = target_layer(model, NAME)
TF = T.Compose([T.ToTensor(), T.Normalize(CFG["mean"], CFG["std"])])


def prep(img):
    # Same preprocessing as training: grayscale -> resize -> 3 channels
    return img.convert("L").resize((SIZE, SIZE), Image.BILINEAR).convert("RGB")


def make_pdf(rgb, overlay, prob, label):
    d = tempfile.mkdtemp()
    a, b = os.path.join(d, "xray.png"), os.path.join(d, "heatmap.png")
    rgb.save(a); Image.fromarray(overlay).save(b)
    pdf = FPDF(); pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Pneumonia Screening Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, "Generated: " + datetime.datetime.now().strftime("%d %b %Y, %H:%M"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Model: {NAME}   Decision threshold: {THR:.3f}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, f"Result: {label}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, f"Pneumonia probability: {prob*100:.1f}%", new_x="LMARGIN", new_y="NEXT")
    y = pdf.get_y() + 4
    pdf.image(a, x=15, y=y, w=85); pdf.image(b, x=110, y=y, w=85)
    pdf.set_y(y + 90)
    pdf.set_font("Helvetica", "I", 9)
    pdf.cell(85, 5, "Input X-ray"); pdf.cell(0, 5, "Grad-CAM heatmap (red = most influential)", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5, "DISCLAIMER: This is a research prototype for decision support only. "
                         "It is not a medical device and must not be used as a diagnosis. "
                         "All results must be reviewed by a qualified clinician.")
    path = os.path.join(d, "pneumonia_report.pdf"); pdf.output(path)
    return path


def analyse(img):
    if img is None:
        raise gr.Error("Please upload a chest X-ray image.")
    rgb = prep(img)
    x = TF(rgb)[None]
    with torch.no_grad():
        prob = torch.softmax(model(x), 1)[0, 1].item()
    pred = int(prob >= THR)
    label = "PNEUMONIA suspected" if pred else "NORMAL"
    with GradCAM(model=model, target_layers=[LAYER]) as cam:
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
    overlay = show_cam_on_image(np.asarray(rgb, dtype=np.float32) / 255.0, heat, use_rgb=True)
    pdf = make_pdf(rgb, overlay, prob, label)
    return label, {"Pneumonia": prob, "Normal": 1 - prob}, Image.fromarray(overlay), pdf


with gr.Blocks(title="Pneumonia Screening Assistant") as demo:
    gr.Markdown("# Explainable Pneumonia Screening Assistant\n"
                "Upload a frontal chest X-ray. The model predicts Normal vs Pneumonia and shows a "
                "Grad-CAM heatmap of the regions that drove the decision.\n\n"
                "**Decision support only, not a diagnostic tool.**")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Chest X-ray")
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column():
            out_label = gr.Textbox(label="Result")
            out_conf = gr.Label(label="Confidence")
            out_heat = gr.Image(label="Grad-CAM heatmap")
            out_pdf = gr.File(label="PDF summary")
    btn.click(analyse, inp, [out_label, out_conf, out_heat, out_pdf])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("GRADIO_SHARE") == "1")
