"""Single-image inference helpers for the three project tasks.

Used by the Streamlit app (app.py) but has no Streamlit dependency, so it can also be
imported from a notebook:

    from src import inference as inf
    model, names = inf.load_classifier()
    inf.classify(model, names, Image.open("bird.jpg"))
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from src.data.transforms import get_eval_transform, lab_to_rgb, rgb_to_lab
from src.models.caption import load_captioner
from src.models.classifier import ImageClassifier
from src.models.colorization import ResNet18UNetColorizer
from src.models.encoder import TransferLearningEncoder

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "processed" / "metadata"

CONFIGS = {
    "classification": "configs/cls_resnet18.yaml",
    "colorization": "configs/color.yaml",
    "caption": "configs/caption.yaml",
}


# --------------------------------------------------------------------------- basics
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(task: str) -> dict:
    with open(ROOT / CONFIGS[task], "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def checkpoint_path(task: str) -> Path:
    return ROOT / load_config(task)["output"]["checkpoint"]


def checkpoint_status() -> dict[str, dict]:
    """{task: {"path": Path, "ready": bool}} -- tells the UI which models can run."""
    out = {}
    for task in CONFIGS:
        p = checkpoint_path(task)
        out[task] = {"path": p, "ready": p.exists()}
    return out


def prepare_image(image: Image.Image, max_side: int = 1600) -> Image.Image:
    """Fix phone-photo rotation, force RGB and cap the size so inference stays fast."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side))
    return image


def _load_state(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    return state


# --------------------------------------------------------------------------- class names
def pretty_class_name(file_name: str) -> str:
    """'Black_Footed_Albatross_0007_796138.jpg' -> 'Black Footed Albatross'."""
    stem = re.sub(r"_\d{4}_\d+\.[A-Za-z]+$", "", str(file_name))
    return stem.replace("_", " ")


def load_class_names(num_classes: int = 200) -> list[str]:
    """label index -> species name, recovered from the processed metadata CSVs."""
    names: dict[int, str] = {}
    for csv in ("train.csv", "validation.csv", "test.csv"):
        path = META / csv
        if not path.exists():
            continue
        df = pd.read_csv(path, usecols=["file_name", "label"])
        for label, file_name in zip(df["label"], df["file_name"]):
            names.setdefault(int(label), pretty_class_name(file_name))
        if len(names) >= num_classes:
            break
    return [names.get(i, f"Class {i}") for i in range(num_classes)]


def random_test_sample() -> dict | None:
    """A random image from the processed test split (handy for demos)."""
    path = META / "test.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, usecols=["image_path", "file_name", "label"])
    row = df.iloc[random.randrange(len(df))]
    image_path = ROOT / str(row["image_path"])
    if not image_path.exists():
        return None
    return {"path": image_path, "species": pretty_class_name(row["file_name"]), "label": int(row["label"])}


# --------------------------------------------------------------------------- classification
def load_classifier():
    """Returns (model, class_names). Raises FileNotFoundError if the checkpoint is missing."""
    cfg = load_config("classification")
    ckpt = ROOT / cfg["output"]["checkpoint"]
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    m = cfg["model"]
    encoder = TransferLearningEncoder(name=m["name"], pretrained=False)  # weights come from the checkpoint
    model = ImageClassifier(encoder, num_classes=m.get("num_classes", 200), dropout=m.get("dropout", 0.3))
    model.load_state_dict(_load_state(ckpt))
    model.to(get_device()).eval()
    return model, load_class_names(m.get("num_classes", 200))


@torch.inference_mode()
def classify(model, class_names: list[str], image: Image.Image, topk: int = 5) -> list[tuple[str, float]]:
    """Top-k (species, probability) pairs, most likely first."""
    size = load_config("classification")["data"]["image_size"]
    x = get_eval_transform(size)(prepare_image(image)).unsqueeze(0).to(get_device())
    probs = F.softmax(model(x), dim=1)[0]
    values, indices = probs.topk(min(topk, probs.numel()))
    return [(class_names[i], float(v)) for v, i in zip(values.tolist(), indices.tolist())]


# --------------------------------------------------------------------------- colorization
def load_colorizer():
    cfg = load_config("colorization")
    ckpt = ROOT / cfg["output"]["checkpoint"]
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model = ResNet18UNetColorizer(pretrained_imagenet=False, encoder_checkpoint=None, freeze_encoder=True)
    model.load_state_dict(_load_state(ckpt))
    return model.to(get_device()).eval()


@torch.inference_mode()
def colorize(model, image: Image.Image, max_side: int = 900) -> tuple[Image.Image, Image.Image]:
    """Returns (grayscale input, colorized result).

    The network sees a 224x224 grayscale version; the predicted colour channels are then
    upsampled and combined with the full-resolution lightness channel, so the output keeps the
    detail of the original image.
    """
    size = load_config("colorization")["data"]["image_size"]
    device = get_device()
    rgb = prepare_image(image, max_side=max_side)

    small = TF.to_tensor(rgb.resize((size, size), Image.BICUBIC))
    l_small, _ = rgb_to_lab(small)                                  # [1, S, S] in [-1, 1]
    pred_ab = model(l_small.repeat(3, 1, 1).unsqueeze(0).to(device))  # [1, 2, S, S]
    pred_ab = F.interpolate(pred_ab, size=(rgb.height, rgb.width), mode="bilinear", align_corners=False)

    l_full, _ = rgb_to_lab(TF.to_tensor(rgb))                       # [1, H, W]
    out = lab_to_rgb(l_full.unsqueeze(0).to(device), pred_ab).squeeze(0).cpu()

    gray = ((l_full.squeeze(0) + 1.0) / 2.0).clamp(0, 1)
    return TF.to_pil_image(gray).convert("RGB"), TF.to_pil_image(out)


# --------------------------------------------------------------------------- captioning
def load_captioning():
    """Returns (model, vocab, cfg)."""
    cfg = load_config("caption")
    ckpt = ROOT / cfg["output"]["checkpoint"]
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model, vocab = load_captioner(ckpt, get_device())
    return model, vocab, cfg


@torch.inference_mode()
def caption(model, vocab, cfg: dict, image: Image.Image, beam_size: int | None = None) -> str:
    inf = cfg.get("inference", {})
    beam = beam_size if beam_size is not None else inf.get("beam_size", 3)
    max_len = inf.get("max_len", cfg["text"]["max_len"])
    x = get_eval_transform(cfg["data"]["image_size"])(prepare_image(image)).unsqueeze(0).to(get_device())
    if beam <= 1:
        ids = model.generate_greedy(x, max_len)[0].tolist()
    else:
        ids = model.generate_beam(x, beam, max_len, inf.get("length_penalty", 0.7))
    text = vocab.decode(ids).strip()
    return (text[:1].upper() + text[1:] + ".") if text else "(no caption generated)"
