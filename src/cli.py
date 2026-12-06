import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml
from PIL import Image
from torchvision.transforms import functional as TF

from src.data.transforms import lab_to_rgb, rgb_to_lab
from src.evaluation.classification import evaluate_classification
from src.training.classification import train_classification
from src.training.colorization import build_colorizer, train_colorization
from src.training.trainer import get_device
from src.visualization.colorization_vis import (
    evaluate_and_visualize_colorization,
    plot_colorization_curves,
)


def predict_single_colorization(cfg: dict, image_path: str, out_path: str = "outputs/figures/color_predict.png") -> None:
    device = get_device()
    image_size = cfg["data"]["image_size"]

    rgb_pil = Image.open(image_path).convert("RGB")
    rgb_pil = TF.resize(rgb_pil, [image_size, image_size])
    rgb_tensor = TF.to_tensor(rgb_pil)

    L_norm, _ = rgb_to_lab(rgb_tensor)
    input_l = L_norm.repeat(3, 1, 1).unsqueeze(0).to(device)  # [1, 3, H, W]

    model = build_colorizer(cfg).to(device)
    model.load_state_dict(torch.load(cfg["output"]["checkpoint"], map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        pred_ab = model(input_l)
        pred_rgb = lab_to_rgb(input_l[:, 0:1], pred_ab).squeeze(0).cpu()

    gray_img = ((L_norm.squeeze(0) + 1.0) / 2.0).clamp(0.0, 1.0).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    axes[0].imshow(gray_img, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title("Grayscale Input")
    axes[1].imshow(pred_rgb.permute(1, 2, 0).numpy())
    axes[1].set_title("Colorized Output")
    axes[2].imshow(rgb_tensor.permute(1, 2, 0).numpy())
    axes[2].set_title("Original Image")
    for ax in axes:
        ax.axis("off")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved single-image colorization output to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="CUB-200-2011 Multimodal Pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # Train
    p_train = sub.add_parser("train")
    p_train.add_argument("--task", required=True, choices=["classification", "colorization", "caption"])
    p_train.add_argument("--config", default=None)
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--max-batches", type=int, default=None)

    # Evaluate
    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--task", required=True, choices=["classification", "colorization", "caption"])
    p_eval.add_argument("--config", default=None)
    p_eval.add_argument("--split", default="test", choices=["train", "val", "test"])
    p_eval.add_argument("--beam-size", type=int, default=None, help="Captioning only: 1 = greedy, >1 = beam search")

    # Predict
    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--task", required=True, choices=["classification", "colorization", "caption"])
    p_pred.add_argument("--config", default=None)
    p_pred.add_argument("--image", required=True)
    p_pred.add_argument("--out", default=None, help="Output figure path (task-specific default)")
    p_pred.add_argument("--beam-size", type=int, default=None, help="Captioning only: 1 = greedy, >1 = beam search")

    args = parser.parse_args()

    default_configs = {
        "classification": "configs/cls_resnet18.yaml",
        "colorization": "configs/color.yaml",
        "caption": "configs/caption.yaml",
    }
    config_path = args.config or default_configs[args.task]
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.command == "train":
        if args.epochs is not None:
            cfg["train"]["epochs"] = args.epochs
        if args.max_batches is not None:
            cfg["train"]["max_batches"] = args.max_batches

        if args.task == "classification":
            train_classification(cfg)
        elif args.task == "colorization":
            train_colorization(cfg)
            plot_colorization_curves(cfg["output"]["history"])
        else:
            from src.training.captioning import train_captioning
            from src.visualization.caption_vis import plot_caption_curves

            train_captioning(cfg)
            plot_caption_curves(cfg["output"]["history"])

    elif args.command == "evaluate":
        if args.task == "classification":
            evaluate_classification(cfg, split=args.split)
        elif args.task == "colorization":
            evaluate_and_visualize_colorization(cfg, split=args.split)
        else:
            from src.evaluation.captioning import evaluate_captioning

            evaluate_captioning(cfg, split=args.split, beam_size=args.beam_size)

    elif args.command == "predict":
        if args.task == "colorization":
            predict_single_colorization(cfg, args.image, out_path=args.out or "outputs/figures/color_predict.png")
        elif args.task == "caption":
            from src.evaluation.captioning import predict_caption

            predict_caption(cfg, args.image, out_path=args.out or "outputs/figures/caption_predict.png",
                            beam_size=args.beam_size)
        else:
            raise NotImplementedError(f"Prediction for {args.task} is not implemented yet.")


if __name__ == "__main__":
    main()