from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import math
import torch
import torch.nn.functional as F

def compute_classification_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }
@torch.no_grad()
def compute_colorization_metrics(pred_rgb: torch.Tensor, target_rgb: torch.Tensor) -> dict[str, float]:
    """
    Compute image reconstruction metrics for Task 2.1 Colorization on RGB tensors in [0, 1].
    - MAE: Mean Absolute Error (lower is better, 0 = identical)
    - PSNR: Peak Signal-to-Noise Ratio in dB (higher is better)
    """
    pred = pred_rgb.clamp(0.0, 1.0)
    target = target_rgb.clamp(0.0, 1.0)

    mae = F.l1_loss(pred, target).item()
    mse = F.mse_loss(pred, target).item()

    if mse <= 1e-10:
        psnr = 100.0
    else:
        psnr = 10.0 * math.log10(1.0 / mse)

    return {
        "mae": round(mae, 6),
        "psnr": round(psnr, 4),
    }