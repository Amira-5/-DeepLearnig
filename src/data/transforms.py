import torch
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(image_size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_eval_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# --- Colorization Color-Space Utilities (Task 2.1) ---

def rgb_to_lab(rgb_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert an RGB tensor in [0, 1] of shape [3, H, W] (or [B, 3, H, W])
    into normalized L in [-1, 1] (shape [..., 1, H, W]) and ab in [-1, 1] (shape [..., 2, H, W]).
    """
    squeeze = False
    if rgb_tensor.ndim == 3:
        rgb_tensor = rgb_tensor.unsqueeze(0)
        squeeze = True

    mask = rgb_tensor > 0.04045
    rgb_lin = torch.where(
        mask,
        torch.pow((rgb_tensor + 0.055) / 1.055, 2.4),
        rgb_tensor / 12.92,
    )

    r, g, b = rgb_lin[:, 0:1], rgb_lin[:, 1:2], rgb_lin[:, 2:3]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    epsilon = 0.008856
    kappa = 903.3

    def f(t):
        return torch.where(
            t > epsilon,
            torch.pow(t.clamp(min=1e-8), 1.0 / 3.0),
            (kappa * t + 16.0) / 116.0,
        )

    fx, fy, fz = f(x), f(y), f(z)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)

    L_norm = (L / 50.0) - 1.0
    ab_norm = (torch.cat([a, b_ch], dim=1) / 110.0).clamp(-1.0, 1.0)

    if squeeze:
        L_norm = L_norm.squeeze(0)
        ab_norm = ab_norm.squeeze(0)

    return L_norm, ab_norm


def lab_to_rgb(L_norm: torch.Tensor, ab_norm: torch.Tensor) -> torch.Tensor:
    """
    Convert normalized L in [-1, 1] ([B, 1, H, W]) and ab in [-1, 1] ([B, 2, H, W])
    back into an RGB tensor in [0, 1] ([B, 3, H, W]).
    """
    squeeze = False
    if L_norm.ndim == 3:
        L_norm = L_norm.unsqueeze(0)
        ab_norm = ab_norm.unsqueeze(0)
        squeeze = True

    L = (L_norm + 1.0) * 50.0
    a = ab_norm[:, 0:1] * 110.0
    b_ch = ab_norm[:, 1:2] * 110.0

    fy = (L + 16.0) / 116.0
    fx = (a / 500.0) + fy
    fz = fy - (b_ch / 200.0)

    epsilon = 0.008856
    kappa = 903.3

    xr = torch.where(fx ** 3 > epsilon, fx ** 3, (116.0 * fx - 16.0) / kappa)
    yr = torch.where(L > kappa * epsilon, ((L + 16.0) / 116.0) ** 3, L / kappa)
    zr = torch.where(fz ** 3 > epsilon, fz ** 3, (116.0 * fz - 16.0) / kappa)

    x = xr * 0.95047
    y = yr * 1.00000
    z = zr * 1.08883

    r_lin =  3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin =  0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    rgb_lin = torch.cat([r_lin, g_lin, b_lin], dim=1).clamp(min=0.0)

    rgb = torch.where(
        rgb_lin > 0.0031308,
        1.055 * torch.pow(rgb_lin.clamp(min=1e-8), 1.0 / 2.4) - 0.055,
        12.92 * rgb_lin,
    ).clamp(0.0, 1.0)

    if squeeze:
        rgb = rgb.squeeze(0)

    return rgb