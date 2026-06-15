import torch
import torch.nn.functional as F
import math


def get_default_device():
    """Pick GPU if available, else CPU"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')

cpu=torch.device('cpu')

device = get_default_device()



def motion_blur_kernel(size: int, angle: float,device=device) -> torch.Tensor:
    """
    Generate a 2D motion blur kernel.
    size : int   -> length of the blur (kernel size)
    angle: float -> angle in degrees (0 = horizontal, 90 = vertical)
    """
    # Start with zeros
    kernel = torch.zeros((size, size), dtype=torch.float32,device=device)

    # Center coordinates
    center = (size - 1) / 2
    angle = math.radians(angle)

    # Draw a line across the kernel
    for i in range(size):
        x = int(center + (i - center) * math.cos(angle))
        y = int(center + (i - center) * math.sin(angle))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0

    # Normalize
    kernel /= kernel.sum()
    return kernel

def apply_motion_blur(x: torch.Tensor, size: int = 15, angle: float = 0.0) -> torch.Tensor:
    """
    Apply motion blur to image tensor.
    x: [C,H,W] or [1,C,H,W] (torch.Tensor)
    """
    kernel = motion_blur_kernel(size, angle)
    kH, kW = kernel.shape
    kernel = kernel.unsqueeze(0).unsqueeze(0)  # [1,1,kH,kW]
    if x.dim() == 3:  # [C,H,W]
        x = x.unsqueeze(0)  # -> [1,C,H,W]
    kernel = kernel.repeat(x.shape[1], 1, 1, 1)  # [C,1,kH,kW]
    pad = (kW // 2, kH // 2)
    x_blur = F.conv2d(x, kernel, padding=pad, groups=x.shape[1])
    return x_blur.squeeze(0)



