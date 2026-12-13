from __future__ import annotations

from torchvision import transforms


def resolve_image_size(data_cfg: dict) -> int | tuple[int, int]:
    """Return data.image_size (int, square) or (height, width) if both
    data.image_height and data.image_width are set (keeps the 3:4 photos undistorted)."""
    height, width = data_cfg.get("image_height"), data_cfg.get("image_width")
    if height and width:
        return int(height), int(width)
    return int(data_cfg.get("image_size", 224))


def _hw(image_size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(image_size, (tuple, list)):
        return int(image_size[0]), int(image_size[1])
    return int(image_size), int(image_size)


def build_transforms(
    image_size: int | tuple[int, int] = 224,
    train: bool = False,
    horizontal_flip: bool = True,
    rotation_degrees: float = 10.0,
):
    """ImageNet-compatible preprocessing for pretrained torchvision models."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    if train:
        ops = [transforms.Resize(_hw(image_size))]
        if horizontal_flip:
            ops.append(transforms.RandomHorizontalFlip())
        if rotation_degrees > 0:
            ops.append(transforms.RandomRotation(rotation_degrees))
        ops.extend([transforms.ToTensor(), normalize])
        return transforms.Compose(ops)

    return transforms.Compose([
        transforms.Resize(_hw(image_size)),
        transforms.ToTensor(),
        normalize,
    ])
