"""Shared image preprocessing for PyTorch training and ONNX inference."""

import numpy as np
from PIL import Image

IMAGE_SIZE = 224

IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
).reshape(1, 1, 1, 3)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
).reshape(1, 1, 1, 3)


def resize_and_pad(image, image_size=IMAGE_SIZE):
    """Resize the shorter side and add dynamic white padding without distortion."""

    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL Image.")

    if image_size <= 0:
        raise ValueError("image_size must be positive.")

    image = image.convert("RGB")
    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")

    # Resize the shorter side to image_size.
    if width < height:
        new_width = image_size
        new_height = int(height * image_size / width)
    else:
        new_height = image_size
        new_width = int(width * image_size / height)

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    # Create a square canvas while preserving the resized image geometry.
    side = max(new_width, new_height)

    left = (side - new_width) // 2
    top = (side - new_height) // 2

    canvas = Image.new(
        "RGB",
        (side, side),
        (255, 255, 255)
    )

    canvas.paste(image, (left, top))

    return canvas.resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR
    )


def normalize_batch(images):
    """Convert NHWC uint8 images into normalized NCHW float32 arrays."""

    images = np.asarray(images)

    if images.ndim != 4:
        raise ValueError("Expected a 4D NHWC image batch.")

    if images.shape[-1] != 3:
        raise ValueError("Expected RGB images with 3 channels.")

    if images.shape[1:3] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Expected {IMAGE_SIZE}x{IMAGE_SIZE} images, "
            f"received {images.shape[1:3]}."
        )

    images = images.astype(np.float32) / 255.0

    images = (images - IMAGENET_MEAN) / IMAGENET_STD

    return np.ascontiguousarray(
        images.transpose(0, 3, 1, 2),
        dtype=np.float32
    )


def preprocess_image(image, image_size=IMAGE_SIZE):
    """Preprocess one PIL image into a normalized CHW float32 array."""

    image = resize_and_pad(image, image_size)

    images = np.asarray(image, dtype=np.uint8)[None, ...]

    return normalize_batch(images)[0]


def get_torch_transform(image_size=IMAGE_SIZE):
    """Build a PyTorch-compatible transform using the shared implementation."""

    import torch
    from torchvision import transforms

    return transforms.Lambda(
        lambda image: torch.from_numpy(
            preprocess_image(image, image_size)
        )
    )
