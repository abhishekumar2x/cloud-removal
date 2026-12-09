"""Pretrained and temporal single-band cloud-mask methods."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


MODEL_ID = "uga-gaim/CLIPSeg-CloudSEN12Plus-FFT"
SENTINEL2_MODEL_ID = "CloudSEN12+ UNetMobV2_V2 (13-band L1C)"
CLASS_NAMES = ("clear", "thick cloud", "thin cloud", "cloud shadow")
TILE_SIZE = 352
TILE_OVERLAP = 64


def load_pretrained_cloud_model():
    """Load the CloudSEN12+ fine-tuned CLIPSeg model and processor."""
    import torch
    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPSegProcessor.from_pretrained(MODEL_ID)
    model = CLIPSegForImageSegmentation.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return processor, model, torch, device


def load_pretrained_sentinel2_model(weights_folder: str = "checkpoints/cloudsen12"):
    """Load the CloudSEN12+ U-Net trained on 13 Sentinel-2 L1C bands."""
    from cloudsen12_models import cloudsen12
    import torch

    return cloudsen12.load_model_by_name(
        name="UNetMobV2_V2",
        weights_folder=weights_folder,
        device=torch.device("cpu"),
    )


def predict_sentinel2_classes(values: np.ndarray, valid: np.ndarray, model) -> np.ndarray:
    """Run the 13-band CloudSEN12+ model on Sentinel-2 L1C reflectance."""
    image = np.asarray(values, dtype=np.float32)
    valid_pixels = np.asarray(valid, dtype=bool)
    if image.ndim != 3 or image.shape[0] != 13 or valid_pixels.shape != image.shape[1:]:
        raise ValueError("The CloudSEN12+ model requires 13 ordered Sentinel-2 bands.")
    if not np.any(valid_pixels):
        raise ValueError("The raster has no valid pixels to segment.")
    if float(np.nanpercentile(image[:, valid_pixels], 99)) > 2.0:
        image = image / 10_000.0
    prediction = np.asarray(model.predict(image), dtype=np.uint8)
    if prediction.shape != valid_pixels.shape:
        raise ValueError(f"Unexpected CloudSEN12+ output shape: {prediction.shape}")
    prediction[~valid_pixels] = 255
    return prediction


def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def predict_cloud_classes(
    values: np.ndarray,
    valid: np.ndarray,
    processor,
    model,
    torch,
    device,
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Predict clear/thick-cloud/thin-cloud/shadow classes on one band.

    The uploaded band is percentile-stretched to grayscale RGB because
    CLIPSeg expects three-channel images. This input adaptation is useful for
    experimentation, but the pretrained model was not validated on grayscale
    single-band inputs.
    """
    from PIL import Image

    image = np.asarray(values, dtype=np.float32)
    if image.ndim == 2:
        image = image[None, ...]
    if image.ndim != 3 or image.shape[0] not in (1, 3):
        raise ValueError("CLIPSeg requires one grayscale band or three RGB bands.")
    valid_pixels = np.asarray(valid, dtype=bool) & np.all(np.isfinite(image), axis=0)
    if valid_pixels.shape != image.shape[1:]:
        raise ValueError("The valid-pixel mask must match the input image dimensions.")
    if not np.any(valid_pixels):
        raise ValueError("The raster has no valid pixels to segment.")

    normalized = np.empty_like(image, dtype=np.float32)
    for channel in range(image.shape[0]):
        low, high = np.percentile(image[channel][valid_pixels], [2, 98])
        if high <= low:
            raise ValueError("The valid pixels have no brightness range for model input scaling.")
        normalized[channel] = np.clip((image[channel] - low) / (high - low), 0, 1)
        normalized[channel, ~valid_pixels] = 0.5
    if image.shape[0] == 1:
        normalized = np.repeat(normalized, 3, axis=0)
    rgb = np.round(normalized.transpose(1, 2, 0) * 255).astype(np.uint8)

    height, width = image.shape
    starts_y = _tile_starts(height, TILE_SIZE, TILE_SIZE - TILE_OVERLAP)
    starts_x = _tile_starts(width, TILE_SIZE, TILE_SIZE - TILE_OVERLAP)
    tile_count = len(starts_y) * len(starts_x)
    probability_sum = np.zeros((len(CLASS_NAMES), height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    window_1d = np.hanning(TILE_SIZE + 2)[1:-1].astype(np.float32)
    blend_window = np.maximum(np.outer(window_1d, window_1d), 0.02)

    tile_index = 0
    for top in starts_y:
        for left in starts_x:
            bottom = min(top + TILE_SIZE, height)
            right = min(left + TILE_SIZE, width)
            tile = rgb[top:bottom, left:right]
            pad_h, pad_w = TILE_SIZE - tile.shape[0], TILE_SIZE - tile.shape[1]
            if pad_h or pad_w:
                tile = np.pad(
                    tile,
                    ((0, pad_h), (0, pad_w), (0, 0)),
                    mode="edge",
                )
            pil_image = Image.fromarray(tile, mode="RGB")
            inputs = processor(
                text=list(CLASS_NAMES),
                images=[pil_image] * len(CLASS_NAMES),
                return_tensors="pt",
                padding=True,
            )
            inputs = {key: tensor.to(device) for key, tensor in inputs.items()}
            with torch.inference_mode():
                logits = model(**inputs).logits.float()
                if logits.ndim == 4 and logits.shape[1] == 1:
                    logits = logits[:, 0]
                if logits.ndim != 3 or logits.shape[0] != len(CLASS_NAMES):
                    raise ValueError(f"Unexpected model output shape: {tuple(logits.shape)}")
                if logits.shape[-2:] != (TILE_SIZE, TILE_SIZE):
                    logits = torch.nn.functional.interpolate(
                        logits[:, None], size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=False
                    )[:, 0]
                probabilities = torch.softmax(logits, dim=0).cpu().numpy()

            tile_h, tile_w = bottom - top, right - left
            weights = blend_window[:tile_h, :tile_w]
            probability_sum[:, top:bottom, left:right] += probabilities[:, :tile_h, :tile_w] * weights
            weight_sum[top:bottom, left:right] += weights
            tile_index += 1
            if progress is not None:
                progress(tile_index / tile_count)

    predicted = np.argmax(probability_sum / np.maximum(weight_sum, 1e-8), axis=0).astype(np.uint8)
    predicted[~valid_pixels] = 255
    return predicted


def otsu_threshold(values: np.ndarray, valid: np.ndarray | None = None, *, bins: int = 2048) -> float:
    """Return a histogram-based Otsu threshold for finite raster values."""
    image = np.asarray(values, dtype=np.float64)
    selected = np.isfinite(image)
    if valid is not None:
        selected &= np.asarray(valid, dtype=bool)
    samples = image[selected]
    if samples.size == 0:
        raise ValueError("The raster has no valid pixels to segment.")
    low = float(samples.min())
    high = float(samples.max())
    if low == high:
        raise ValueError("All valid pixels have the same value; automatic thresholding is not possible.")

    histogram, edges = np.histogram(samples, bins=bins, range=(low, high))
    counts = histogram.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2
    weight_low = np.cumsum(counts)
    weight_high = samples.size - weight_low
    sum_low = np.cumsum(counts * centers)
    total_sum = sum_low[-1]
    mean_low = np.divide(sum_low, weight_low, out=np.zeros_like(sum_low), where=weight_low > 0)
    mean_high = np.divide(
        total_sum - sum_low,
        weight_high,
        out=np.zeros_like(weight_high),
        where=weight_high > 0,
    )
    between_class_variance = weight_low * weight_high * (mean_low - mean_high) ** 2
    between_class_variance[(weight_low == 0) | (weight_high == 0)] = -1
    split = int(np.argmax(between_class_variance))
    return float(edges[split + 1])
