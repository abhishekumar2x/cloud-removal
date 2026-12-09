"""Streamlit app for cloud segmentation and satellite image removal."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve

import numpy as np
import rasterio
import streamlit as st
import torch
from rasterio.crs import CRS
from rasterio.io import MemoryFile

from src.segmentation import (
    CLASS_NAMES,
    MODEL_ID,
    SENTINEL2_MODEL_ID,
    load_pretrained_cloud_model,
    load_pretrained_sentinel2_model,
    otsu_threshold,
    predict_cloud_classes,
    predict_sentinel2_classes,
)


MAX_PIXELS = 4_000_000
DSEN2_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "model_noSARcarl.hdf5"
DSEN2_CHECKPOINT_URL = "https://drive.google.com/uc?export=download&id=1VHZa5-lX68mA2FbHeCiQsUq13oECw9DA"
DSEN2_SAR_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "model_SARcarl.hdf5"
DSEN2_SAR_CHECKPOINT_URL = "https://drive.google.com/uc?export=download&id=1L3YUVOnlg67H5VwlgYO9uC9iuNlq7VMg"
SENTINEL2_BAND_ORDER = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
BAND_NAME_ALIASES = {f"B{index}": f"B{index:02d}" for index in range(1, 13)}
BAND_NAME_ALIASES.update({"B08A": "B8A"})
CLASS_COLORS = ["#152c3b", "#f6c344", "#f0844a", "#9d7bf2"]

st.set_page_config(page_title="Satellite Cloud Removal", page_icon="🛰️", layout="wide")
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
      :root { --ink: #1b2a21; --muted: #657469; --line: #dce5de; --panel: #ffffff; --accent: #5c8137; }
      html, body, [class*="css"], [data-testid="stMarkdownContainer"], button, input, textarea, label {
        font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
      }
      .stApp { background: #f4f7f4; color: var(--ink); }
      [data-testid="stMainBlockContainer"] { max-width: 1480px; padding-top: 2rem; padding-bottom: 3.5rem; }
      [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
      [data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--muted); }
      [data-testid="stSidebar"] [data-testid="stFileUploader"] section { background: #f8faf8; border-color: #d6e0d8; }
      [data-testid="stFileUploader"] section { border-radius: 11px; }
      [data-testid="stSelectbox"] [data-baseweb="select"] > div,
      [data-testid="stTextInput"] input { background: #ffffff; border-color: #d2ddd5; border-radius: 9px; }
      [data-testid="stRadio"] label { color: #304238; }
      [data-testid="stMetric"] { background: #ffffff; border: 1px solid var(--line); border-radius: 12px; padding: 15px 16px; }
      [data-testid="stMetricLabel"] { color: var(--muted); }
      [data-testid="stMetricValue"] { color: var(--ink); font-weight: 600; letter-spacing: -.035em; }
      [data-testid="stImage"] { overflow: hidden; border-radius: 12px; }
      [data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--line); border-radius: 13px; background: #ffffff; }
      h1, h2, h3 { letter-spacing: -.04em; }
      h1 { font-size: clamp(2rem, 3vw, 2.8rem) !important; }
      h2, h3 { color: #22352a; }
      [data-testid="stSubheader"] { margin-top: 1.5rem; }
      .dashboard-brand { display:flex; align-items:center; gap:10px; padding:5px 2px 16px; color:#1b2a21; font-weight:600; font-size:17px; letter-spacing:-.04em; }
      .dashboard-brand-mark { display:grid; place-items:center; width:31px; height:31px; border:1px solid #a8c18f; border-radius:9px; color:#537b32; background:#f0f6e9; font-size:16px; }
      .dashboard-brand small { color:#718077; font-size:10px; font-weight:500; letter-spacing:.14em; text-transform:uppercase; margin-left:auto; }
      .dashboard-kicker { color:#5b7e3f; font-size:11px; font-weight:600; letter-spacing:.16em; text-transform:uppercase; margin-bottom:8px; }
      .dashboard-state { flex:none; display:flex; align-items:center; gap:8px; border:1px solid #d7e6c9; background:#f2f8ec; border-radius:999px; padding:8px 12px; color:#486a2e; font-size:11px; font-weight:600; letter-spacing:.08em; }
      .dashboard-state-wrap { display:flex; justify-content:flex-end; margin:0 0 13px; }
      .dashboard-state i { width:7px; height:7px; border-radius:50%; background:#6d9a45; }
      .empty-state { border:1px solid var(--line); border-radius:16px; background:#ffffff; padding:clamp(28px,5vw,56px); margin-top:12px; }
      .empty-state .empty-icon { display:grid; place-items:center; width:52px; height:52px; border-radius:14px; border:1px solid #d7e6c9; background:#f2f8ec; font-size:24px; margin-bottom:20px; }
      .empty-state h2 { margin:0; font-size:25px; letter-spacing:-.04em; }
      .empty-state p { max-width:610px; margin:10px 0 0; color:var(--muted); line-height:1.7; }
      .empty-steps { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-top:31px; }
      .empty-step { border-top:1px solid var(--line); padding-top:13px; color:var(--muted); font-size:12px; line-height:1.6; }
      .empty-step b { display:block; color:#293b30; font-size:13px; font-weight:600; margin-bottom:4px; }
      .section-label { margin:20px 0 10px; color:#577a3a; font-size:11px; font-weight:650; letter-spacing:.12em; text-transform:uppercase; }
      @media (max-width: 760px) { .empty-steps { grid-template-columns:1fr; } .dashboard-state-wrap { justify-content:flex-start; } }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_rgb_cloud_model():
    """Keep the pretrained RGB CLIPSeg model in memory across reruns."""
    return load_pretrained_cloud_model()


@st.cache_resource(show_spinner=False)
def cached_sentinel2_model():
    """Keep the pretrained 13-band CloudSEN12+ model in memory across reruns."""
    return load_pretrained_sentinel2_model()


@st.cache_resource(show_spinner=False)
def cached_dsen2_model(use_sar: bool = False):
    """Load the matching pretrained DSen2-CR checkpoint and architecture."""
    from src.models.dsen2_cr import DSen2CR, load_dsen2_cr_hdf5_weights

    checkpoint = DSEN2_SAR_CHECKPOINT if use_sar else DSEN2_CHECKPOINT
    checkpoint_url = DSEN2_SAR_CHECKPOINT_URL if use_sar else DSEN2_CHECKPOINT_URL
    if not checkpoint.is_file():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        try:
            urlretrieve(checkpoint_url, checkpoint)
            with checkpoint.open("rb") as checkpoint_file:
                if checkpoint_file.read(8) != b"\x89HDF\r\n\x1a\n":
                    raise ValueError("The downloaded file is not an HDF5 model checkpoint.")
        except Exception:
            checkpoint.unlink(missing_ok=True)
            raise
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = DSen2CR(use_sar=use_sar).to(device)
    load_dsen2_cr_hdf5_weights(model, checkpoint)
    model.eval()
    return model


def reconstruct_cloud_regions(
    image: np.ndarray,
    valid: np.ndarray,
    classes: np.ndarray,
    profile: dict,
    sar_values: np.ndarray | None = None,
):
    """Run pretrained DSen2-CR, using aligned VV/VH when supplied."""
    band_p99 = [float(np.percentile(image[band, valid], 99)) for band in range(image.shape[0])]
    reflectance_scale = 10_000.0 if float(np.median(band_p99)) <= 1.5 else 1.0
    if image.shape[0] != len(SENTINEL2_BAND_ORDER):
        raise ValueError("DSen2-CR reconstruction requires all 13 Sentinel-2 optical bands.")
    target_cloud = valid & (classes > 0)
    output = image.copy()
    if not np.any(target_cloud):
        return output, target_cloud, reflectance_scale

    normalized_input = image.astype(np.float32, copy=True)
    normalized_input[:, ~valid] = 0.0
    normalized_input *= reflectance_scale
    np.clip(normalized_input, 0.0, 10000.0, out=normalized_input)
    normalized_input /= 2000.0

    if sar_values is not None:
        sar_values = np.asarray(sar_values, dtype=np.float32)
        if sar_values.shape != (2, *valid.shape):
            raise ValueError("SAR guidance must contain aligned VV and VH bands matching the optical image.")
        if not np.all(np.isfinite(sar_values[:, valid])):
            raise ValueError("The aligned SAR image contains invalid values on valid optical pixels.")
        # Match the official model's SEN12MS-CR input ranges: S2 [0, 5], SAR [0, 2].
        vv = np.clip(sar_values[0], -25.0, 0.0)
        vh = np.clip(sar_values[1], -32.5, 0.0)
        normalized_sar = np.stack(((vv + 25.0) * (2.0 / 25.0), (vh + 32.5) * (2.0 / 32.5)))
        normalized_sar[:, ~valid] = 0.0
        normalized_input = np.concatenate((normalized_input, normalized_sar), axis=0)

    model = cached_dsen2_model(use_sar=sar_values is not None)
    device = next(model.parameters()).device
    height, width = normalized_input.shape[1:]
    patch_height = patch_width = 128
    # A 96px stride keeps a 32px blend on 128px tiles. The former 64px stride
    # ran four overlapping tiles over most pixels, dominating CPU inference.
    stride = 96
    padded_height = max(patch_height, height + ((patch_height - height) % stride))
    padded_width = max(patch_width, width + ((patch_width - width) % stride))
    axis_y = np.hanning(patch_height + 2)[1:-1].astype(np.float32)
    axis_x = np.hanning(patch_width + 2)[1:-1].astype(np.float32)
    window = np.maximum(np.outer(axis_y, axis_x), 0.05).astype(np.float32)
    totals = np.zeros((13, height, width), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    batch_size = 4
    was_training = model.training
    model.eval()

    def infer_batch(pending_patches: list[tuple[np.ndarray, tuple[int, int, int, int]]]) -> None:
        if not pending_patches:
            return
        batch = np.stack([patch for patch, _ in pending_patches])
        tensor = torch.from_numpy(np.ascontiguousarray(batch)).to(device)
        prediction = model(tensor)
        expected_shape = (len(pending_patches), 13, patch_height, patch_width)
        if tuple(prediction.shape) != expected_shape:
            raise ValueError(f"DSen2-CR returned unexpected shape {tuple(prediction.shape)}")
        if not torch.isfinite(prediction).all():
            raise ValueError("DSen2-CR returned non-finite values")
        patch_outputs = prediction.detach().cpu().numpy()
        for patch_output, (_, (row, column, valid_height, valid_width)) in zip(
            patch_outputs, pending_patches, strict=True
        ):
            local_weight = window[:valid_height, :valid_width]
            target = (slice(row, row + valid_height), slice(column, column + valid_width))
            totals[(slice(None), *target)] += patch_output[:, :valid_height, :valid_width] * local_weight
            weights[target] += local_weight

    try:
        with torch.inference_mode():
            pending_patches: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
            for row in range(0, padded_height - patch_height + 1, stride):
                valid_height = max(0, min(patch_height, height - row))
                if valid_height == 0:
                    continue
                for column in range(0, padded_width - patch_width + 1, stride):
                    valid_width = max(0, min(patch_width, width - column))
                    if valid_width == 0:
                        continue
                    if not np.any(target_cloud[row : row + valid_height, column : column + valid_width]):
                        continue
                    patch = normalized_input[
                        :, row : row + valid_height, column : column + valid_width
                    ]
                    padding = ((0, 0), (0, patch_height - valid_height), (0, patch_width - valid_width))
                    patch = np.pad(patch, padding, mode="edge")
                    pending_patches.append((patch, (row, column, valid_height, valid_width)))
                    if len(pending_patches) == batch_size:
                        infer_batch(pending_patches)
                        pending_patches.clear()
            infer_batch(pending_patches)
    finally:
        model.train(was_training)

    normalized_reconstruction = totals / weights[np.newaxis, ...]
    masked_predictions = normalized_reconstruction[:, target_cloud].reshape(13, 1, -1)
    restored_cloud = np.clip(
        masked_predictions.astype(np.float32, copy=False) * np.float32(2000.0),
        0.0,
        10000.0,
    )[:, 0, :] / reflectance_scale
    output[:, target_cloud] = restored_cloud
    return output, target_cloud, reflectance_scale


def read_uploaded_raster(uploaded) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """Read one, RGB, or canonical 13-band GeoTIFF and retain its grid."""
    with MemoryFile(uploaded.getvalue()) as memory_file:
        with memory_file.open() as dataset:
            if dataset.count not in (1, 3, 13):
                raise ValueError("Upload a one-band image, a three-band RGB image, or a 13-band Sentinel-2 L1C image.")
            if dataset.width * dataset.height > MAX_PIXELS:
                raise ValueError(f"This raster exceeds the {MAX_PIXELS:,}-pixel app limit.")
            values = dataset.read().astype(np.float32, copy=False)
            valid = np.all(dataset.read_masks() > 0, axis=0) & np.all(np.isfinite(values), axis=0)
            if not np.any(valid):
                raise ValueError("The raster contains no valid pixels.")
            profile = dataset.profile.copy()
            descriptions = tuple(dataset.descriptions)
            details = {
                "width": dataset.width,
                "height": dataset.height,
                "bands": dataset.count,
                "crs": dataset.crs.to_string() if dataset.crs else "Not set",
                "resolution": dataset.res,
                "transform": dataset.transform,
                "descriptions": descriptions,
                "band_order_verified": False,
            }

    if values.shape[0] == 13:
        normalized_names = tuple(
            BAND_NAME_ALIASES.get((name or "").strip().upper().replace(" ", ""), (name or "").strip().upper().replace(" ", ""))
            for name in details["descriptions"]
        )
        if set(normalized_names) == set(SENTINEL2_BAND_ORDER) and len(set(normalized_names)) == 13:
            reorder = [normalized_names.index(name) for name in SENTINEL2_BAND_ORDER]
            values = values[reorder]
            details["band_order_verified"] = True
        else:
            details["band_order_verified"] = False
        details["descriptions"] = SENTINEL2_BAND_ORDER
    return values, valid, profile, details


def matching_grids(first: dict, second: dict) -> bool:
    """Require exact alignment for temporal or reference-mask comparisons."""
    return all(first[key] == second[key] for key in ("width", "height", "crs", "transform"))


def read_manual_clear_mask(scene: dict, reference_details: dict) -> np.ndarray | None:
    """Read expert CloudSEN12 clear labels when they match the reference grid."""
    label_path = Path(str(scene.get("manual_mask_path", "")))
    if not label_path.is_file():
        return None
    with rasterio.open(label_path) as dataset:
        label_details = {
            "width": dataset.width,
            "height": dataset.height,
            "crs": dataset.crs.to_string() if dataset.crs else "Not set",
            "transform": dataset.transform,
        }
        if not matching_grids(reference_details, label_details):
            return None
        labels = dataset.read(1)
        label_valid = (dataset.read_masks(1) > 0) & np.isfinite(labels)
    return label_valid & (labels == 0)


def read_sar_raster(uploaded, target_details: dict) -> tuple[np.ndarray, np.ndarray]:
    """Read co-registered Sentinel-1 VV/VH dB channels in model order."""
    with MemoryFile(uploaded.getvalue()) as memory_file:
        with memory_file.open() as dataset:
            if dataset.count not in (2, 3):
                raise ValueError("The SAR GeoTIFF must contain VV and VH bands, with an optional angle band.")
            names = tuple((name or "").strip().upper() for name in dataset.descriptions)
            if "VV" not in names or "VH" not in names:
                raise ValueError("The SAR GeoTIFF must label its polarization bands as VV and VH.")
            vv_index = names.index("VV") + 1
            vh_index = names.index("VH") + 1
            values = dataset.read((vv_index, vh_index)).astype(np.float32, copy=False)
            valid = np.all(dataset.read_masks((vv_index, vh_index)) > 0, axis=0)
            valid &= np.all(np.isfinite(values), axis=0)
            details = {
                "width": dataset.width,
                "height": dataset.height,
                "crs": dataset.crs.to_string() if dataset.crs else "Not set",
                "transform": dataset.transform,
            }
    if not matching_grids(target_details, details):
        raise ValueError("The SAR image must have the same dimensions, CRS, and affine transform as the optical image.")
    return values, valid


def make_mask_geotiff(mask: np.ndarray, valid: np.ndarray, profile: dict, description: str) -> bytes:
    """Serialize a categorical mask to GeoTIFF on the source grid."""
    output = np.full(mask.shape, 255, dtype=np.uint8)
    output[valid] = mask[valid]
    output_profile = profile.copy()
    output_profile.update(driver="GTiff", count=1, dtype="uint8", nodata=255, compress="deflate", predictor=2)
    with MemoryFile() as memory_file:
        with memory_file.open(**output_profile) as dataset:
            dataset.write(output, 1)
            dataset.set_band_description(1, description)
        return memory_file.read()


def make_composite_geotiff(
    image: np.ndarray,
    profile: dict,
    descriptions: tuple[str, ...],
    processing: str,
) -> bytes:
    """Serialize a cloud-removed image with its source grid metadata."""
    output_profile = profile.copy()
    output_profile.update(driver="GTiff", count=image.shape[0], dtype="float32", compress="deflate", predictor=3)
    with MemoryFile() as memory_file:
        with memory_file.open(**output_profile) as dataset:
            dataset.write(image.astype(np.float32, copy=False))
            for index, description in enumerate(descriptions, start=1):
                dataset.set_band_description(index, description or f"Band {index}")
            dataset.update_tags(
                processing=processing,
            )
        return memory_file.read()


def downsample(array: np.ndarray, max_side: int = 1200) -> np.ndarray:
    """Downsample previews while preserving channel-first image arrays."""
    if array.ndim == 3 and array.shape[-1] in (3, 4):
        height, width = array.shape[:2]
        step = max(1, int(np.ceil(max(height, width) / max_side)))
        return array[::step, ::step, :]
    height, width = array.shape[-2:]
    step = max(1, int(np.ceil(max(height, width) / max_side)))
    return array[..., ::step, ::step]


def upscale_rgb_preview(array: np.ndarray, scale: int = 2) -> np.ndarray:
    """Enlarge an RGB preview with Lanczos interpolation for clearer inspection."""
    from PIL import Image

    pixels = np.asarray(array)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ValueError("The final preview must be an RGB or RGBA image.")
    pixels = pixels[:, :, :3]
    if pixels.dtype != np.uint8:
        peak = float(np.nanmax(pixels)) if pixels.size else 1.0
        if np.issubdtype(pixels.dtype, np.floating) and peak <= 1.0:
            pixels = pixels * 255.0
        pixels = np.clip(np.nan_to_num(pixels, nan=0.0), 0, 255).astype(np.uint8)
    height, width = pixels.shape[:2]
    enlarged = Image.fromarray(pixels, mode="RGB").resize(
        (width * scale, height * scale), Image.Resampling.LANCZOS
    )
    return np.asarray(enlarged)


def brighten_rgb_preview(array: np.ndarray, gamma: float = 0.42, gain: float = 1.08) -> np.ndarray:
    """Brighten a display-only RGB preview without changing raster values or metrics."""
    pixels = np.asarray(array, dtype=np.float32)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ValueError("The preview must be an RGB or RGBA image.")
    pixels = np.nan_to_num(pixels[:, :, :3], nan=0.0, posinf=255.0, neginf=0.0)
    if float(np.max(pixels, initial=0)) > 1.0:
        pixels /= 255.0
    return np.clip(np.power(np.clip(pixels, 0, 1), gamma) * gain * 255.0, 0, 255).astype(np.uint8)


def save_four_panel_comparison(
    panels: list[tuple[str, np.ndarray | None]],
    destination: Path,
    panel_size: int = 640,
) -> None:
    """Save a labeled 2×2 cloudy/mask/reconstruction/reference PNG."""
    from PIL import Image, ImageDraw, ImageFont

    gutter, header = 24, 84
    canvas_width = panel_size * 2 + gutter * 3
    canvas_height = (panel_size + header) * 2 + gutter * 3
    canvas = Image.new("RGB", (canvas_width, canvas_height), (244, 247, 245))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 56)
        note_font = ImageFont.truetype("DejaVuSans.ttf", 32)
    except OSError:
        font = ImageFont.load_default()
        note_font = font
    for index, (title, pixels) in enumerate(panels):
        row, column = divmod(index, 2)
        x = gutter + column * (panel_size + gutter)
        y = gutter + row * (panel_size + header + gutter)
        draw.text((x, y + 12), title, fill=(20, 31, 27), font=font)
        if pixels is None:
            draw.rectangle((x, y + header, x + panel_size, y + header + panel_size), fill=(222, 229, 225))
            draw.text((x + 20, y + header + 20), "No aligned clear reference", fill=(57, 69, 63), font=note_font)
            continue
        image = np.asarray(pixels)
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError("Comparison panels must be RGB or RGBA images.")
        if image.shape[2] == 4:
            image = image[:, :, :3]
        if np.issubdtype(image.dtype, np.floating):
            finite_max = float(np.nanmax(image)) if image.size else 1.0
            scale = 255.0 if finite_max <= 1.0 else 1.0
            image = np.clip(np.nan_to_num(image, nan=0.0) * scale, 0, 255).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8, copy=False)
        panel_image = Image.fromarray(image, mode="RGB").resize(
            (panel_size, panel_size), Image.Resampling.LANCZOS
        )
        canvas.paste(panel_image, (x, y + header))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, format="PNG", optimize=True)


def display_class_colors(classes: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Convert class indices into an RGB preview with invalid pixels darkened."""
    palette = np.array(
        [[int(color[index : index + 2], 16) for index in (1, 3, 5)] for color in CLASS_COLORS],
        dtype=np.uint8,
    )
    rgb = palette[np.clip(classes, 0, len(palette) - 1)]
    rgb[~valid] = (20, 24, 30)
    return rgb


def display_rgb(values: np.ndarray, limits: tuple[tuple[float, float], ...] | None = None):
    """Build a contrast-stretched RGB preview from one, three, or 13 bands."""
    if values.shape[0] == 1:
        channels = np.repeat(values, 3, axis=0)
    elif values.shape[0] == 3:
        channels = values
    else:
        # Canonical band order: B04 red, B03 green, B02 blue.
        channels = values[[3, 2, 1]]
    output = np.zeros_like(channels, dtype=np.float32)
    calculated_limits = []
    for index, channel in enumerate(channels):
        if limits is None:
            low, high = np.percentile(channel[np.isfinite(channel)], [2, 98])
            calculated_limits.append((float(low), float(high)))
        else:
            low, high = limits[index]
        output[index] = np.clip((channel - low) / max(float(high - low), 1e-6), 0, 1)
    return output.transpose(1, 2, 0), tuple(calculated_limits) if limits is None else limits


def segment_scene(image: np.ndarray, valid: np.ndarray, band_count: int):
    """Select the pretrained cloud model matching the uploaded band layout."""
    if band_count == 13:
        return predict_sentinel2_classes(image, valid, cached_sentinel2_model()), SENTINEL2_MODEL_ID
    processor, model, torch, device = cached_rgb_cloud_model()
    rgb_input = image[0] if band_count == 1 else image
    classes = predict_cloud_classes(rgb_input, valid, processor, model, torch, device)
    return classes, MODEL_ID


def confusion_metrics(predicted: np.ndarray, reference: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Calculate multiclass and binary cloud-mask scores against labels."""
    evaluated = valid & np.isin(reference, (0, 1, 2, 3)) & np.isin(predicted, (0, 1, 2, 3))
    if not np.any(evaluated):
        raise ValueError("The reference mask has no valid labels overlapping the prediction.")
    y_true = reference[evaluated].astype(np.uint8)
    y_pred = predicted[evaluated].astype(np.uint8)
    matrix = np.bincount(y_true * 4 + y_pred, minlength=16).reshape(4, 4)
    diagonal = np.diag(matrix).astype(np.float64)
    unions = matrix.sum(axis=0) + matrix.sum(axis=1) - diagonal
    present = unions > 0
    multiclass_iou = float(np.mean(diagonal[present] / unions[present]))
    multiclass_accuracy = float(diagonal.sum() / matrix.sum())
    truth_cloud = y_true > 0
    pred_cloud = y_pred > 0
    true_positive = int(np.sum(truth_cloud & pred_cloud))
    false_positive = int(np.sum(~truth_cloud & pred_cloud))
    false_negative = int(np.sum(truth_cloud & ~pred_cloud))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "accuracy": multiclass_accuracy,
        "mean_iou": multiclass_iou,
        "cloud_precision": precision,
        "cloud_recall": recall,
        "cloud_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "cloud_iou": true_positive / max(true_positive + false_positive + false_negative, 1),
    }


def image_quality_metrics(
    predicted: np.ndarray, reference: np.ndarray, valid: np.ndarray
) -> dict[str, float]:
    """Compare reconstructed multispectral values with a co-registered clear image."""
    from skimage.metrics import structural_similarity

    if predicted.shape != reference.shape or predicted.ndim != 3:
        raise ValueError("The clear reference must have the same band count and dimensions as the output.")
    evaluated = np.asarray(valid, dtype=bool) & np.all(np.isfinite(predicted), axis=0)
    evaluated &= np.all(np.isfinite(reference), axis=0)
    if not np.any(evaluated):
        raise ValueError("The clear reference has no valid pixels overlapping the output.")

    prediction = predicted.astype(np.float32, copy=False)
    target = reference.astype(np.float32, copy=False)
    band_p99 = [float(np.nanpercentile(target[band, evaluated], 99)) for band in range(target.shape[0])]
    data_range = 1.0 if float(np.median(band_p99)) <= 2.0 else 10_000.0
    difference = prediction[:, evaluated] - target[:, evaluated]
    mae = float(np.mean(np.abs(difference)))
    mse = float(np.mean(np.square(difference)))
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10((data_range**2) / mse))

    # Invalid pixels are made identical in both arrays, so they do not create
    # artificial error in SSIM windows around nodata regions.
    ssim_prediction = prediction.copy()
    ssim_target = target.copy()
    ssim_prediction[:, ~evaluated] = 0
    ssim_target[:, ~evaluated] = 0
    if min(prediction.shape[1:]) < 7:
        raise ValueError("SSIM requires image dimensions of at least 7 × 7 pixels.")
    ssim = float(
        structural_similarity(
            ssim_target,
            ssim_prediction,
            data_range=data_range,
            channel_axis=0,
        )
    )

    predicted_spectra = prediction[:, evaluated]
    reference_spectra = target[:, evaluated]
    dot = np.sum(predicted_spectra * reference_spectra, axis=0)
    magnitudes = np.linalg.norm(predicted_spectra, axis=0) * np.linalg.norm(reference_spectra, axis=0)
    nonzero = magnitudes > 1e-12
    angles = np.arccos(np.clip(dot[nonzero] / magnitudes[nonzero], -1.0, 1.0))
    sam = float(np.degrees(np.mean(angles))) if angles.size else 0.0
    return {
        "PSNR (dB)": float(np.clip(psnr, 0.0, 100.0)),
        "SSIM": float(np.clip(ssim, 0.0, 1.0)),
        "MAE (% full scale)": float(np.clip(mae / data_range * 100.0, 0.0, 100.0)),
        "SAM (°)": float(np.clip(sam, 0.0, 180.0)),
    }


def cloud_area_km2(mask: np.ndarray, valid: np.ndarray, profile: dict) -> float | None:
    """Return projected cloud area in km² when the CRS units are metric."""
    crs_value = profile.get("crs")
    if not crs_value:
        return None
    crs = CRS.from_user_input(crs_value)
    if crs.is_geographic:
        return None
    try:
        _, meters_per_unit = crs.linear_units_factor
    except (AttributeError, TypeError, ValueError):
        return None
    if not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
        return None
    transform = profile["transform"]
    pixel_area_m2 = abs(transform.a * transform.e - transform.b * transform.d) * meters_per_unit**2
    return float(np.count_nonzero((mask > 0) & valid) * pixel_area_m2 / 1_000_000)


CLOUDSEN12_DATA_DIR = Path(__file__).resolve().parent / "data"


def cloud_coverage_from_labels(scene_dir: Path) -> tuple[float, str]:
    """Return observed cloud-and-shadow fraction from CloudSEN12 labels."""
    for label_name, cloud_classes, valid_classes in (
        ("manual_hq", (1, 2, 3), (0, 1, 2, 3)),
        ("fmask", (2, 4), (0, 1, 2, 3, 4)),
    ):
        label_path = scene_dir / "labels" / f"{label_name}.tif"
        if not label_path.is_file():
            continue
        try:
            with rasterio.open(label_path) as dataset:
                labels = dataset.read(1)
                valid = (dataset.read_masks(1) > 0) & np.isfinite(labels)
            valid &= np.isin(labels, valid_classes)
            if np.any(valid):
                cloudy = np.isin(labels, cloud_classes) & valid
                return float(np.count_nonzero(cloudy) / np.count_nonzero(valid) * 100), label_name
        except (OSError, rasterio.errors.RasterioError):
            continue
    return float("nan"), "unavailable"


@st.cache_data(show_spinner=False)
def discover_cloudsen12_scenes() -> list[dict[str, str | float]]:
    """Find CloudSEN12 L1C scenes and their labeled cloud coverage."""
    scenes: list[dict[str, str | float]] = []
    for location_dir in sorted(path for path in CLOUDSEN12_DATA_DIR.iterdir() if path.is_dir() and path.name != "samples"):
        for image_path in sorted(location_dir.glob("*/S2L1C.tif")):
            coverage, coverage_source = cloud_coverage_from_labels(image_path.parent)
            date_text = image_path.parent.name[:8]
            formatted_date = f"{date_text[:4]}-{date_text[4:6]}-{date_text[6:8]}"
            location = location_dir.name.replace("_", " ")
            scenes.append({
                "location": location_dir.name,
                "location_label": location,
                "scene_id": image_path.parent.name,
                "date": formatted_date,
                "image_path": str(image_path),
                "sar_path": str(image_path.parent / "S1.tif"),
                "manual_mask_path": str(image_path.parent / "labels" / "manual_hq.tif"),
                "cloud_percent": coverage,
                "coverage_source": coverage_source,
            })
    return scenes


SCENE_SAMPLES = discover_cloudsen12_scenes()
SCENES_BY_LOCATION: dict[str, list[dict[str, str | float]]] = {}
for scene in SCENE_SAMPLES:
    SCENES_BY_LOCATION.setdefault(str(scene["location"]), []).append(scene)
for location_scenes in SCENES_BY_LOCATION.values():
    location_scenes.sort(
        key=lambda scene: (
            -float(scene["cloud_percent"]) if np.isfinite(float(scene["cloud_percent"])) else 1,
            str(scene["date"]),
        )
    )

with st.sidebar:
    st.markdown(
        '<div class="dashboard-brand"><span class="dashboard-brand-mark">✳</span>'
        'sentinel <small>cloud lab</small></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-label">Inputs</div>', unsafe_allow_html=True)
    st.caption(f"{len(SCENE_SAMPLES)} scenes · {len(SCENES_BY_LOCATION)} location folders")
    location_labels = {
        location: scenes[0]["location_label"]
        for location, scenes in SCENES_BY_LOCATION.items()
    }
    with st.container(border=True):
        st.markdown("**CloudSEN12 scene**")
        location_choice = st.selectbox(
            "Location folder",
            ["Select a location folder…", *SCENES_BY_LOCATION],
            format_func=lambda value: location_labels.get(value, value),
        )
        selected_scene = None
        if location_choice != "Select a location folder…":
            location_scenes = SCENES_BY_LOCATION[location_choice]
            scene_options = {}
            for scene in location_scenes:
                coverage = float(scene["cloud_percent"])
                coverage_label = f"{coverage:.1f}% cloud" if np.isfinite(coverage) else "coverage unavailable"
                scene_options[f"{scene['date']} · {coverage_label}"] = scene
            scene_choice = st.selectbox(
                "Sample date",
                ["Select a scene…", *scene_options],
                key="cloudsen12_scene",
            )
            selected_scene = scene_options.get(scene_choice)
    with st.container(border=True):
        st.markdown("**Optical + SAR**")
        uploaded_source = st.file_uploader("Sentinel-2 optical GeoTIFF · 13 bands", type=["tif", "tiff"], key="source")
        uploaded_sar = st.file_uploader("Custom Sentinel-1 VV/VH · optional", type=["tif", "tiff"], key="sar_source")
        st.caption("CloudSEN12 scenes pair S2L1C with S1 automatically. Custom SAR must be co-registered and label VV/VH.")
        use_sar_guidance = st.checkbox("Use SAR-guided DSen2-CR", value=True)
        st.caption("13 bands are required for DSen2-CR. 1/3-band uploads use experimental segmentation.")
    source_file = uploaded_source
    sar_file = uploaded_sar
    automatic_reference_path = None
    automatic_reference_scene = None
    if uploaded_source is None and selected_scene is not None:
        sample_path = Path(str(selected_scene["image_path"]))
        if sample_path.is_file():
            source_file = BytesIO(sample_path.read_bytes())
            st.caption(f"Selected CloudSEN12 scene: {selected_scene['scene_id']}")
            sample_sar_path = Path(str(selected_scene["sar_path"]))
            if sar_file is None and sample_sar_path.is_file():
                sar_file = BytesIO(sample_sar_path.read_bytes())
            same_location = SCENES_BY_LOCATION[str(selected_scene["location"])]
            clear_scene = min(
                same_location,
                key=lambda scene: float(scene["cloud_percent"]) if np.isfinite(float(scene["cloud_percent"])) else float("inf"),
            )
            if clear_scene is not selected_scene and np.isfinite(float(clear_scene["cloud_percent"])):
                automatic_reference_path = Path(str(clear_scene["image_path"]))
                automatic_reference_scene = clear_scene
                st.caption(
                    f"Automatic least-cloud reference: {clear_scene['date']} · "
                    f"{float(clear_scene['cloud_percent']):.1f}% cloud ({clear_scene['coverage_source']})."
                )
            elif clear_scene is selected_scene:
                st.caption("This is the least-cloudy scene for this location; choose another date to score a cloudy input against it.")
        else:
            st.error(f"The selected sample is missing: {sample_path.name}")

    with st.expander("Processing and references", expanded=False):
        method = st.radio(
            "Processing method",
            ["Pretrained segmentation", "Temporal bright-change · one band and two dates"],
        )
        reference_file = None
        reference_scene_file = None
        if method.startswith("Temporal"):
            reference_file = st.file_uploader(
                "Earlier / baseline · single-band GeoTIFF", type=["tif", "tiff"], key="reference"
            )
        else:
            reference_scene_file = st.file_uploader(
                "Aligned clear-date image · optional", type=["tif", "tiff"], key="clear_reference"
            )
        quality_reference_upload = st.file_uploader(
            "Clear-reference override · optional", type=["tif", "tiff"], key="quality_reference"
        )
        reference_mask_file = st.file_uploader(
            "Expert cloud mask · optional", type=["tif", "tiff"], key="reference_mask"
        )
        st.caption("Same-grid references are checked against the target. Mask codes: 0 clear · 1 thick · 2 thin · 3 shadow · 255 nodata.")

st.markdown(
    f'<div class="dashboard-state-wrap"><div class="dashboard-state"><i></i>'
    f'{"SCENE READY" if source_file is not None else "AWAITING SCENE"}</div></div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="dashboard-kicker">SENTINEL-2 · CLOUD RECONSTRUCTION</div>', unsafe_allow_html=True)
st.title("Satellite cloud removal")
st.caption("Segment clouds. Inspect the mask. Preview the reconstruction.")
if source_file is None:
    st.markdown(
        '<div class="empty-state"><div class="empty-icon">🛰️</div><h2>Your workspace is ready</h2>'
        '<p>Choose a sample or upload an optical GeoTIFF. After processing, compare the cloudy input, '
        'predicted mask, generated reconstruction, and clearest aligned reference in one view.</p>'
        '<div class="empty-steps"><div class="empty-step"><b>01 · Choose imagery</b>Use a bundled sample or your own raster.</div>'
        '<div class="empty-step"><b>02 · Segment clouds</b>Review clear, thick cloud, thin cloud, and shadow classes.</div>'
        '<div class="empty-step"><b>03 · Inspect results</b>Compare previews, metrics, and export GeoTIFFs.</div></div></div>',
        unsafe_allow_html=True,
    )
    st.stop()

if source_file is not None:
    try:
        image, valid, profile, details = read_uploaded_raster(source_file)
        st.caption(
            f"{details['width']:,} × {details['height']:,} pixels · {details['bands']} band(s) · "
            f"{details['crs']} · {details['resolution'][0]:g} × {details['resolution'][1]:g} CRS units per pixel"
        )
        if details["bands"] != 13:
            st.warning("This image uses the RGB CLIPSeg model. A single band is stretched to grayscale and repeated across RGB; that adaptation is experimental. Use 13-band Sentinel-2 L1C for the multispectral model.")
        if details["bands"] == 13 and not details["band_order_verified"]:
            st.warning("No recognizable band labels were found. This model assumes the uploaded bands follow canonical Sentinel-2 order.")

        classes = None
        threshold_label = None
        reference = None
        stage_timings = {}
        if method.startswith("Pretrained") and details["bands"] == 13:
            stage_started = perf_counter()
            with st.spinner("Loading CloudSEN12+ 13-band model. The first run downloads its weights."):
                model = cached_sentinel2_model()
            stage_timings["CloudSEN12+ model load"] = perf_counter() - stage_started
            stage_started = perf_counter()
            with st.spinner("Segmenting the 13-band Sentinel-2 image…"):
                classes = predict_sentinel2_classes(image, valid, model)
            stage_timings["Segmentation"] = perf_counter() - stage_started
            model_name = SENTINEL2_MODEL_ID
        elif method.startswith("Pretrained"):
            stage_started = perf_counter()
            with st.spinner("Loading the CloudSEN12+ RGB model and segmenting the target…"):
                classes, model_name = segment_scene(image, valid, details["bands"])
            stage_timings["Segmentation and model load"] = perf_counter() - stage_started
        elif details["bands"] == 1 and reference_file is not None:
            reference, reference_valid, _, reference_details = read_uploaded_raster(reference_file)
            if reference_details["bands"] != 1 or not matching_grids(details, reference_details):
                st.error("Temporal comparison needs two single-band rasters with identical dimensions, CRS, and affine transform.")
                st.stop()
            valid &= reference_valid
            change = image[0].astype(np.float64) - reference[0].astype(np.float64)
            threshold = otsu_threshold(change, valid)
            classes = np.zeros(image.shape[1:], dtype=np.uint8)
            classes[valid & (change > max(0.0, threshold))] = 1
            threshold_label = "Positive change threshold"
            model_name = "Temporal Otsu baseline"
        else:
            st.caption("Temporal mode needs a single-band target and baseline. Pretrained segmentation supports 1, 3, or 13 bands.")
            st.stop()

        valid &= classes != 255
        binary_mask = ((classes > 0) & valid).astype(np.uint8)
        cloud_removed = None
        reconstructed_pixels = 0
        reference_filled_pixels = 0
        remaining_cloud_pixels = 0
        removal_method = None
        reference_image = None
        reference_valid = None
        reference_clear = None

        quality_reference = quality_reference_upload or reference_scene_file
        if quality_reference is None and automatic_reference_path is not None:
            quality_reference = BytesIO(automatic_reference_path.read_bytes())
        quality_image = None
        quality_valid = None
        quality_details = None
        if quality_reference is not None:
            quality_image, quality_valid, _, quality_details = read_uploaded_raster(quality_reference)
            if quality_details["bands"] != details["bands"] or not matching_grids(details, quality_details):
                st.error("The clear reference must have the same band count, dimensions, CRS, and affine transform as the input.")
                quality_image = None
                quality_valid = None
                quality_details = None

        if method.startswith("Pretrained") and details["bands"] == 13:
            reference_started = perf_counter()
            reconstruction_reference = reference_scene_file or quality_reference_upload
            reconstruction_reference_scene = None
            if reconstruction_reference is None and automatic_reference_path is not None:
                reconstruction_reference = BytesIO(automatic_reference_path.read_bytes())
                reconstruction_reference_scene = automatic_reference_scene
            if reconstruction_reference is not None:
                reference_image, reference_valid, _, reference_details = read_uploaded_raster(reconstruction_reference)
                if reference_details["bands"] != 13 or not matching_grids(details, reference_details):
                    raise ValueError("The clear-date image must have 13 bands and match the target dimensions, CRS, and affine transform.")
                if reconstruction_reference_scene is not None:
                    reference_clear = read_manual_clear_mask(reconstruction_reference_scene, reference_details)
                if reference_clear is None:
                    with st.spinner("Finding clear pixels in the aligned reference image…"):
                        reference_classes, _ = segment_scene(reference_image, reference_valid, 13)
                    reference_clear = reference_valid & (reference_classes == 0)
                else:
                    reference_clear &= reference_valid
                stage_timings["Clear-reference preparation"] = perf_counter() - reference_started

            target_cloud = valid & (classes > 0)
            replaceable = target_cloud & reference_clear if reference_clear is not None else np.zeros_like(valid)
            remaining_mask = target_cloud & ~replaceable
            remaining_classes = classes.copy()
            remaining_classes[replaceable] = 0
            cloud_removed = image.copy()

            stage_started = perf_counter()
            sar_values = None
            if sar_file is not None and use_sar_guidance:
                with st.spinner("Reading co-registered VV/VH SAR guidance…"):
                    sar_values, sar_valid = read_sar_raster(sar_file, details)
                if np.any(valid & ~sar_valid):
                    raise ValueError("SAR guidance has invalid pixels that overlap valid Sentinel-2 pixels.")
            reconstruction_label = "DSen2-CR SAR-guided reconstruction" if sar_values is not None else "DSen2-CR reconstruction"
            if np.any(remaining_mask):
                with st.spinner(f"Running {reconstruction_label} on the remaining masked regions…"):
                    learned_image, reconstructed_mask, reflectance_scale = reconstruct_cloud_regions(
                        image, valid, remaining_classes, profile, sar_values=sar_values
                    )
                cloud_removed[:, reconstructed_mask] = learned_image[:, reconstructed_mask]
                reconstructed_pixels = int(reconstructed_mask.sum())
                stage_timings[reconstruction_label] = perf_counter() - stage_started
                if reflectance_scale != 1:
                    st.caption("Input reflectance was scaled from 0–1 to 0–10,000 for DSen2-CR; output is returned to the input scale.")
            elif not np.any(replaceable):
                # A scene with no predicted clouds needs no learned reconstruction.
                stage_timings[reconstruction_label] = 0.0
            if np.any(replaceable):
                cloud_removed[:, replaceable] = reference_image[:, replaceable]
                reference_filled_pixels = int(replaceable.sum())
                remaining_cloud_pixels = int(remaining_mask.sum())
            if reference_filled_pixels and reconstructed_pixels:
                removal_method = f"Hybrid clear-date + {reconstruction_label}"
            elif reference_filled_pixels:
                removal_method = "Clear-date pixel fill"
            else:
                removal_method = reconstruction_label

        if method.startswith("Temporal"):
            cloud_removed = image.copy()
            changed_pixels = valid & (classes > 0)
            cloud_removed[:, changed_pixels] = reference[:, changed_pixels]
            reconstructed_pixels = int(changed_pixels.sum())
            removal_method = "Temporal positive-change fill from baseline"

        if method.startswith("Pretrained") and details["bands"] != 13 and reference_scene_file is not None:
            reference_image, reference_valid, _, reference_details = read_uploaded_raster(reference_scene_file)
            if reference_details["bands"] != details["bands"] or not matching_grids(details, reference_details):
                raise ValueError("The clear-date reference must match the target band count, dimensions, CRS, and affine transform.")
            with st.spinner("Finding clear pixels in the aligned reference image…"):
                reference_classes, _ = segment_scene(reference_image, reference_valid, reference_details["bands"])
            reference_clear = reference_valid & (reference_classes == 0)
            target_cloud = valid & (classes > 0)
            replaceable = target_cloud & reference_clear
            if cloud_removed is None:
                cloud_removed = image.copy()
            cloud_removed[:, replaceable] = reference_image[:, replaceable]
            reference_filled_pixels = int(replaceable.sum())
            remaining_cloud_pixels = int(np.sum(target_cloud & ~replaceable))
            removal_method = "Clear-date pixel fill"

        original_rgb, rgb_limits = display_rgb(image)
        st.markdown('<div class="section-label">Final output</div>', unsafe_allow_html=True)
        st.caption("Generated reconstruction · 2× Lanczos preview enlargement for easier inspection.")
        mask_rgb = display_class_colors(classes, valid)
        removed_rgb = None
        clear_rgb = None
        if cloud_removed is not None:
            removed_rgb, _ = display_rgb(cloud_removed, rgb_limits)
            removed_rgb = brighten_rgb_preview(removed_rgb)
            final_output_rgb = upscale_rgb_preview(removed_rgb, 2)
            st.image(final_output_rgb, caption="Cloud-removed reconstruction · 2× upscaled preview", width="stretch")
        else:
            st.info("A 13-band optical image is needed to generate the reconstruction.")

        if quality_image is not None:
            clear_rgb, _ = display_rgb(quality_image, rgb_limits)
            clear_rgb = brighten_rgb_preview(clear_rgb)
            reference_caption = "Clear reference · same color stretch"
            if reference_scene_file is not None and quality_reference_upload is None:
                reference_caption = "Uploaded clear reference · same color stretch"
            elif automatic_reference_scene is not None and quality_reference_upload is None:
                reference_caption = (
                    f"Clearest reference · {float(automatic_reference_scene['cloud_percent']):.1f}% cloud"
                )
        else:
            reference_caption = None

        st.markdown('<div class="section-label">Input and reference comparison</div>', unsafe_allow_html=True)
        st.caption("The reconstruction and clear reference use a brighter preview stretch; source raster values and scores are unchanged.")
        preview_columns = st.columns(4, gap="small")
        with preview_columns[0]:
            st.image(downsample(original_rgb), caption="Cloudy input", width="stretch")
        with preview_columns[1]:
            st.image(downsample(mask_rgb), caption="Cloud and shadow mask", width="stretch")
        with preview_columns[2]:
            if removed_rgb is not None:
                st.image(downsample(removed_rgb), caption="Generated reconstruction", width="stretch")
            else:
                st.caption("No reconstruction available")
        with preview_columns[3]:
            if clear_rgb is not None:
                st.image(downsample(clear_rgb), caption=reference_caption, width="stretch")
            elif selected_scene is not None and automatic_reference_scene is None and quality_reference_upload is None:
                st.caption("Least-cloudy scene selected. Choose a cloudier date to show this as reference.")
            else:
                st.caption("Choose a same-location scene with a clearer date, or upload a clear reference.")

        if cloud_removed is not None:
            if removed_rgb is None:
                removed_rgb, _ = display_rgb(cloud_removed, rgb_limits)
            if selected_scene is not None and uploaded_source is None:
                output_name = f"{selected_scene['location']}_{selected_scene['scene_id']}_comparison.png"
            else:
                source_name = Path(getattr(source_file, "name", "uploaded_scene.tif")).stem
                output_name = f"{source_name}_comparison.png"
            comparison_output = Path(__file__).resolve().parent / "outputs" / output_name
            final_output_path = comparison_output.with_name(
                comparison_output.name.removesuffix("_comparison.png") + "_final_output_2x.png"
            )
            from PIL import Image

            comparison_output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(final_output_rgb, mode="RGB").save(final_output_path, format="PNG", optimize=True)
            save_four_panel_comparison(
                [
                    ("Cloudy input", downsample(original_rgb)),
                    ("Cloud mask", downsample(mask_rgb)),
                    ("Reconstructed output", downsample(removed_rgb)),
                    (
                        "Expected clear image" if clear_rgb is not None else "Clear reference",
                        downsample(clear_rgb) if clear_rgb is not None else None,
                    ),
                ],
                comparison_output,
                panel_size=1024,
            )
            st.markdown('<div class="section-label">Labeled four-panel comparison</div>', unsafe_allow_html=True)
            st.image(
                comparison_output.read_bytes(),
                caption="Cloudy input · cloud mask · reconstructed output · clear expected image",
                width="stretch",
            )
            st.caption(
                f"PNG files saved under `outputs/`: `{final_output_path.name}` and `{comparison_output.name}`."
            )

        valid_count = int(valid.sum())
        class_counts = {name: int(np.sum((classes == index) & valid)) for index, name in enumerate(CLASS_NAMES)}
        cloud_percent = 100 * (class_counts["thick cloud"] + class_counts["thin cloud"] + class_counts["cloud shadow"]) / max(valid_count, 1)
        area = cloud_area_km2(binary_mask, valid, profile)
        st.markdown('<div class="section-label">Cloud summary</div>', unsafe_allow_html=True)
        metric_cols = st.columns(2)
        metric_cols[0].metric("Valid pixels", f"{valid_count:,}")
        metric_cols[1].metric("Cloud + shadow", f"{cloud_percent:.2f}%")
        if selected_scene is not None and uploaded_source is None:
            sample_coverage = float(selected_scene["cloud_percent"])
            coverage_text = f"{sample_coverage:.2f}%" if np.isfinite(sample_coverage) else "Unavailable"
            st.caption(
                f"CloudSEN12 reference-label coverage: {coverage_text} "
                f"({selected_scene['coverage_source']}). The cloud summary above is the model prediction."
            )
        detail_cols = st.columns(2)
        detail_cols[0].metric("Cloud pixels", f"{class_counts['thick cloud'] + class_counts['thin cloud']:,}")
        detail_cols[1].metric("Cloud area", f"{area:.3f} km²" if area is not None else "CRS needed")
        if cloud_removed is not None:
            removal_cols = st.columns(2)
            removal_cols[0].metric("Masked pixels reconstructed", f"{reconstructed_pixels:,}")
            removal_cols[1].metric("Pixels sourced from clear date", f"{reference_filled_pixels:,}")
            if removal_method and removal_method.startswith("Hybrid"):
                st.caption("The output copies pixels labeled clear in the aligned date, then uses DSen2-CR for cloudy pixels without clear-date coverage.")
            elif removal_method and removal_method.startswith("DSen2-CR"):
                st.caption("Clear pixels are kept from the input. DSen2-CR estimates the masked spectra; predictions under thick cloud are reconstructed estimates, not observed ground truth.")
            elif removal_method == "Temporal positive-change fill from baseline":
                st.caption("This experimental single-band temporal result copies changed pixels from the earlier date. Positive changes can also come from land, vegetation, or illumination differences.")
            elif reference_filled_pixels == 0 and removal_method == "Clear-date pixel replacement":
                st.warning("No masked target pixels had clear counterparts in the reference, so the output is unchanged. Choose a clearer aligned date.")
            if remaining_cloud_pixels:
                st.metric("Masked pixels without clear-date coverage", f"{remaining_cloud_pixels:,}")
        st.markdown('<div class="section-label">Predicted class breakdown</div>', unsafe_allow_html=True)
        for index, name in enumerate(CLASS_NAMES):
            percent = class_counts[name] / max(valid_count, 1) * 100
            if index % 2 == 0:
                class_cols = st.columns(2)
            class_cols[index % 2].metric(
                f"{name.title()} · {percent:.2f}%",
                f"{class_counts[name]:,}",
            )
        st.caption(f"Segmentation model: {model_name}. Coverage and class balance describe predictions; they are not accuracy scores.")
        if threshold_label:
            st.metric(threshold_label, f"{threshold:.6g}")

        if stage_timings:
            st.markdown('<div class="section-label">Processing time</div>', unsafe_allow_html=True)
            timing_columns = st.columns(len(stage_timings))
            for column, (stage, elapsed) in zip(timing_columns, stage_timings.items()):
                column.metric(stage, f"{elapsed:.1f} s")

        if reference_mask_file is not None:
            reference_mask, reference_valid, _, reference_details = read_uploaded_raster(reference_mask_file)
            if reference_details["bands"] != 1 or not matching_grids(details, reference_details):
                st.error("The reference mask must be a single band on the exact same dimensions, CRS, and affine transform.")
            else:
                scores = confusion_metrics(classes, reference_mask[0], valid & reference_valid)
                st.markdown('<div class="section-label">Reference-mask scores</div>', unsafe_allow_html=True)
                score_keys = list(scores)
                for start in range(0, len(score_keys), 2):
                    score_cols = st.columns(2)
                    for column, key in zip(score_cols, score_keys[start : start + 2]):
                        column.metric(key.replace("_", " ").title(), f"{scores[key]:.3f}")

        if quality_image is not None and quality_valid is not None:
            if cloud_removed is None:
                st.info("Image quality metrics need a cloud-removed output. Use a 13-band image or provide an aligned clear-date replacement.")
            else:
                scores = image_quality_metrics(cloud_removed, quality_image, valid & quality_valid)
                st.markdown('<div class="section-label">Image quality · clear-reference scores</div>', unsafe_allow_html=True)
                if automatic_reference_scene is not None and quality_reference_upload is None and reference_scene_file is None:
                    st.caption(
                        f"Reference: {automatic_reference_scene['location_label']} · "
                        f"{automatic_reference_scene['date']} · "
                        f"{float(automatic_reference_scene['cloud_percent']):.1f}% cloud. "
                        "Scores use all overlapping valid pixels and all input bands."
                    )
                else:
                    st.caption("Scores use all overlapping valid pixels and all input bands.")
                st.caption("Ranges: PSNR 0–100 dB (higher is better, capped); SSIM 0–1 (higher is better); MAE 0–100% of reflectance range (lower is better); SAM 0–180° (lower is better).")
                score_display = (
                    ("PSNR (dB)", f"{scores['PSNR (dB)']:.2f}"),
                    ("SSIM", f"{scores['SSIM']:.3f}"),
                    ("MAE (%)", f"{scores['MAE (% full scale)']:.2f}%"),
                    ("SAM (°)", f"{scores['SAM (°)']:.2f}°"),
                )
                for start in range(0, len(score_display), 2):
                    score_columns = st.columns(2)
                    for column, (label, value) in zip(score_columns, score_display[start : start + 2]):
                        column.metric(label, value)

        st.markdown('<div class="section-label">Exports</div>', unsafe_allow_html=True)
        if cloud_removed is not None:
            st.download_button(
                "Download 2× final output PNG",
                data=final_output_path.read_bytes(),
                file_name=final_output_path.name,
                mime="image/png",
            )
        if details["bands"] == 13:
            st.download_button(
                "Download 4-class GeoTIFF",
                data=make_mask_geotiff(classes, valid, profile, "0=clear, 1=thick cloud, 2=thin cloud, 3=cloud shadow, 255=nodata"),
                file_name="cloud_segmentation_classes.tif",
                mime="image/tiff",
            )
        if cloud_removed is not None:
            st.download_button(
                "Download cloud-removed image GeoTIFF",
                data=make_composite_geotiff(cloud_removed, profile, details["descriptions"], removal_method or "Cloud removal"),
                file_name="cloud_removed_image.tif",
                mime="image/tiff",
            )
        st.download_button(
            "Download binary cloud mask GeoTIFF",
            data=make_mask_geotiff(binary_mask, valid, profile, "0=clear, 1=cloud or shadow, 255=nodata"),
            file_name="cloud_candidate_mask.tif",
            mime="image/tiff",
        )
        st.caption("Exports preserve the source grid. Binary values: 0 = clear, 1 = cloud or shadow, 255 = nodata.")
    except Exception as error:
        st.error(f"Processing failed: {error}")
