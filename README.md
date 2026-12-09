# Sentinel-2 Cloud Removal

A Streamlit app that keeps cloud segmentation visible and then produces a cloud-removed image. It supports:

- **13-band Sentinel-2 L1C:** CloudSEN12+ predicts clear, thick-cloud, thin-cloud, and cloud-shadow classes. Cloud pixels are first filled from clear pixels in an aligned date, then DSen2-CR uses the paired Sentinel-1 VV/VH bands for masked areas without temporal coverage.
- **Single-band or RGB:** CLIPSeg predicts a cloud mask. Add an aligned clearer-date image to replace masked pixels with observed pixels from that date.
- **Single-band temporal mode:** compares a target and earlier baseline on the same grid, displays the positive-change mask, and creates an experimental temporal fill from the baseline.
- **Metrics and exports:** cloud coverage, class counts, projected area where available, optional mask accuracy metrics, bounded PSNR, SSIM, normalized MAE, and SAM against a co-registered clear reference. Each run also writes a labeled four-panel PNG to `outputs/`.

For model reconstruction, use all 13 Sentinel-2 L1C bands in this order: `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`. If the TIFF has recognizable band descriptions, the app reorders them automatically; otherwise it assumes that order. Values in reflectance `[0, 1]` are scaled for DSen2-CR and returned in the original scale. Digital-number values in `[0, 10,000]` are used directly. The CloudSEN12 scenes also contain paired Sentinel-1 `VV`, `VH`, and `angle` bands; the SAR checkpoint uses only `VV` and `VH`, in that order. SAR values are clipped to the model's VV/VH dB ranges and scaled to `[0, 2]`. The sidebar toggle lets you compare SAR and no-SAR DSen2-CR. The appropriate pretrained checkpoint is downloaded from the [official DSen2-CR repository](https://github.com/ameraner/dsen2-cr) on first use and cached under `checkpoints/`.

Single-band and RGB inputs can be segmented, but DSen2-CR needs all 13 spectral bands. For those inputs, provide a clearer aligned date to make a pixel-replacement result. Replacements require identical band count, dimensions, CRS, and affine transform. Cloud and shadow predictions can be wrong, and the reconstruction under thick cloud is an estimate rather than observed ground truth. Temporal positive changes can also come from land cover, vegetation, or lighting changes.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
# Install a matching CPU-only PyTorch/TorchVision pair.
python -m pip install 'torch>=2.14,<2.16' 'torchvision>=0.29,<0.30' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
streamlit run app.py
```

Keep `torch` and `torchvision` on the same backend (CPU or the same CUDA build). Mixing the CPU PyTorch wheel with a CUDA TorchVision wheel leaves the torchvision operators unavailable and causes `operator torchvision::nms does not exist` during model loading.

Upload one, three, or 13-band GeoTIFFs, or choose a location folder and then one of its dated scenes from the grouped CloudSEN12 pickers. Each selected scene loads its own `S2L1C.tif` optical image and paired `S1.tif` SAR; its least-cloudy same-location scene supplies clear pixels for hybrid filling and acts as the image-quality reference. CloudSEN12 `manual_hq` labels identify clear pixels in that date. DSen2-CR fills target cloud pixels that the aligned clear date cannot cover. `S2L2A.tif` remains available in each scene folder for inspection. The app reads `manual_hq` cloud labels when available and falls back to `fmask` to show measured cloud coverage. The scene grids in each location are co-registered. You can upload a different clear reference to override the automatic choice. Clear-reference metrics show PSNR capped at 0–100 dB, SSIM on 0–1, MAE as a percentage of full reflectance range, and SAM on 0–180°. The dataset is published under CC0; see the [CloudSEN12 dataset card](https://huggingface.co/datasets/tacofoundation/cloudsen12) and [CloudSEN12+ dataset card](https://huggingface.co/datasets/isp-uv-es/CloudSEN12Plus).

- [CloudSEN12 location samples](data/)

Reflectance in the real scene is stored as Sentinel-2 L1C digital numbers.

Inputs are limited to 4 million pixels. DSen2-CR inference uses overlapping 128 × 128 tiles with a 96-pixel stride to reduce CPU work while blending tile edges.

Upload an aligned reference mask to calculate accuracy, precision, recall, F1, IoU, and mean IoU. The 4-class output uses `0 = clear`, `1 = thick cloud`, `2 = thin cloud`, `3 = cloud shadow`, and `255 = nodata`. The binary mask uses `0 = clear`, `1 = cloud or shadow`, and `255 = nodata`.

## Project layout

```text
app.py                     Upload, segmentation preview, reconstruction preview, metrics, and downloads
src/segmentation/          Pretrained cloud models and temporal baseline
src/models/                DSen2-CR architecture and checkpoint loader
data/<location>/<scene>/   CloudSEN12 Sentinel-2 imagery, labels, and auxiliaries
outputs/                   Created on demand for processed-scene images
```
