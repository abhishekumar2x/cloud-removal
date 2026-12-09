"""PyTorch implementation of the DSen2-CR no-SAR and SAR networks.

The module also provides a strict converter for the published Keras HDF5
convolution weights. The HDF5 dependency is loaded only when the converter is
called, so using the PyTorch model does not require h5py. The loader validates
weights against the selected input architecture.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .model_interface import ReconstructionModel


class ResidualBlock(nn.Module):
    """Two-convolution residual block with the DSen2-CR 0.1 residual scale.

    The first convolution is followed by ReLU. The second convolution's
    result is multiplied by ``residual_scale`` before being added to the
    block input. This keeps the block's channel and spatial dimensions fixed.
    """

    def __init__(self, features: int = 256, residual_scale: float = 0.1) -> None:
        """Create a same-padded convolution pair for a fixed feature width."""
        super().__init__()
        if not isinstance(features, int) or isinstance(features, bool) or features <= 0:
            raise ValueError("features must be a positive integer")
        if not isinstance(residual_scale, (int, float)) or residual_scale <= 0:
            raise ValueError("residual_scale must be a positive number")
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, padding=1)
        self.residual_scale = float(residual_scale)

    def forward(self, inputs: Tensor) -> Tensor:
        """Apply the convolutional residual transform and scaled addition."""
        residual = self.conv1(inputs)
        residual = self.relu(residual)
        residual = self.conv2(residual)
        return inputs + self.residual_scale * residual


class DSen2CR(ReconstructionModel):
    """DSen2-CR optical model, optionally conditioned on VV and VH SAR bands.

    Inputs use ``[B, 13, H, W]`` without SAR or ``[B, 15, H, W]`` with the
    13 optical bands followed by VV and VH. Both variants predict 13 optical
    bands and use the cloudy optical input for the long skip connection.
    """

    IN_CHANNELS = 13
    OUT_CHANNELS = 13
    FEATURES = 256
    BLOCK_COUNT = 16
    RESIDUAL_SCALE = 0.1

    def __init__(self, use_sar: bool = False) -> None:
        """Build the published no-SAR or SAR-conditioned architecture."""
        if not isinstance(use_sar, bool):
            raise TypeError("use_sar must be a bool")
        input_channels = self.IN_CHANNELS + (2 if use_sar else 0)
        super().__init__(in_channels=input_channels, out_channels=self.OUT_CHANNELS)
        self.use_sar = use_sar
        self.initial_conv = nn.Conv2d(input_channels, self.FEATURES, kernel_size=3, padding=1)
        self.initial_relu = nn.ReLU(inplace=False)
        self.residual_blocks = nn.ModuleList(
            ResidualBlock(self.FEATURES, self.RESIDUAL_SCALE) for _ in range(self.BLOCK_COUNT)
        )
        self.final_conv = nn.Conv2d(self.FEATURES, self.OUT_CHANNELS, kernel_size=3, padding=1)

    def _reconstruct(self, image: Tensor, cloud_mask: Tensor | None) -> Tensor:
        """Predict an optical residual and add it to the cloudy input.

        ``cloud_mask`` is accepted to satisfy the shared reconstruction
        interface, but is not used by this architecture.
        """
        del cloud_mask
        optical = image[:, : self.OUT_CHANNELS]
        features = self.initial_relu(self.initial_conv(image))
        for block in self.residual_blocks:
            features = block(features)
        return optical + self.final_conv(features)


def _convolutions_in_checkpoint_order(model: DSen2CR) -> list[nn.Conv2d]:
    """Return the model's 34 convolutions in Keras layer-number order."""
    convolutions = [model.initial_conv]
    for block in model.residual_blocks:
        convolutions.extend((block.conv1, block.conv2))
    convolutions.append(model.final_conv)
    return convolutions


def load_dsen2_cr_hdf5_weights(model: DSen2CR, checkpoint_path: str | Path) -> DSen2CR:
    """Load Keras HDF5 convolution weights into a DSen2CR PyTorch model.

    The converter expects 34 named layers, ``conv2d_1`` through
    ``conv2d_34``, each containing exactly a kernel and bias dataset. Keras
    kernels are stored as ``[H, W, in_channels, out_channels]``; this
    function transposes axes ``(3, 2, 0, 1)`` into PyTorch's
    ``[out_channels, in_channels, H, W]`` layout. Bias elements are copied
    in their existing order.

    All datasets and shapes are validated before any model parameter is
    changed. Unknown, missing, duplicate, non-finite, or wrongly shaped
    tensors cause a clear exception; no layer mapping is silently skipped.

    Args:
        model: A :class:`DSen2CR` instance to populate.
        checkpoint_path: Path to a Keras HDF5 checkpoint.

    Returns:
        The same model instance, with the validated weights loaded.

    Raises:
        TypeError: If ``model`` or ``checkpoint_path`` has an unsupported type.
        FileNotFoundError: If the checkpoint path does not exist.
        ImportError: If h5py is unavailable in the current environment.
        ValueError: If the checkpoint has missing, unexpected, duplicate,
            non-finite, or incompatible tensors.
        OSError: If the file is not a readable HDF5 checkpoint.
    """
    if not isinstance(model, DSen2CR):
        raise TypeError("model must be a DSen2CR instance")
    if not isinstance(checkpoint_path, (str, Path)):
        raise TypeError("checkpoint_path must be a string or pathlib.Path")
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint file does not exist: {checkpoint}")
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("h5py is required to load Keras HDF5 checkpoints") from exc

    # Gather tensors by layer and role. Requiring every dataset to match this
    # contract also catches optimizer tensors and unexpected layers.
    layer_pattern = re.compile(r"(?:^|/)conv2d_(\d+)(?:/|$)")
    weights: dict[int, dict[str, np.ndarray]] = {}
    unexpected: list[str] = []

    def collect_dataset(name: str, dataset: h5py.Dataset) -> None:
        match = layer_pattern.search(name)
        basename = name.rsplit("/", 1)[-1].split(":", 1)[0]
        if match is None or basename not in {"kernel", "bias"}:
            unexpected.append(name)
            return
        layer_number = int(match.group(1))
        layer_weights = weights.setdefault(layer_number, {})
        if basename in layer_weights:
            unexpected.append(f"duplicate {basename} tensor for conv2d_{layer_number}: {name}")
            return
        layer_weights[basename] = np.asarray(dataset[()])

    try:
        with h5py.File(checkpoint, "r") as h5_file:
            h5_file.visititems(
                lambda name, item: collect_dataset(name, item)
                if isinstance(item, h5py.Dataset)
                else None
            )
    except OSError as exc:
        raise OSError(f"could not read HDF5 checkpoint {checkpoint}: {exc}") from exc

    expected_layer_numbers = set(range(1, 35))
    missing_layers = sorted(expected_layer_numbers - set(weights))
    extra_layers = sorted(set(weights) - expected_layer_numbers)
    missing_tensors = [
        f"conv2d_{number}/{role}"
        for number in sorted(expected_layer_numbers & set(weights))
        for role in ("kernel", "bias")
        if role not in weights[number]
    ]
    if unexpected or missing_layers or extra_layers or missing_tensors:
        details = []
        if missing_layers:
            details.append(f"missing layers: {missing_layers}")
        if missing_tensors:
            details.append(f"missing tensors: {missing_tensors}")
        if extra_layers:
            details.append(f"unexpected layer numbers: {extra_layers}")
        if unexpected:
            details.append(f"unexpected datasets: {unexpected}")
        raise ValueError("invalid DSen2-CR HDF5 checkpoint; " + "; ".join(details))

    convolutions = _convolutions_in_checkpoint_order(model)
    validated: list[tuple[Tensor, Tensor, np.ndarray, np.ndarray]] = []
    for layer_number, convolution in enumerate(convolutions, start=1):
        layer_weights = weights[layer_number]
        kernel = layer_weights["kernel"]
        bias = layer_weights["bias"]
        keras_kernel_shape = (
            convolution.kernel_size[0],
            convolution.kernel_size[1],
            convolution.in_channels,
            convolution.out_channels,
        )
        if tuple(kernel.shape) != keras_kernel_shape:
            raise ValueError(
                f"conv2d_{layer_number} kernel shape must be {keras_kernel_shape} "
                f"in Keras layout, got {tuple(kernel.shape)}"
            )
        expected_bias_shape = (convolution.out_channels,)
        if tuple(bias.shape) != expected_bias_shape:
            raise ValueError(
                f"conv2d_{layer_number} bias shape must be {expected_bias_shape}, "
                f"got {tuple(bias.shape)}"
            )
        if not np.issubdtype(kernel.dtype, np.number) or not np.issubdtype(bias.dtype, np.number):
            raise ValueError(f"conv2d_{layer_number} kernel and bias must be numeric")
        if not np.isfinite(kernel).all() or not np.isfinite(bias).all():
            raise ValueError(f"conv2d_{layer_number} kernel and bias must contain only finite values")
        transposed_kernel = np.transpose(kernel, (3, 2, 0, 1)).copy()
        validated.append((convolution.weight, convolution.bias, transposed_kernel, bias.copy()))

    # Parameters are mutated only after every expected tensor has passed.
    with torch.no_grad():
        for weight_parameter, bias_parameter, kernel_array, bias_array in validated:
            weight_parameter.copy_(torch.as_tensor(kernel_array, device=weight_parameter.device,
                                                   dtype=weight_parameter.dtype))
            bias_parameter.copy_(torch.as_tensor(bias_array, device=bias_parameter.device,
                                                 dtype=bias_parameter.dtype))
    return model


__all__ = ["DSen2CR", "ResidualBlock", "load_dsen2_cr_hdf5_weights"]
