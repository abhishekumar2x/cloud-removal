"""Common interface and validation for image reconstruction models."""

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class ReconstructionModel(nn.Module, ABC):
    """Base class for models that reconstruct batched image tensors.

    Images use the PyTorch ``[batch, channels, height, width]`` layout. A
    cloud mask, when supplied, is a one-channel tensor with shape
    ``[batch, 1, height, width]`` or ``[batch, height, width]``. Nonzero mask
    values mark pixels to be treated as cloudy. Input and output channel
    counts are explicit configuration values, so no Sentinel-2 band list is
    assumed here.

    Subclasses implement :meth:`_reconstruct`; this class checks inputs and
    verifies the result shape around that implementation.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Set the configurable input and output channel counts."""
        super().__init__()
        if not isinstance(in_channels, int) or isinstance(in_channels, bool) or in_channels <= 0:
            raise ValueError("in_channels must be a positive integer")
        if not isinstance(out_channels, int) or isinstance(out_channels, bool) or out_channels <= 0:
            raise ValueError("out_channels must be a positive integer")
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, image: Tensor, cloud_mask: Tensor | None = None) -> Tensor:
        """Validate inputs and return a reconstructed image tensor.

        Args:
            image: Floating-point image batch with shape ``[B, C, H, W]``.
            cloud_mask: Optional one-channel cloud mask. Nonzero pixels are
                considered cloudy. It must match the image batch and spatial
                dimensions and be on the same device.

        Returns:
            A floating-point tensor with shape
            ``[B, out_channels, H, W]`` on the input device.

        Raises:
            TypeError: If an image or mask is not a PyTorch tensor, or the
                image does not have a floating-point dtype.
            ValueError: If tensor dimensions or channel counts are invalid.
        """
        self._validate_image(image)
        normalized_mask = self._validate_mask(image, cloud_mask)
        result = self._reconstruct(image, normalized_mask)

        if not isinstance(result, Tensor):
            raise TypeError("_reconstruct must return a PyTorch tensor")
        expected_shape = (image.shape[0], self.out_channels, image.shape[2], image.shape[3])
        if tuple(result.shape) != expected_shape:
            raise ValueError(
                f"reconstruction output must have shape {expected_shape}, "
                f"got {tuple(result.shape)}"
            )
        if not result.is_floating_point():
            raise TypeError("reconstruction output must have a floating-point dtype")
        if result.device != image.device:
            raise ValueError("reconstruction output must be on the same device as the input image")
        return result

    def _validate_image(self, image: Tensor) -> None:
        """Check image tensor type, rank, dimensions, dtype, and channels."""
        if not isinstance(image, Tensor):
            raise TypeError("image must be a PyTorch tensor")
        if image.ndim != 4:
            raise ValueError("image must have shape [batch, channels, height, width]")
        batch, channels, height, width = image.shape
        if batch <= 0 or height <= 0 or width <= 0:
            raise ValueError("image batch, height, and width must all be greater than zero")
        if channels != self.in_channels:
            raise ValueError(f"image has {channels} channels; expected {self.in_channels}")
        if not image.is_floating_point():
            raise TypeError("image must have a floating-point dtype")

    def _validate_mask(self, image: Tensor, cloud_mask: Tensor | None) -> Tensor | None:
        """Check a mask and add its single-channel dimension when needed."""
        if cloud_mask is None:
            return None
        if not isinstance(cloud_mask, Tensor):
            raise TypeError("cloud_mask must be a PyTorch tensor or None")
        if cloud_mask.ndim == 3:
            cloud_mask = cloud_mask.unsqueeze(1)
        if cloud_mask.ndim != 4:
            raise ValueError("cloud_mask must have shape [batch, height, width] or [batch, 1, height, width]")
        if cloud_mask.shape[1] != 1:
            raise ValueError("cloud_mask must have exactly one channel")
        expected = (image.shape[0], 1, image.shape[2], image.shape[3])
        if tuple(cloud_mask.shape) != expected:
            raise ValueError(f"cloud_mask must have shape {expected}, got {tuple(cloud_mask.shape)}")
        if cloud_mask.device != image.device:
            raise ValueError("cloud_mask and image must be on the same device")
        if not (cloud_mask.is_floating_point() or cloud_mask.dtype == torch.bool or cloud_mask.dtype in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
        )):
            raise TypeError("cloud_mask must have a boolean or numeric dtype")
        return cloud_mask

    @abstractmethod
    def _reconstruct(self, image: Tensor, cloud_mask: Tensor | None) -> Tensor:
        """Perform model-specific reconstruction after input validation."""
        raise NotImplementedError


class DummyReconstructionModel(ReconstructionModel):
    """Temporary, deterministic pass-through model for pipeline checks.

    Clear pixels are copied through. Pixels marked cloudy are set to zero as
    a visible placeholder; this is not a cloud-removal algorithm. If the
    configured output has fewer channels, extra input channels are dropped;
    if it has more, extra output channels are zero-filled. This keeps the
    interface configurable without assuming a final Sentinel-2 band setup.
    """

    def __init__(self, in_channels: int, out_channels: int | None = None) -> None:
        """Create a dummy model, defaulting output channels to input channels."""
        super().__init__(in_channels, in_channels if out_channels is None else out_channels)

    def _reconstruct(self, image: Tensor, cloud_mask: Tensor | None) -> Tensor:
        """Copy matching channels and optionally zero the masked pixels."""
        result = image.new_zeros((image.shape[0], self.out_channels, image.shape[2], image.shape[3]))
        channels_to_copy = min(self.in_channels, self.out_channels)
        result[:, :channels_to_copy] = image[:, :channels_to_copy]
        if cloud_mask is not None:
            cloudy = cloud_mask != 0
            result = result.masked_fill(cloudy.expand(-1, self.out_channels, -1, -1), 0)
        return result
