from collections.abc import Iterator

"""
Higher level wrapper for anisotropic filter (Perona/Malik).
"""
import numpy as np

#  Copyright Sean D. True and Swapwizard LLC (c) 2011-2026.
# http://mail.scipy.org/pipermail/scipy-user/2009-February/020125.html
# Anisotropic Diffusion, as per Perona and Malik's paper (see section V).
from yapocis.lib.channels import (
    join_channels,
    join_planes,
    split_channels,
    split_planes,
)
from yapocis.lib.hsi import *
from yapocis.utils.basic import get_image_depth
from yapocis.utils.stereo_typing import *

from .bound_kernels import BoundKernels
from .hsi import HSI


class Anisodiff(BoundKernels):
    INTERFACE = "anisodiff"
    use_async = None
    use_async_write = None

    filter_by_depth = ["filterImage", "filterImage2", "filterImage3", "filterImage4"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hsi = HSI(device_name=kwargs.get("device_name"))

    def select_by_depth(self, image, suffix=""):
        depth = get_image_depth(image)
        attr = self.filter_by_depth[depth - 1]
        attr = f"{attr}{suffix}" if suffix else attr
        selected = getattr(self.kmgr, attr, None)
        if selected is None:
            raise ValueError(f"No {attr} kernel found for array shape {image.shape}")
        return selected

    @staticmethod
    def pad_planes(image):
        """Pad a 3-plane image to 4 planes, so it runs through the 4-plane kernel.

        The 3-plane kernel reads four floats a pixel on every backend (a float3
        is 16 bytes in OpenCL and Metal, and the CUDA kernel reads float4 to
        match), so a (W, H, 3) array does not fit it.
        Returns (array, padded).
        """
        if image.ndim == 3 and image.shape[2] == 3:
            zeros = np.zeros(image.shape[:2], dtype=image.dtype)
            return np.dstack((image, zeros)), True
        return image, False

    def global_size_by_depth(self, image):
        depth = get_image_depth(image)
        return image.size // depth

    def anisodiff_n(
        self, image: Image1234, n: int, scale: float = 3.0, step_size: float = 0.2
    ) -> Image1234:
        """
        Perform n iterations of Perona/Malik filter on 2D/3D array.

        Args:
           image: 2d /3d array, dtype = np.float32
           n: iterations
           scale: Perona/Malik scale parameter
           step_size: Perona/Malik step parameter

        Returns:
           2D/3d array containing filtered image
        """
        if step_size > 0.25:
            raise ValueError(
                "step_size parameter must be <= 0.25 for numerical stability."
            )
        image = image.copy() if image.max() > 1.0 else image * 256.0
        input, padding_required = self.pad_planes(image)
        output = np.empty_like(input)
        filter_res = self.select_by_depth(input, suffix="_res")
        global_size = self.global_size_by_depth(input)

        filter_res.write(input)
        filter_res.write(output)

        if self.use_async:
            # Async path: enqueue all iterations without waiting
            with self.kmgr.async_mode():
                for i in range(n):
                    filter_res(
                        input,
                        scale,
                        step_size,
                        output,
                        global_size=global_size,
                        resident=(input, output),
                    )
                    input, output = output, input
        else:
            # Synchronous path (traditional)
            for i in range(n):
                filter_res(
                    input,
                    scale,
                    step_size,
                    output,
                    global_size=global_size,
                    resident=(input, output),
                )
                input, output = output, input

        # After the final swap, `input` holds the result of the last iteration
        result = input
        filter_res.read(result)
        if padding_required:
            result = result[:, :, :3]
        return result / 256.0

    def anisodiff(
        self, image: Image1234, scale: float = 3.0, step_size: float = 0.2
    ) -> Iterator[Image1234]:
        """
        Yields Perona/Malik filtered images from 2D array.

        Args:
           image: 2d array, dtype = np.float32
           scale: Perona/Malik scale
           step_size: Perona/Malik step

        Returns:
          iterator of Image1234
        """
        if step_size > 0.25:
            raise ValueError(
                "step_size parameter must be <= 0.25 for numerical stability."
            )
        image = image.copy()
        if image.max() <= 1.0:
            print("Rescaling")
            image *= 256.0
        input, padded = self.pad_planes(image)
        output = np.empty_like(input)
        filter_res = self.select_by_depth(input, suffix="_res")
        global_size = self.global_size_by_depth(input)
        filter_res.write(input)
        filter_res.write(output)
        while True:
            filter_res(
                input,
                scale,
                step_size,
                output,
                global_size=global_size,
                resident=(input, output),
            )
            filter_res.read(output)
            yield (output[:, :, :3] if padded else output) / 256
            input, output = output, input

    def anisodiff_rgbI(
        self, rgb: Array, scale: float = 3.0, step_size: float = 0.2
    ) -> Iterator[Image3]:
        """
        Yields Perona/Malik filtered RGB images from an WxHx3 array of RGB values.
        Filtering is done by extracting and filtering the intensity component.

        Args:
           rgb: 2d array, dtype = np.float32
           scale: Perona/Malik scale parameter
           step_size: Perona/Malik step step parameter

        Returns:
           iterator of Image3
        """
        H, S, I = self.hsi.rgb2hsi(*split_channels(rgb))
        filtered = self.anisodiff(I, scale=scale, step_size=step_size)

        frame = 0
        while 1:
            fI = next(filtered)
            rgb = join_channels(*self.hsi.hsi2rgb(H, S, fI))
            frame += 1
            yield rgb

    def anisodiff_rgbI_n(
        self, rgb: Image3, n: int, scale: float = 3.0, step_size: float = 0.2
    ) -> Image3:
        """
        Perform n iterations of Perona/Malik filtering on a RGB image.
        Filtering is done by extracting and filtering the intensity component.

        Args:
               rgb: 3d array, dtype = np.float32
           n: iterations
           scale: Perona/Malik scale parameter
           step_size: Perona/Malik step step parameter

        Returns:
           RGB array containing filtered image
        """
        H, S, I = self.hsi.rgb2hsi(*split_channels(rgb))
        fI = self.anisodiff_n(I, n, scale=scale, step_size=step_size)
        rgb = join_channels(*self.hsi.hsi2rgb(H, S, fI))
        return rgb

    def anisodiff_rgbIS(
        self, rgb: Image3, scale: float = 3.0, step_size: float = 0.2
    ) -> Iterator[Image3]:
        """
        Yields Perona/Malik filtered RGB images from an WxHx3 array of RGB values.
        Filtering is done by extracting and filtering the intensity and saturation components.

        Args:
               rgb: 3D array, dtype = np.float32
           scale: Perona/Malik scale parameter
           step_size: Perona/Malik step step parameter

        Returns:
           sequence of 3D Arrays
        """
        H, S, I = self.hsi.rgb2hsi(*split_channels(rgb))
        SI = join_planes(S, I)
        filteredSI = self.anisodiff(SI, scale=scale, step_size=step_size)

        frame = 0
        while 1:
            fSI = next(filteredSI)
            fS, fI = split_planes(fSI)
            rgb = join_channels(*self.hsi.hsi2rgb(H, fS, fI))
            frame += 1
            yield rgb

    def anisodiff_rgbIS_n(
        self, rgb: Image3, n: int, scale: float = 3.0, step_size: float = 0.2
    ) -> Image3:
        """
        Perform n iterations of Perona/Malik filtering on a RGB image.
        Filtering is done by extracting and filtering the intensity and saturation components.

        Args:
               rgb: 3d array, dtype = np.float32
           n: iterations
           scale: Perona/Malik scale parameter
           step_size: Perona/Malik step step parameter

        Returns:
           RGB array containing filtered image
        """
        H, S, I = self.hsi.rgb2hsi(*split_channels(rgb))
        SI = join_planes(S, I)
        fSI = self.anisodiff_n(SI, n, scale=scale, step_size=step_size)
        fS, fI = split_planes(fSI)
        rgb = join_channels(*self.hsi.hsi2rgb(H, fS, fI))
        return rgb
