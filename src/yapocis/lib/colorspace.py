#  Copyright Sean D. True and Swapwizard LLC (c) 2011-2026.
"""Standard colour spaces to and from sRGB-encoded RGB: HLS, CIE L*a*b*, CIE L*u*v*, YCrCb,
and the sRGB transfer curve.

RGB is float32, 0-1, sRGB-encoded as in ordinary images. The other spaces:

- HLS: hue in turns, 0 up to but not including 1, from red (0) through yellow, green (1/3)
  and blue (2/3); lightness and saturation 0-1.
- Lab: CIE L*a*b* for the D65 white point: L 0-100, a and b roughly -110 to 110.
- Luv: CIE L*u*v* for the D65 white point: L 0-100, u roughly -85 to 175, v roughly -135
  to 110.
- YCrCb: BT.601 luma and full-range chroma centred on 0.5 (the JFIF definition), in the
  order Y, Cr, Cb.

Lab and Luv decode the sRGB curve first, and use colormath's ``srgb_d65`` matrix. The
inverse conversions do not clip: a colour outside the sRGB gamut gives values above 1,
and a negative linear value gives 0.

Each conversion comes in two forms. The plain name takes three planes and returns three
planes (``l, a, b = cs.rgb2lab(r, g, b)``); the name ending in ``3`` takes one image whose
last axis is the channels and returns another (``lab = cs.rgb2lab3(rgb)``), copying a
fourth channel through unchanged.

For HSV use :class:`yapocis.lib.hsi.HSI`, whose hue runs the other way round the wheel.
"""

import numpy as np
from numpy.typing import NDArray

from yapocis.lib.bound_kernels import BoundKernels
from yapocis.utils.stereo_typing import Image3

#: Conversions to and from RGB, each a pair of kernels (planes, interleaved).
CONVERSIONS = (
    "rgb2hls",
    "hls2rgb",
    "rgb2lab",
    "lab2rgb",
    "rgb2luv",
    "luv2rgb",
    "rgb2ycrcb",
    "ycrcb2rgb",
)


class ColorSpace(BoundKernels):
    INTERFACE = "colorspace"

    def _image(self, kernel: str, image: Image3) -> Image3:
        out = self.kmgr.callable[kernel](
            image, global_size=image.size // image.shape[-1]
        )
        out = out.copy()
        self.purge()
        return out

    def rgb2hls3(self, rgb: Image3) -> Image3:
        """RGB image to hue (turns), lightness, saturation."""
        return self._image("rgb2hls3", rgb)

    def hls2rgb3(self, hls: Image3) -> Image3:
        """Hue (turns), lightness, saturation image to RGB."""
        return self._image("hls2rgb3", hls)

    def rgb2lab3(self, rgb: Image3) -> Image3:
        """RGB image to CIE L*a*b* (D65)."""
        return self._image("rgb2lab3", rgb)

    def lab2rgb3(self, lab: Image3) -> Image3:
        """CIE L*a*b* (D65) image to RGB, not clipped."""
        return self._image("lab2rgb3", lab)

    def rgb2luv3(self, rgb: Image3) -> Image3:
        """RGB image to CIE L*u*v* (D65)."""
        return self._image("rgb2luv3", rgb)

    def luv2rgb3(self, luv: Image3) -> Image3:
        """CIE L*u*v* (D65) image to RGB, not clipped."""
        return self._image("luv2rgb3", luv)

    def rgb2ycrcb3(self, rgb: Image3) -> Image3:
        """RGB image to Y, Cr, Cb."""
        return self._image("rgb2ycrcb3", rgb)

    def ycrcb2rgb3(self, ycrcb: Image3) -> Image3:
        """Y, Cr, Cb image to RGB."""
        return self._image("ycrcb2rgb3", ycrcb)

    def _curve(self, kernel: str, values: NDArray[np.float32]) -> NDArray[np.float32]:
        out = self.kmgr.callable[kernel](values, global_size=values.size)
        out = out.copy()
        self.purge()
        return out

    def srgb_decode(self, values: NDArray[np.float32]) -> NDArray[np.float32]:
        """sRGB-encoded values to linear light, value by value; negatives give 0."""
        return self._curve("srgb_decode", values)

    def srgb_encode(self, values: NDArray[np.float32]) -> NDArray[np.float32]:
        """Linear-light values to sRGB-encoded, value by value; negatives give 0."""
        return self._curve("srgb_encode", values)
