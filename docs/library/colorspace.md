# ColorSpace

Standard colour spaces to and from RGB: HLS, CIE L\*a\*b\*, CIE L\*u\*v\*, YCrCb, and the sRGB transfer curve.

## Overview

`ColorSpace` converts ordinary (sRGB-encoded) RGB images, float32 with values 0 to 1, to four other spaces and back. Every backend runs the same formulas, so no other imaging library is needed for these conversions.

```python
from yapocis.lib.colorspace import ColorSpace

cs = ColorSpace()
```

For CIE XYZ, xyY and other RGB working spaces see {doc}`colormath`. For HSV see {doc}`hsi`.

## The spaces

| Space | Channels | Ranges |
|---|---|---|
| HLS | hue, lightness, saturation | hue in turns, 0 up to but not including 1; lightness and saturation 0 to 1 |
| Lab | L\*, a\*, b\* | L 0 to 100; a about -86 to 98; b about -108 to 95 |
| Luv | L\*, u\*, v\* | L 0 to 100; u about -83 to 175; v about -134 to 108 |
| YCrCb | Y, Cr, Cb | 0 to 1; grey has Cr = Cb = 0.5 |

- **HLS:** the usual hexcone model, as in Python's `colorsys`. Hue is 0 at red and rises through yellow, green (1/3), cyan, blue (2/3) and magenta. Multiply by 360 for degrees. Grey has hue 0 and saturation 0.
- **Lab and Luv:** the CIE 1976 formulas for the D65 white point, with the CIE's exact constants (216/24389 and 24389/27). RGB is decoded with the sRGB curve first, then taken to XYZ with colormath's `srgb_d65` matrix; the white point is that matrix's row sums. Black is exactly (0, 0, 0).
- **YCrCb:** BT.601 luma (0.299, 0.587, 0.114) with full-range chroma centred on 0.5, the JFIF definition: `Cr = (R - Y) / 1.402 + 0.5` and `Cb = (B - Y) / 1.772 + 0.5`. No sRGB decoding. The channel order is Y, Cr, Cb.

`ColorSpace`'s hue runs the standard way round the wheel. {doc}`hsi`'s hue runs the other way (green at 2/3).

## Methods

Each conversion has two forms.

- **Planes:** `rgb2hls`, `hls2rgb`, `rgb2lab`, `lab2rgb`, `rgb2luv`, `luv2rgb`, `rgb2ycrcb`, `ycrcb2rgb` take three arrays of one shape and return three.
- **Images:** the same names ending in `3` take one array whose last axis holds the channels and return another of the same shape. A fourth channel (alpha) is copied through unchanged.

```python
import numpy as np
from yapocis.lib.colorspace import ColorSpace
from yapocis.utils.basic import get_test_image

rgb = get_test_image()            # (W, H, 3) float32, 0 to 1
cs = ColorSpace()

lab = cs.rgb2lab3(rgb)            # one image in, one image out
back = cs.lab2rgb3(lab)
print(float(np.abs(back - rgb).max()))

r, g, b = (np.ascontiguousarray(rgb[..., i]) for i in range(3))
l, a, b2 = cs.rgb2lab(r, g, b)    # planes in, planes out
```

The inverse conversions do not clip. A colour outside the sRGB gamut gives values above 1, and a negative linear value gives 0.

### srgb_decode and srgb_encode

The sRGB transfer curve (IEC 61966-2-1), value by value, on an array of any shape.

```python
linear = cs.srgb_decode(rgb)      # sRGB-encoded to linear light
encoded = cs.srgb_encode(linear)  # and back
```

Negative values give 0.

## Accuracy

Results are float32. Against the same formulas worked in double precision, the GPU backends are within about 0.0001 for Lab and Luv (whose L runs to 100), and within 0.000001 for HLS and YCrCb. A round trip returns RGB to within 0.00001.

The cube root and the 2.4 power in the Lab, Luv and sRGB formulas come from each device's own maths library, so two devices can differ in the last bits. The Numba backend works in double precision and rounds at the end.

Other libraries use slightly different constants or methods, so expect differences from them. Measured on a photograph and a 33-step lattice of colours, against OpenCV 4.14 (float32 input), scikit-image 0.26 and Python's `colorsys`:

| Conversion | Against | Worst difference |
|---|---|---|
| Lab | scikit-image | 0.0013 in L, 0.005 in a and b |
| Lab | OpenCV | 0.19 in L, 0.41 in a, 0.29 in b on the photograph; 0.01 on the lattice |
| Luv | scikit-image | 0.0013 in L, 0.009 in u and v |
| Luv | OpenCV | 0.005 in L, 0.017 in u and v |
| YCrCb | OpenCV | none in Y, 0.0003 in Cr and Cb |
| HLS | OpenCV | 0.00003 degrees of hue, 0.0000001 in L and S |
| HLS | `colorsys` | 0.0000001 of a turn, 0.000003 in S |

- scikit-image and OpenCV use a six-figure sRGB matrix and the rounded Lab constants 0.008856 and 7.787.
- OpenCV's float32 Lab is as far from scikit-image as it is from these kernels, and is close only at the lattice points, which suggests that it interpolates a table.
- OpenCV's float YCrCb uses three-figure chroma factors (0.713 and 0.564).

A round trip through these kernels returns the photograph to within 0.000001; through OpenCV's float32 Lab it returns to within 0.004.

## Underlying Kernel: colorspace

`ColorSpace` uses the `colorspace` interface: eight kernels on planes, eight on interleaved images, and two for the sRGB curve.

```
interface colorspace {
    kernel rgb2lab(in float r, in float g, in float b, out_like float r, out_like float r, out_like float r);
    kernel lab2rgb(in float l, in float a, in float b, out_like l, out_like l, out_like l);
    kernel rgb2lab3(depth_of rgb, in float rgb, out_like rgb);
    with { dispatch_size (dim_0_of rgb * dim_1_of rgb); };
    kernel lab2rgb3(depth_of lab, in float lab, out_like lab);
    with { dispatch_size (dim_0_of lab * dim_1_of lab); };
    # ... and the same for hls, luv and ycrcb
    kernel srgb_decode(in float input, out_like input);
    kernel srgb_encode(in float input, out_like input);
};
```

The OpenCL, Metal and CUDA templates share one file of scalar maths, `colorspace_math.mako`, kept identical in the three kernel directories.

## See Also

- {doc}`colormath` - CIE XYZ, xyY and RGB working spaces
- {doc}`hsi` - HSI color space
- {doc}`channels` - Channel manipulation utilities
