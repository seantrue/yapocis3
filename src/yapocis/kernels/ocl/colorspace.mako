// Standard colour spaces to and from sRGB-encoded RGB: HLS, CIE L*a*b*, CIE L*u*v*,
// YCrCb, and the sRGB transfer curve. See docs/library/colorspace.md.
//
// The conversions are scalar functions, written the same way in the Metal and CUDA
// templates and in the Rust CPU port, so a change here needs the same change there.
// Every literal is single precision.
//
// CIE constants: the sRGB (D65) matrix is colormath's srgb_d65.rgb2xyz, the white point
// is its row sums, and the inverse matrix is its inverse in double precision
// (claude-debug/colorspace_constants.py prints them).
// For the formulas see http://www.brucelindbloom.com/index.html?Math.html

<%include file="constants.mako" />

#define CS_F3(x, y, z) ((float3)((x), (y), (z)))
#define CS_POW(x, y) pow((x), (y))
#define CS_CBRT(x) cbrt(x)
#define CS_MAX(x, y) fmax((x), (y))
#define CS_MIN(x, y) fmin((x), (y))
#define CS_FLOOR(x) floor(x)
#define CS_ABS(x) fabs(x)
#define CS_INLINE static __inline

<%include file="colorspace_math.mako" />

<%def name="entries(name)">
__kernel
void ${name}(__global float *a0, __global float *a1, __global float *a2, __global float *o0, __global float *o1, __global float *o2) {
    size_t i = get_global_id(0);
    float3 v = cs_${name}(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

__kernel
void ${name}3(int depth, __global float *input, __global float *output) {
    size_t i = get_global_id(0) * depth;
    float3 v = cs_${name}(input[i], input[i+1], input[i+2]);
    output[i] = v.x;
    output[i+1] = v.y;
    output[i+2] = v.z;
    if (depth > 3) {
        output[i+3] = input[i+3];  // Copy alpha channel through
    }
}
</%def>
% for name in ("rgb2hls", "hls2rgb", "rgb2lab", "lab2rgb", "rgb2luv", "luv2rgb", "rgb2ycrcb", "ycrcb2rgb"):
${entries(name)}
% endfor

__kernel
void srgb_decode(__global float *input, __global float *output) {
    size_t i = get_global_id(0);
    output[i] = cs_srgb_decode(input[i]);
}

__kernel
void srgb_encode(__global float *input, __global float *output) {
    size_t i = get_global_id(0);
    output[i] = cs_srgb_encode(input[i]);
}
