// Standard colour spaces to and from sRGB-encoded RGB (Metal): HLS, CIE L*a*b*,
// CIE L*u*v*, YCrCb, and the sRGB transfer curve. See docs/library/colorspace.md and
// kernels/ocl/colorspace.mako; the maths is in colorspace_math.mako.

<%include file="constants.mako" />

// MSL has no cbrt: pow, then one Newton step. Only called with t > 0.
static inline float cs_cbrt(float t) {
    float y = pow(t, 0.333333333f);
    return y - (y * y * y - t) / (3.0f * y * y);
}

#define CS_F3(x, y, z) float3((x), (y), (z))
#define CS_POW(x, y) pow((x), (y))
#define CS_CBRT(x) cs_cbrt(x)
#define CS_MAX(x, y) fmax((x), (y))
#define CS_MIN(x, y) fmin((x), (y))
#define CS_FLOOR(x) floor(x)
#define CS_ABS(x) fabs(x)
#define CS_INLINE static inline

<%include file="colorspace_math.mako" />

<%def name="entries(name)">
kernel void ${name}(device float *a0 [[ buffer(0) ]],
                    device float *a1 [[ buffer(1) ]],
                    device float *a2 [[ buffer(2) ]],
                    device float *o0 [[ buffer(3) ]],
                    device float *o1 [[ buffer(4) ]],
                    device float *o2 [[ buffer(5) ]],
                    uint i [[ thread_position_in_grid ]]) {
    float3 v = cs_${name}(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

kernel void ${name}3(constant int &depth [[ buffer(0) ]],
                     device float *input [[ buffer(1) ]],
                     device float *output [[ buffer(2) ]],
                     uint i [[ thread_position_in_grid ]]) {
    size_t idx = i * (size_t)depth;
    float3 v = cs_${name}(input[idx], input[idx+1], input[idx+2]);
    output[idx] = v.x;
    output[idx+1] = v.y;
    output[idx+2] = v.z;
    if (depth > 3) {
        output[idx+3] = input[idx+3];  // Copy alpha channel through
    }
}
</%def>
% for name in ("rgb2hls", "hls2rgb", "rgb2lab", "lab2rgb", "rgb2luv", "luv2rgb", "rgb2ycrcb", "ycrcb2rgb"):
${entries(name)}
% endfor

kernel void srgb_decode(device float *input [[ buffer(0) ]],
                        device float *output [[ buffer(1) ]],
                        uint i [[ thread_position_in_grid ]]) {
    output[i] = cs_srgb_decode(input[i]);
}

kernel void srgb_encode(device float *input [[ buffer(0) ]],
                        device float *output [[ buffer(1) ]],
                        uint i [[ thread_position_in_grid ]]) {
    output[i] = cs_srgb_encode(input[i]);
}
