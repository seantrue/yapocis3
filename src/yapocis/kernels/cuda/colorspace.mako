<%include file="constants.mako"/>

// Standard colour spaces to and from sRGB-encoded RGB (CUDA): HLS, CIE L*a*b*,
// CIE L*u*v*, YCrCb, and the sRGB transfer curve. See docs/library/colorspace.md and
// kernels/ocl/colorspace.mako; the maths is in colorspace_math.mako.

#define CS_F3(x, y, z) make_float3((x), (y), (z))
#define CS_POW(x, y) powf((x), (y))
#define CS_CBRT(x) cbrtf(x)
#define CS_MAX(x, y) fmaxf((x), (y))
#define CS_MIN(x, y) fminf((x), (y))
#define CS_FLOOR(x) floorf(x)
#define CS_ABS(x) fabsf(x)
#define CS_INLINE static __device__ __inline__

<%include file="colorspace_math.mako"/>

<%def name="entries(name)">
extern "C" __kernel
void ${name}(float *a0, float *a1, float *a2, float *o0, float *o1, float *o2 GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    float3 v = cs_${name}(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

extern "C" __kernel
void ${name}3(int depth, float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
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

extern "C" __kernel
void srgb_decode(float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    output[i] = cs_srgb_decode(input[i]);
}

extern "C" __kernel
void srgb_encode(float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    output[i] = cs_srgb_encode(input[i]);
}
