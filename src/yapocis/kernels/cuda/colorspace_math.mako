// Colour space maths shared by the OpenCL, Metal and CUDA colorspace templates: the three
// copies of this file are identical (tests/lib/processing/test_colorspace.py checks).
// The including template defines CS_INLINE, CS_F3, CS_POW, CS_CBRT, CS_MAX, CS_MIN,
// CS_FLOOR and CS_ABS for its language. Scalars only, single precision throughout.

// ---- sRGB transfer curve (IEC 61966-2-1); negative values are treated as 0 ----

CS_INLINE float cs_srgb_decode(float v) {
    v = CS_MAX(v, 0.0f);
    return v <= 0.04045f ? v / 12.92f : CS_POW((v + 0.055f) / 1.055f, 2.4f);
}

CS_INLINE float cs_srgb_encode(float v) {
    v = CS_MAX(v, 0.0f);
    return v <= 0.0031308f ? v * 12.92f : 1.055f * CS_POW(v, 0.416666667f) - 0.055f;
}

// ---- HLS: hue in turns [0, 1) from red through yellow and green, lightness, saturation ----

CS_INLINE float3 cs_rgb2hls(float r, float g, float b) {
    float mx = CS_MAX(r, CS_MAX(g, b));
    float mn = CS_MIN(r, CS_MIN(g, b));
    float sum = mx + mn;
    float d = mx - mn;
    float h = 0.0f;
    float s = 0.0f;
    if (d > 0.0f) {
        s = d / (sum <= 1.0f ? sum : 2.0f - sum);
        if (mx == r) {
            h = (g - b) / d;
        } else if (mx == g) {
            h = 2.0f + (b - r) / d;
        } else {
            h = 4.0f + (r - g) / d;
        }
        h = h / 6.0f;
        if (h < 0.0f) {
            h = h + 1.0f;
        }
        if (h >= 1.0f) {
            h = h - 1.0f;
        }
    }
    return CS_F3(h, 0.5f * sum, s);
}

// 1 at hue 0, falling to 0 between 1/6 and 1/3 of a turn, and back between 2/3 and 5/6.
CS_INLINE float cs_hue_ramp(float h) {
    float t = h - CS_FLOOR(h);
    return CS_MIN(CS_MAX(CS_ABS(t * 6.0f - 3.0f) - 1.0f, 0.0f), 1.0f);
}

CS_INLINE float3 cs_hls2rgb(float h, float l, float s) {
    float c = (1.0f - CS_ABS(2.0f * l - 1.0f)) * s;
    return CS_F3(l + c * (cs_hue_ramp(h) - 0.5f),
                 l + c * (cs_hue_ramp(h + 0.666666667f) - 0.5f),
                 l + c * (cs_hue_ramp(h + 0.333333333f) - 0.5f));
}

// ---- CIE XYZ (D65) to and from sRGB-encoded RGB ----

#define CS_XN 0.95047f
#define CS_YN 1.0000001f
#define CS_ZN 1.08883f
#define CS_INV_XN 1.05211106f
#define CS_INV_YN 0.9999999f
#define CS_INV_ZN 0.918417016f

CS_INLINE float3 cs_rgb2xyz(float r, float g, float b) {
    r = cs_srgb_decode(r);
    g = cs_srgb_decode(g);
    b = cs_srgb_decode(b);
    return CS_F3(0.4124564f * r + 0.3575761f * g + 0.1804375f * b,
                 0.2126729f * r + 0.7151522f * g + 0.0721750f * b,
                 0.0193339f * r + 0.1191920f * g + 0.9503041f * b);
}

CS_INLINE float3 cs_xyz2rgb(float x, float y, float z) {
    return CS_F3(cs_srgb_encode(3.24045484f * x - 1.53713885f * y - 0.498531547f * z),
                 cs_srgb_encode(-0.96926639f * x + 1.87601093f * y + 0.0415560823f * z),
                 cs_srgb_encode(0.0556434196f * x - 0.204025854f * y + 1.05722516f * z));
}

// ---- CIE L*a*b* and L*u*v* (D65): L 0-100 ----

#define CS_LAB_EPS 0.00885645168f    // 216/24389
#define CS_LAB_KAPPA 903.296296f     // 24389/27
#define CS_LAB_DELTA 0.206896552f    // 6/29, the cube root of CS_LAB_EPS
#define CS_UN 0.197839809f           // u', v' of the white point
#define CS_VN 0.468336313f

CS_INLINE float cs_lab_f(float t) {
    return t > CS_LAB_EPS ? CS_CBRT(t) : (CS_LAB_KAPPA * t + 16.0f) / 116.0f;
}

// L* from Y/Yn and f(Y/Yn). Below the knee 116 f - 16 is kappa t, written that way so that
// black is exactly 0.
CS_INLINE float cs_lab_l(float t, float f) {
    return t > CS_LAB_EPS ? 116.0f * f - 16.0f : CS_LAB_KAPPA * t;
}

// The inverse of cs_lab_f. `linear` is 116 f - 16 worked out without the cancellation.
CS_INLINE float cs_lab_finv(float f, float linear) {
    return f > CS_LAB_DELTA ? f * f * f : linear / CS_LAB_KAPPA;
}

CS_INLINE float3 cs_rgb2lab(float r, float g, float b) {
    float3 xyz = cs_rgb2xyz(r, g, b);
    float yr = xyz.y * CS_INV_YN;
    float fx = cs_lab_f(xyz.x * CS_INV_XN);
    float fy = cs_lab_f(yr);
    float fz = cs_lab_f(xyz.z * CS_INV_ZN);
    return CS_F3(cs_lab_l(yr, fy), 500.0f * (fx - fy), 200.0f * (fy - fz));
}

CS_INLINE float3 cs_lab2rgb(float l, float a, float b) {
    float fy = (l + 16.0f) / 116.0f;
    float fx = fy + a / 500.0f;
    float fz = fy - b / 200.0f;
    return cs_xyz2rgb(cs_lab_finv(fx, l + 0.232f * a) * CS_XN,
                      cs_lab_finv(fy, l) * CS_YN,
                      cs_lab_finv(fz, l - 0.58f * b) * CS_ZN);
}

CS_INLINE float3 cs_rgb2luv(float r, float g, float b) {
    float3 xyz = cs_rgb2xyz(r, g, b);
    float yr = xyz.y * CS_INV_YN;
    float l = cs_lab_l(yr, cs_lab_f(yr));
    float d = xyz.x + 15.0f * xyz.y + 3.0f * xyz.z;
    float u = 0.0f;
    float v = 0.0f;
    if (d > 0.0f) {
        u = 13.0f * l * (4.0f * xyz.x / d - CS_UN);
        v = 13.0f * l * (9.0f * xyz.y / d - CS_VN);
    }
    return CS_F3(l, u, v);
}

CS_INLINE float3 cs_luv2rgb(float l, float u, float v) {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    if (l > 0.0f) {
        float up = u / (13.0f * l) + CS_UN;
        float vp = v / (13.0f * l) + CS_VN;
        y = cs_lab_finv((l + 16.0f) / 116.0f, l) * CS_YN;
        if (vp != 0.0f) {
            x = y * 9.0f * up / (4.0f * vp);
            z = y * (12.0f - 3.0f * up - 20.0f * vp) / (4.0f * vp);
        }
    }
    return cs_xyz2rgb(x, y, z);
}

// ---- YCrCb: BT.601 luma and full-range chroma centred on 0.5 (JFIF), in the order Y, Cr, Cb ----

CS_INLINE float3 cs_rgb2ycrcb(float r, float g, float b) {
    float y = 0.299f * r + 0.587f * g + 0.114f * b;
    return CS_F3(y, (r - y) * 0.713266762f + 0.5f, (b - y) * 0.564334086f + 0.5f);
}

CS_INLINE float3 cs_ycrcb2rgb(float y, float cr, float cb) {
    cr = cr - 0.5f;
    cb = cb - 0.5f;
    return CS_F3(y + 1.402f * cr, y - 0.714136286f * cr - 0.344136286f * cb, y + 1.772f * cb);
}
