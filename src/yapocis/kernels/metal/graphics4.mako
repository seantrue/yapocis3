<%! from yapocis.lib import kernel_tiling %>
// Metal kernels for operating on HxWx4 arrays

<%include file="constants.mako" />
#define DXDY2
<%include file="helpers.mako" />

#define ONES ONE4
#define ZEROS ZERO4

<%block filter="kernel_tiling.tiled_metal">
kernel void lines(constant int &width [[ buffer(0) ]],
                  constant int &height [[ buffer(1) ]],
                  device float4 *a [[ buffer(2) ]],
                  constant int &nelements [[ buffer(3) ]],
                  const device float2 *coords [[ buffer(4) ]],
                  const device float *rdist [[ buffer(5) ]],
                  const device float *aa_widths [[ buffer(6) ]],
                  const device float4 *colors [[ buffer(7) ]],
                  uint i [[ thread_position_in_grid ]]) {
  int x = X(i);
  int y = Y(i);
  float4 color = a[i];

  float2 point = float2((float)x, (float)y);
  for (int ielement = 0; ielement < nelements; ielement++) {
    float threshold = ((*rdist++ * .5f) + .5f);
    float aa_width = *aa_widths++;
    float threshold2 = threshold * threshold;
    float2 linestart = *coords++;
    float2 lineend = *coords++;
    float4 rgba = *colors++;
    float reach = threshold + fmax(aa_width, 0.0f) + 1.0f;
    // A pixel outside the line's bounding box, widened by the half width, the antialiased
    // edge and a pixel's margin (for rounding below), can't be drawn: skip the line.
    if (point.x < fmin(linestart.x, lineend.x) - reach || point.x > fmax(linestart.x, lineend.x) + reach ||
        point.y < fmin(linestart.y, lineend.y) - reach || point.y > fmax(linestart.y, lineend.y) + reach) continue;
    float linemag2 = dxdy2(lineend, linestart);
    float2 delta = lineend - linestart;
    float2 u2 = (point - linestart) * (delta);
    // A zero-length line is a dot at its start (as numbax draws it); 0/0 would skip it
    float u = linemag2 > 0.0f ? (u2.x + u2.y) / linemag2 : 0.0f;
    float2 intersection = linestart + (u * delta);
    float dist2 = dxdy2(point,intersection);

    if (u >= 0.0f && u <= 1.0f) {
      if (aa_width > 0.0f) {
        // Anti-aliased edge using smoothstep
        float dist = sqrt(dist2);
        float edge_outer = threshold + aa_width;
        float edge_inner = threshold - aa_width;
        float t = smoothstep(edge_outer, edge_inner, dist);
        // Porter-Duff "over" compositing with edge blending
        float effective_alpha = t * rgba.w;
        float3 rgb = rgba.xyz * effective_alpha + color.xyz * (1.0f - effective_alpha);
        float alpha_out = effective_alpha + color.w * (1.0f - effective_alpha);
        color = float4(rgb, alpha_out);
      } else {
        // Hard edge (original behavior, fast path)
        // Hard edge - Porter-Duff "over" compositing
        bool inside = (dist2 < threshold2);
        if (inside) {
          float3 rgb = rgba.xyz * rgba.w + color.xyz * (1.0f - rgba.w);
          float alpha_out = rgba.w + color.w * (1.0f - rgba.w);
          color = float4(rgb, alpha_out);
        }
      }
    }
  }
  a[i] = color;
}
</%block>

<%block filter="kernel_tiling.tiled_metal">
kernel void rects(constant int &width [[ buffer(0) ]],
                  constant int &height [[ buffer(1) ]],
                  device float4 *a [[ buffer(2) ]],
                  constant int &nelements [[ buffer(3) ]],
                  const device float4 *coords [[ buffer(4) ]],
                  const device float *aa_widths [[ buffer(5) ]],
                  const device float4 *colors [[ buffer(6) ]],
                  uint i [[ thread_position_in_grid ]]) {
  float4 pixel = a[i];
  int x = X(i);
  int y = Y(i);

  for (int ielement = 0; ielement < nelements; ielement++) {
    float4 region = *coords++;
    float aa_width = *aa_widths++;
    float4 rgba = *colors++;

    float l = min(region.x, region.z);
    float b = min(region.y, region.w);
    float r = max(region.x, region.z);
    float t = max(region.y, region.w);

    bool inside = (l <= x && x <= r && b <= y && y <= t);

    if (aa_width > 0.0f && inside) {
      // Anti-aliased edges using distance to nearest edge
      float dist_l = float(x) - l;
      float dist_r = r - float(x);
      float dist_b = float(y) - b;
      float dist_t = t - float(y);
      float edge_dist = min(min(dist_l, dist_r), min(dist_b, dist_t));

      float blend_t = smoothstep(0.0f, aa_width, edge_dist);
      // Porter-Duff "over" compositing with edge blending
      float effective_alpha = blend_t * rgba.w;
      float3 rgb = rgba.xyz * effective_alpha + pixel.xyz * (1.0f - effective_alpha);
      float alpha_out = effective_alpha + pixel.w * (1.0f - effective_alpha);
      pixel = float4(rgb, alpha_out);
    } else if (inside) {
      // Hard edge (original behavior, fast path)
      // Hard edge - Porter-Duff "over" compositing
      float3 rgb = rgba.xyz * rgba.w + pixel.xyz * (1.0f - rgba.w);
      float alpha_out = rgba.w + pixel.w * (1.0f - rgba.w);
      pixel = float4(rgb, alpha_out);
    }
  }
  a[i] = pixel;
}
</%block>

<%block filter="kernel_tiling.tiled_metal">
kernel void circles(constant int &width [[ buffer(0) ]],
                    constant int &height [[ buffer(1) ]],
                    device float4 *a [[ buffer(2) ]],
                    constant int &nelements [[ buffer(3) ]],
                    const device float *coords [[ buffer(4) ]],
                    const device float *aa_widths [[ buffer(5) ]],
                    const device float4 *colors [[ buffer(6) ]],
                    uint i [[ thread_position_in_grid ]]) {
  float4 pixel = a[i];
  int x = X(i);
  int y = Y(i);

  float2 point = float2((float)x, (float)y);
  for (int ielement = 0; ielement < nelements; ielement++) {
    float cx = *coords++;
    float cy = *coords++;
    float radius = *coords++;
    float aa_width = *aa_widths++;
    float4 rgba = *colors++;
    float2 center = float2(cx, cy);
    float dist = sqrt(dxdy2(center, point));

    if (aa_width > 0.0f) {
      // Anti-aliased edge using smoothstep
      float edge_outer = radius + aa_width;
      float edge_inner = radius - aa_width;
      float t = smoothstep(edge_outer, edge_inner, dist);
      // Porter-Duff "over" compositing with edge blending
      float effective_alpha = t * rgba.w;
      float3 rgb = rgba.xyz * effective_alpha + pixel.xyz * (1.0f - effective_alpha);
      float alpha_out = effective_alpha + pixel.w * (1.0f - effective_alpha);
      pixel = float4(rgb, alpha_out);
    } else {
      // Hard edge - Porter-Duff "over" compositing
      bool inside = (dist <= radius);
      if (inside) {
        float3 rgb = rgba.xyz * rgba.w + pixel.xyz * (1.0f - rgba.w);
        float alpha_out = rgba.w + pixel.w * (1.0f - rgba.w);
        pixel = float4(rgb, alpha_out);
      }
    }
  }
  a[i] = pixel;
}
</%block>

#define signex(p1, p2, p3) ((p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y))

// Triangle fill rule. A pixel exactly on an edge shared by two triangles belongs to
// only one of them, so translucent fills are not blended twice along the seam.
// tri_edge is exactly antisymmetric in (a, b): it is computed with the endpoints in a
// canonical order, so the two triangles get exactly opposite values on a shared edge.
static inline float tri_edge(float ax, float ay, float bx, float by, float px, float py) {
  bool swap = (bx < ax) || (bx == ax && by < ay);
  float sx = swap ? bx : ax, sy = swap ? by : ay;
  float ex = swap ? ax : bx, ey = swap ? ay : by;
  float v = (ex - sx) * (py - sy) - (ey - sy) * (px - sx);
  return swap ? -v : v;
}

// With both triangles wound the same way, a shared edge runs in opposite directions,
// and exactly one direction owns pixels lying on it
static inline bool tri_owns(float dx, float dy) {
  return dy > 0.0f || (dy == 0.0f && dx > 0.0f);
}

static inline bool tri_inside(float px, float py, float x1, float y1, float x2, float y2,
                    float x3, float y3) {
  float area = tri_edge(x1, y1, x2, y2, x3, y3);
  if (area == 0.0f) return false;
  float s = area > 0.0f ? 1.0f : -1.0f;  // normalise the winding
  float e1 = s * tri_edge(x1, y1, x2, y2, px, py);
  float e2 = s * tri_edge(x2, y2, x3, y3, px, py);
  float e3 = s * tri_edge(x3, y3, x1, y1, px, py);
  return (e1 > 0.0f || (e1 == 0.0f && tri_owns(s * (x2 - x1), s * (y2 - y1)))) &&
         (e2 > 0.0f || (e2 == 0.0f && tri_owns(s * (x3 - x2), s * (y3 - y2)))) &&
         (e3 > 0.0f || (e3 == 0.0f && tri_owns(s * (x1 - x3), s * (y1 - y3))));
}

// Helper function to compute distance from point to line segment
static inline float dist_to_segment(float2 p, float2 a, float2 b) {
  float2 pa = p - a;
  float2 ba = b - a;
  float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0f, 1.0f);
  return length(pa - h * ba);
}

<%block filter="kernel_tiling.tiled_metal">
kernel void triangles(constant int &width [[ buffer(0) ]],
                      constant int &height [[ buffer(1) ]],
                      device float4 *a [[ buffer(2) ]],
                      constant int &nelements [[ buffer(3) ]],
                      const device float2 *coords [[ buffer(4) ]],
                      const device float *aa_widths [[ buffer(5) ]],
                      const device float4 *colors [[ buffer(6) ]],
                      uint i [[ thread_position_in_grid ]]) {
  float4 pixel = a[i];
  int x = X(i);
  int y = Y(i);
  float2 point = float2((float)x, (float)y);
  for (int ielement = 0; ielement < nelements; ielement++) {
    float2 v1 = *coords++;
    float2 v2 = *coords++;
    float2 v3 = *coords++;
    float aa_width = *aa_widths++;
    float4 rgba = *colors++;
    // A zero-area (collinear) triangle covers no pixels: the sign test below would
    // otherwise draw the whole line through its corners, across the image.
    if (signex(v1, v2, v3) == 0.0f) continue;
    // A pixel outside the triangle's bounding box, widened by a pixel's margin (for
    // rounding below), can't be drawn: skip the triangle.
    if (point.x < fmin(fmin(v1.x, v2.x), v3.x) - 1.0f || point.x > fmax(fmax(v1.x, v2.x), v3.x) + 1.0f ||
        point.y < fmin(fmin(v1.y, v2.y), v3.y) - 1.0f || point.y > fmax(fmax(v1.y, v2.y), v3.y) + 1.0f) continue;

    float d1 = signex(point, v1, v2);
    float d2 = signex(point, v2, v3);
    float d3 = signex(point, v3, v1);
    bool has_neg = (d1 < 0) || (d2 < 0) || (d3 < 0);
    bool has_pos = (d1 > 0) || (d2 > 0) || (d3 > 0);
    bool inside = !(has_neg && has_pos);

    if (aa_width > 0.0f && inside) {
      // Anti-aliased edges using distance to nearest edge
      float dist1 = dist_to_segment(point, v1, v2);
      float dist2 = dist_to_segment(point, v2, v3);
      float dist3 = dist_to_segment(point, v3, v1);
      float edge_dist = min(min(dist1, dist2), dist3);

      float blend_t = smoothstep(0.0f, aa_width, edge_dist);
      // Porter-Duff "over" compositing with edge blending
      float effective_alpha = blend_t * rgba.w;
      float3 rgb = rgba.xyz * effective_alpha + pixel.xyz * (1.0f - effective_alpha);
      float alpha_out = effective_alpha + pixel.w * (1.0f - effective_alpha);
      pixel = float4(rgb, alpha_out);
    } else if (inside) {
      // Hard edge (original behavior, fast path)
      // Hard edge - Porter-Duff "over" compositing
      float3 rgb = rgba.xyz * rgba.w + pixel.xyz * (1.0f - rgba.w);
      float alpha_out = rgba.w + pixel.w * (1.0f - rgba.w);
      pixel = float4(rgb, alpha_out);
    }
  }
  a[i] = pixel;
}
</%block>

// mesh_triangles: triangles with a top-left fill rule, for meshes (a triangulated
// polygon). A pixel exactly on an edge shared by two triangles belongs to only one
// of them, so translucent fills are not blended twice along the seams. Unlike
// triangles, pixels on a triangle's non-owning edges are not drawn.
<%block filter="kernel_tiling.tiled_metal">
kernel void mesh_triangles(constant int &width [[ buffer(0) ]],
                      constant int &height [[ buffer(1) ]],
                      device float4 *a [[ buffer(2) ]],
                      constant int &nelements [[ buffer(3) ]],
                      const device float2 *coords [[ buffer(4) ]],
                      const device float *aa_widths [[ buffer(5) ]],
                      const device float4 *colors [[ buffer(6) ]],
                      uint i [[ thread_position_in_grid ]]) {
  float4 pixel = a[i];
  int x = X(i);
  int y = Y(i);
  float2 point = float2((float)x, (float)y);
  for (int ielement = 0; ielement < nelements; ielement++) {
    float2 v1 = *coords++;
    float2 v2 = *coords++;
    float2 v3 = *coords++;
    float aa_width = *aa_widths++;
    float4 rgba = *colors++;
    // A pixel outside the triangle's bounding box, widened by a pixel's margin (for
    // rounding below), can't be drawn: skip the triangle.
    if (point.x < fmin(fmin(v1.x, v2.x), v3.x) - 1.0f || point.x > fmax(fmax(v1.x, v2.x), v3.x) + 1.0f ||
        point.y < fmin(fmin(v1.y, v2.y), v3.y) - 1.0f || point.y > fmax(fmax(v1.y, v2.y), v3.y) + 1.0f) continue;

    bool inside = tri_inside(point.x, point.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y);

    if (aa_width > 0.0f && inside) {
      // Anti-aliased edges using distance to nearest edge
      float dist1 = dist_to_segment(point, v1, v2);
      float dist2 = dist_to_segment(point, v2, v3);
      float dist3 = dist_to_segment(point, v3, v1);
      float edge_dist = min(min(dist1, dist2), dist3);

      float blend_t = smoothstep(0.0f, aa_width, edge_dist);
      // Porter-Duff "over" compositing with edge blending
      float effective_alpha = blend_t * rgba.w;
      float3 rgb = rgba.xyz * effective_alpha + pixel.xyz * (1.0f - effective_alpha);
      float alpha_out = effective_alpha + pixel.w * (1.0f - effective_alpha);
      pixel = float4(rgb, alpha_out);
    } else if (inside) {
      // Hard edge (original behavior, fast path)
      // Hard edge - Porter-Duff "over" compositing
      float3 rgb = rgba.xyz * rgba.w + pixel.xyz * (1.0f - rgba.w);
      float alpha_out = rgba.w + pixel.w * (1.0f - rgba.w);
      pixel = float4(rgb, alpha_out);
    }
  }
  a[i] = pixel;
}
</%block>

// (x-h)^2/a^2 + (y-k)^2/b^2 <= 1
<%block filter="kernel_tiling.tiled_metal">
kernel void ellipses(constant int &width [[ buffer(0) ]],
                     constant int &height [[ buffer(1) ]],
                     device float4 *a [[ buffer(2) ]],
                     constant int &nelements [[ buffer(3) ]],
                     const device float4 *coords [[ buffer(4) ]],
                     const device float *aa_widths [[ buffer(5) ]],
                     const device float4 *colors [[ buffer(6) ]],
                     uint i [[ thread_position_in_grid ]]) {
  float4 pixel = a[i];
  int x = X(i);
  int y = Y(i);
  float2 point = float2((float)x, (float)y);
  for (int ielement = 0; ielement < nelements; ielement++) {
    float4 center_axes = *coords++;
    float aa_width = *aa_widths++;
    float4 rgba = *colors++;

    float2 center = float2(center_axes.x,center_axes.y);
    float2 axes = float2(center_axes.z,center_axes.w);
    float2 delta = (point - center) / axes;
    float d = length(delta);

    if (aa_width > 0.0f) {
      // Anti-aliased edge using smoothstep
      // d < 1: inside, d = 1: on boundary, d > 1: outside
      float avg_radius = (axes.x + axes.y) * 0.5f;
      float dist_to_edge = (d - 1.0f) * avg_radius;
      float edge_outer = aa_width;
      float edge_inner = -aa_width;
      float t = smoothstep(edge_outer, edge_inner, dist_to_edge);
      // Porter-Duff "over" compositing with edge blending
      float effective_alpha = t * rgba.w;
      float3 rgb = rgba.xyz * effective_alpha + pixel.xyz * (1.0f - effective_alpha);
      float alpha_out = effective_alpha + pixel.w * (1.0f - effective_alpha);
      pixel = float4(rgb, alpha_out);
    } else {
      // Hard edge - Porter-Duff "over" compositing
      bool inside = (d <= 1.0f);
      if (inside) {
        float3 rgb = rgba.xyz * rgba.w + pixel.xyz * (1.0f - rgba.w);
        float alpha_out = rgba.w + pixel.w * (1.0f - rgba.w);
        pixel = float4(rgb, alpha_out);
      }
    }
  }
  a[i] = pixel;
}
</%block>

kernel void composite(constant int &width [[ buffer(0) ]],
                      constant int &height [[ buffer(1) ]],
                      device float4 *a [[ buffer(2) ]],
                      constant int &nelements [[ buffer(3) ]],
                      const device int4 *coords [[ buffer(4) ]],
                      const device float4 *pixels [[ buffer(5) ]],
                      const device int *ipixels [[ buffer(6) ]],
                      constant int &npixels [[ buffer(7) ]],
                      uint i [[ thread_position_in_grid ]]) {
  float4 pixel = a[i];
  int x = X(i);
  int y = Y(i);

  int2 xy = int2(x,y);
  for (int ielement = 0; ielement < nelements; ielement++) {
    int4 coord = *coords++;
    int ipixel = *ipixels++;

    int2 lb = coord.yx;  // Swap for column-major, matching OCL's coord.s10
    int2 yt = lb + coord.wz;  // Swap dimensions, matching OCL's coord.s32
    int outside = ANYISLESS(xy,lb) + ANYISGTE(xy,yt);
    int2 source_location = xy - lb;
    // Blocks raveled row-major: offset = row*width + col = x*width + y (canvas x=rows, y=cols)
    int source_offset = (source_location.x * coord.z) + source_location.y;
    int ipixel_source = ipixel + source_offset;
    int inside = !outside && 0 <= ipixel_source && ipixel_source < npixels;

    if (inside) {
      float4 rgba = pixels[ipixel_source];
      // Porter-Duff "over" compositing
      float3 rgb = rgba.xyz * rgba.w + pixel.xyz * (1.0f - rgba.w);
      float alpha_out = rgba.w + pixel.w * (1.0f - rgba.w);
      pixel = float4(rgb, alpha_out);
    }
  }
  a[i] = pixel;
}

// stamps: coverage masks from an atlas (cells x rows x cols, row-major, 0..1; cells square
// or not: a texel is square in the picture, size / cols pixels), each turned,
// scaled and placed at a sub-pixel centre, sampled bilinearly, painted in its colour (opacity
// in w). coords: 7 floats a stamp (p0, p1, a00, a01, a10, a11, cell).
<%block filter="kernel_tiling.tiled_metal">
kernel void stamps(constant int &width [[ buffer(0) ]],
                   constant int &height [[ buffer(1) ]],
                   device float4 *a [[ buffer(2) ]],
                   constant int &nelements [[ buffer(3) ]],
                   const device float *coords [[ buffer(4) ]],
                   const device float *atlas [[ buffer(5) ]],
                   constant int &cells [[ buffer(6) ]],
                   constant int &rows [[ buffer(7) ]],
                   constant int &cols [[ buffer(8) ]],
                   const device float4 *colors [[ buffer(9) ]],
                   uint i [[ thread_position_in_grid ]]) {
  float4 pixel = a[i];
  int x = X(i);
  int y = Y(i);
  // Atlas texel coordinates of a pixel: u = a00 * d0 + a01 * d1 + half_u (column),
  // v = a10 * d0 + a11 * d1 + half_v (row), d the pixel minus the stamp's centre, in the
  // kernel's axes (yapocis.lib.stamps.stamp_transforms computes the coefficients).
  float rows_f = (float)rows;
  float cols_f = (float)cols;
  float half_u = (cols_f - 1.0f) * 0.5f;
  float half_v = (rows_f - 1.0f) * 0.5f;
  for (int ielement = 0; ielement < nelements; ielement++) {
    float p0 = *coords++;
    float p1 = *coords++;
    float a00 = *coords++;
    float a01 = *coords++;
    float a10 = *coords++;
    float a11 = *coords++;
    float cell = *coords++;
    float4 rgba = *colors++;
    float d0 = (float)x - p0;
    float d1 = (float)y - p1;
    float u = a00 * d0 + a01 * d1 + half_u;
    float v = a10 * d0 + a11 * d1 + half_v;
    // beyond the cell and its one-texel ramp to 0, or not a number: the pixel is unchanged
    if (!(u > -1.0f && u < cols_f && v > -1.0f && v < rows_f)) continue;
    if (!(cell >= 0.0f && cell < (float)cells)) continue;
    int base = (int)cell * rows * cols;
    float u0 = floor(u);
    float v0 = floor(v);
    float fu = u - u0;
    float fv = v - v0;
    int iu = (int)u0;
    int iv = (int)v0;
    // bilinear, texels outside the cell 0
    float t00 = (iv >= 0 && iu >= 0) ? atlas[base + iv * cols + iu] : 0.0f;
    float t01 = (iv >= 0 && iu + 1 < cols) ? atlas[base + iv * cols + iu + 1] : 0.0f;
    float t10 = (iv + 1 < rows && iu >= 0) ? atlas[base + (iv + 1) * cols + iu] : 0.0f;
    float t11 = (iv + 1 < rows && iu + 1 < cols) ? atlas[base + (iv + 1) * cols + iu + 1] : 0.0f;
    float top = t00 * (1.0f - fu) + t01 * fu;
    float bottom = t10 * (1.0f - fu) + t11 * fu;
    float coverage = top * (1.0f - fv) + bottom * fv;
    // Porter-Duff "over" with the stamp's colour at coverage x its opacity
    float alpha = coverage * rgba.w;
    pixel.x = rgba.x * alpha + pixel.x * (1.0f - alpha);
    pixel.y = rgba.y * alpha + pixel.y * (1.0f - alpha);
    pixel.z = rgba.z * alpha + pixel.z * (1.0f - alpha);
    pixel.w = alpha + pixel.w * (1.0f - alpha);
  }
  a[i] = pixel;
}
</%block>

// strips: atlas cells bent along paths (yapocis.lib.strips). Each stroke is a run of quads
// (24 floats each in quads); a pixel's texel coordinates come from the quad's first
// triangle's affine map, or past its diagonal the second's; the stroke's coverage is the
// largest of its quads' bilinear samples, laid "over" at its colour and opacity (w).
// coords: 3 floats a stroke (first quad, quads, cell).
<%block filter="kernel_tiling.tiled_metal">
kernel void strips(constant int &width [[ buffer(0) ]],
                   constant int &height [[ buffer(1) ]],
                   device float4 *a [[ buffer(2) ]],
                   constant int &nelements [[ buffer(3) ]],
                   const device float *coords [[ buffer(4) ]],
                   const device float *quads [[ buffer(5) ]],
                   const device float *atlas [[ buffer(6) ]],
                   constant int &cells [[ buffer(7) ]],
                   constant int &rows [[ buffer(8) ]],
                   constant int &cols [[ buffer(9) ]],
                   const device float4 *colors [[ buffer(10) ]],
                   uint i [[ thread_position_in_grid ]]) {
  float4 pixel = a[i];
  int x = X(i);
  int y = Y(i);
  float rows_f = (float)rows;
  float cols_f = (float)cols;
  float fx = (float)x;
  float fy = (float)y;
  for (int ielement = 0; ielement < nelements; ielement++) {
    float first = *coords++;
    float count = *coords++;
    float cell = *coords++;
    float4 rgba = *colors++;
    if (!(cell >= 0.0f && cell < (float)cells)) continue;
    int base = (int)cell * rows * cols;
    int q_end = (int)first + (int)count;
    float coverage = 0.0f;
    for (int q = (int)first; q < q_end; q++) {
      int o = q * 24;
      // the quad's box (its last four floats), in the kernel's axes
      if (fx < quads[o + 20] || fx > quads[o + 21] || fy < quads[o + 22] || fy > quads[o + 23])
        continue;
      float d0 = fx - quads[o];
      float d1 = fy - quads[o + 1];
      float u = quads[o + 2] * d0 + quads[o + 3] * d1 + quads[o + 6];
      float v = quads[o + 4] * d0 + quads[o + 5] * d1 + quads[o + 7];
      float u_lo = quads[o + 14];
      float u_hi = quads[o + 15];
      float v_lo = quads[o + 17];
      float v_hi = quads[o + 18];
      float s = (u - u_lo) * quads[o + 16] + (v - v_lo) * quads[o + 19];
      if (!(s <= 1.0f)) {
        u = quads[o + 8] * d0 + quads[o + 9] * d1 + quads[o + 12];
        v = quads[o + 10] * d0 + quads[o + 11] * d1 + quads[o + 13];
      }
      // within the quad (overlapping its neighbours by 0.001 texel) and the cell's ramp
      if (!(u >= u_lo - 0.001f && u <= u_hi + 0.001f && v >= v_lo && v <= v_hi)) continue;
      if (!(u > -1.0f && u < cols_f && v > -1.0f && v < rows_f)) continue;
      float u0 = floor(u);
      float v0 = floor(v);
      float fu = u - u0;
      float fv = v - v0;
      int iu = (int)u0;
      int iv = (int)v0;
      // bilinear, texels outside the cell 0
      float t00 = (iv >= 0 && iu >= 0) ? atlas[base + iv * cols + iu] : 0.0f;
      float t01 = (iv >= 0 && iu + 1 < cols) ? atlas[base + iv * cols + iu + 1] : 0.0f;
      float t10 = (iv + 1 < rows && iu >= 0) ? atlas[base + (iv + 1) * cols + iu] : 0.0f;
      float t11 = (iv + 1 < rows && iu + 1 < cols) ? atlas[base + (iv + 1) * cols + iu + 1] : 0.0f;
      float top = t00 * (1.0f - fu) + t01 * fu;
      float bottom = t10 * (1.0f - fu) + t11 * fu;
      float sample = top * (1.0f - fv) + bottom * fv;
      coverage = sample > coverage ? sample : coverage;
    }
    if (!(coverage > 0.0f)) continue;
    // Porter-Duff "over" with the stroke's colour at coverage x its opacity
    float alpha = coverage * rgba.w;
    pixel.x = rgba.x * alpha + pixel.x * (1.0f - alpha);
    pixel.y = rgba.y * alpha + pixel.y * (1.0f - alpha);
    pixel.z = rgba.z * alpha + pixel.z * (1.0f - alpha);
    pixel.w = alpha + pixel.w * (1.0f - alpha);
  }
  a[i] = pixel;
}
</%block>
