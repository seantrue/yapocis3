<%include file="constants.mako"/>
<%include file="helpers.mako"/>

/* Perona-Malik filter */
/*

The Perona-Malik (PM) filter algorithm is a type of edge-preserving, nonlinear diffusion filter used for image
processing. It was introduced by Pietro Perona and Jitendra Malik in 1990 ("Scale-space and edge
detection using anisotropic diffusion", IEEE Trans. PAMI 12(7)).

The PM filter algorithm is designed to remove noise from an image while preserving its edges. The algorithm works by
diffusing the image over time, with the diffusion process being regulated by a diffusion coefficient that varies
depending on the image gradient. In regions where the gradient is high, such as edges and boundaries, the diffusion
coefficient is small, which limits the amount of diffusion and preserves the edges. In regions where the gradient is
low, such as smooth, homogeneous regions, the diffusion coefficient is large, which allows more diffusion
and helps to reduce noise.

The PM filter algorithm is governed by the following partial differential equation:

∂I/∂t = div(c(x,y,t)∇I)

where I is the image, t is time, div is the divergence operator, ∇ is the gradient operator,
and c(x,y,t) is the diffusion coefficient at position (x,y) and time t. The diffusion coefficient c(x,y,t) is a function
 of the gradient magnitude of the image and a parameter that controls the strength of the diffusion.

The PM filter algorithm is applied iteratively over the image until the desired level of noise reduction is achieved.
The output of the algorithm is a smoothed image that preserves the edges of the original image.

Explanation by chatGPT 2023-02-15

*/

/* Perona-Malik filter for 1,2,3,4 channel images*/
/* A three-plane pixel occupies four floats in the buffer, as OpenCL's and Metal's float3 does
   (CUDA's own float3 is twelve bytes). The fourth float is neither read nor written. */
#define LOAD3(p) make_float3((p).x, (p).y, (p).z)

%for planes in ["",2,3,4]:
<%
    pixel = "float4" if planes == 3 else "FLOAT%s" % planes
    load = "LOAD3" if planes == 3 else ""
%>
extern "C" __kernel
void filterImage${planes}(int width, int height, ${pixel} *input, float scale, float step_size, ${pixel} *output)
{
    size_t i = get_global_id(0);
    if (i >= (size_t)width * height) return;
    int x = X(i);
    int y = Y(i);
    FLOAT${planes} CF;
    FLOAT${planes} central = ${load}(input[i]);
%if planes:
    FLOAT${planes} invscale = make_float${planes}_broadcast(1.0f/scale);
%else:
    FLOAT invscale = 1.0f/scale;
%endif
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    if ((0<x) && (x<(height-1)) && ((0<y) && (y<(width-1)))) {
      FLOAT${planes} n = ${load}(input[i+1]);
      FLOAT${planes} s = ${load}(input[i-1]);
      FLOAT${planes} e = ${load}(input[i-height]);
      FLOAT${planes} w = ${load}(input[i+height]);
      FLOAT${planes} di = n-central;
      CF = di*invscale;
      CF = ONE${planes}/(ONE${planes} + (CF * CF));
      FLOAT${planes} accumulator = di * CF;
      di = s-central;
      CF = (di*invscale);
      CF = ONE${planes}/(ONE${planes} + (CF * CF));
      accumulator += di * CF;
      di = e-central;
      CF = (di*invscale);
      CF = ONE${planes}/(ONE${planes} + (CF * CF));
      accumulator += di * CF;
      di = w-central;
      CF = (di*invscale);
      CF = ONE${planes}/(ONE${planes} + (CF * CF));
      accumulator += di * CF;
      accumulator *= step_size;
      central += accumulator;
    }
%if planes == 3:
    output[i].x = central.x;
    output[i].y = central.y;
    output[i].z = central.z;
%else:
    output[i] = central;
%endif
    barrier(CLK_GLOBAL_MEM_FENCE);
}
%endfor