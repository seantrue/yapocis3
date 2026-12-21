<%! from yapocis.lib.convolve_kernels import float_literal %>\
<%include file="constants.mako"/>
<%include file="helpers.mako"/>

/* Separable convolution kernels for OpenCL, with kernel names and constants determined at compile time */
% for name, conv in convs:
<% margin = len(conv)//2 %>
extern "C" __kernel
void ${name}(int vertical, int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    if (!vertical && ((size_t)(${margin}*height) < i) && (i < (n-${margin}*height))){
       // Horizontal convolution
  	%for j in range(len(conv)):
		sum = sum + a[i+(${j-margin}*height)] * ${conv[j] | float_literal};
	%endfor
    }
    if (vertical && (${margin} < i) && (i < (n-${margin}))) {
       // Vertical convolution
  	%for j in range(len(conv)):
		sum = sum + a[i+(${j-margin})] * ${conv[j] | float_literal};
	%endfor
    }
    ret[i] = sum;
    return;
}
extern "C" __kernel
void ${name}_h(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    int x = X(i);
    int y = Y(i);
    // Horizontal convolution
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= ${margin}) && (x<height-${margin}) && (y >= ${margin}) && (y < width-${margin});
    //int inside = (((size_t)(${margin}*height) < i) && (i < (n-${margin}*height)));
  	%for j in range(len(conv)):
    sum += inside ? a[i+(${j-margin}*height)] * ${conv[j] | float_literal} : 0.0f;
	%endfor
    ret[i] = sum;
    return;
}
extern "C" __kernel
void ${name}_v(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    int x = X(i);
    int y = Y(i);
    // Vertical convolution
    float sum = 0.0f;
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= ${margin}) && (x<height-${margin}) && (y >= ${margin}) && (y < width-${margin});
    //int inside = (${margin} < i) && (i < (n-${margin}));
  	%for j in range(len(conv)):
    sum +=  inside ?  a[i+(${j-margin})] * ${conv[j] | float_literal} : 0.0f;
	%endfor

    ret[i] = sum;
    return;
}
% endfor