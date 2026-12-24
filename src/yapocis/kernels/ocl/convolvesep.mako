<%! from yapocis.lib.convolve_kernels import float_literal %>\
/* Separable convolution kernels for OpenCL, with kernel names and constants determined at compile time */
<%include file="helpers.mako"/>
% for name, conv in convs:
<% margin = len(conv)//2 %>
__kernel
void ${name}(int vertical, int width, int height, __global float* a, __global float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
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
__kernel
void ${name}_h(int width, int height, __global float* a, __global float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    float sum = 0.0f;
    int x = X(i);
    int y = Y(i);
    // Horizontal convolution
    int inside = (x >= ${margin}) && (x<width-${margin}) && (y >= ${margin}) && (y < height-${margin});
    //int inside = (((size_t)(${margin}*height) < i) && (i < (n-${margin}*height)));
  	%for j in range(len(conv)):
    sum += inside ? a[i+(${j-margin}*height)] * ${conv[j] | float_literal} : 0.0f;
	%endfor
    ret[i] = sum;
    return;
}
__kernel
void ${name}_v(int width, int height, __global float* a, __global float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    int x = X(i);
    int y = Y(i);
    // Vertical convolution
    float sum = 0.0f;
    int inside = (x >= ${margin}) && (x<width-${margin}) && (y >= ${margin}) && (y < height-${margin});
    //int inside = (${margin} < i) && (i < (n-${margin}));
  	%for j in range(len(conv)):
    sum +=  inside ?  a[i+(${j-margin})] * ${conv[j] | float_literal} : 0.0f;
	%endfor

    ret[i] = sum;
    return;
}
% endfor