<%! from yapocis.lib.convolve_kernels import float_literal %>\
/* Multiple one-dimensional convolutions given names and kernels at compile time */

% for name, conv in convs:
<% left = len(conv)//2 %>
__kernel
void ${name}(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-${left};
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > ${left}) &&  (i < right)) {
	%for j in range(len(conv)):
       sum = sum + a[i+(${j-left})] * ${conv[j] | float_literal};
    %endfor
    }
    ret[i] = sum;
    return;
}
% endfor