#include "kernel.hpp" // note: unbalanced round brackets () are not allowed and string literals can't be arbitrarily long, so periodically interrupt with )+R(
string opencl_c_container() { return R( // ########################## begin of OpenCL C code ####################################################################

kernel void add_kernel(global float* A, global float* B, global float* C) { // equivalent to "for(uint n=0u; n<N; n++) {", but executed in parallel
	const uint n = get_global_id(0);
	C[n] = A[n]+B[n];
}

kernel void mul_met_kernel 
(
	global float* A, 
	global float* B, 
	global float* C, 
	const uint n_row_a,   
	const uint n_col_a, 
	const uint n_col_b
)
{
	const uint gid = get_global_id(0);

	const uint row = gid / n_col_b;
	const uint col = gid % n_col_b;
	
	if (row < n_row_a && col < n_col_b)
	{
		float sum = 0.0f;
		for (uint k = 0; k < n_col_a; k++)
		{
			sum += A[row * n_col_a + k] * B[k * n_col_b + col];
		}
		C[row * n_col_b + col] = sum;
	}
}



);} // ############################################################### end of OpenCL C code #####################################################################