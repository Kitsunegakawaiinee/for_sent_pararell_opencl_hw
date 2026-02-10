#include "opencl.hpp"

#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <vector>
#include <random>

using namespace std;

vector<vector<float>>
random_matrix(size_t rows, size_t cols,
	float min_val = 0.0f,
	float max_val = 1.0f)
{
	std::random_device rd;          // non-deterministic seed
	std::mt19937 rng(rd());         // seed RNG
	std::uniform_real_distribution<float> dist(min_val, max_val);

	vector<vector<float>> M(rows, vector<float>(cols));

	for (size_t i = 0; i < rows; ++i)
		for (size_t j = 0; j < cols; ++j)
			M[i][j] = dist(rng);

	return M;
}

vector<vector<float>> transpose(const vector<vector<float>> B)
{
	size_t r = B.size();
	size_t c = B[0].size();
	vector<vector<float>> Bt(c, vector<float>(r));
	for (size_t i = 0; i < r; i++)
		for (size_t j = 0; j < c; j++)
			Bt[j][i] = B[i][j]; return Bt;
}

unique_ptr<Memory<float>> flatten_2d_float_to_memory(Device& device, const vector<vector<float>>& M)
{
	size_t total = 0;
	for (const auto& row : M)
		total += row.size();

	unique_ptr<Memory<float>> for_return 
		= make_unique<Memory<float>>(device, total);
	size_t idx = 0;
	for (const auto& row : M)
	{
		for (float v : row)
		{
			(*for_return)[idx++] = v;
		}
	}
	return for_return;
}

vector<vector<float>>
memory_to_2d_matrix(const Memory<float>& C,
	size_t rows,
	size_t cols)
{
	vector<vector<float>> out(rows, vector<float>(cols));

	size_t idx = 0;
	for (size_t i = 0; i < rows; ++i)
	{
		for (size_t j = 0; j < cols; ++j)
		{
			out[i][j] = C[idx++];
		}
	}

	return out;
}

//	for (const auto& row : M)
//		out.insert(out.end(), row.begin(), row.end());
//
//	return out;
//}

void validate_metrix_input
(
	const vector<vector<float>>& A,
	const vector<vector<float>>& B
)
{
	if (A.empty() || B.empty())
		throw invalid_argument("Empty matrix");

	if (A[0].size() != B.size())
		throw invalid_argument("Dimension mismatch");

	bool ok = std::all_of(A.begin(), A.end(),
		[&](const vector<float>& row)
		{
			return row.size() == A[0].size();
		});
	if (!ok) throw invalid_argument("Dimension mismatch");
}

#include <cmath>
using namespace std;

bool nearly_equal(float a, float b,
	float abs_eps = 1e-5f,
	float rel_eps = 1e-4f)
{
	float diff = fabs(a - b);
	if (diff <= abs_eps)
		return true;

	return diff <= rel_eps * std::max(fabs(a), fabs(b));
}

bool check_met_eq(const vector<vector<float>>& A,
	const vector<vector<float>>& B)
{
	if (A.size() != B.size())
		return false;
	if (A.empty())
		return true;
	for (size_t i = 0; i < A.size(); i++)
	{
		if (A[i].size() != B[i].size())
			return false;
	}

	//const float EPS = 1e-6f;
	for (size_t i = 0; i < A.size(); i++)
		for (size_t j = 0; j < A[i].size(); j++)
			//if (fabs(A[i][j] - B[i][j]) > EPS)
			if (!nearly_equal(A[i][j], B[i][j]))
				return false;

	return true;
}


void print_met(const vector<vector<float>>& M)
{
	for (const auto& row : M)
	{
		for (float x : row)
			cout << x << " ";
		cout << "\n";
	}
	cout << "----\n";
}

vector<vector<float>> matrix_mul
(
	const vector<vector<float>>& A,
	const vector<vector<float>>& B
)
{
	validate_metrix_input(A, B);
	

	size_t m = A.size();
	size_t n = A[0].size();
	size_t p = B[0].size();

	vector<vector<float>> C(m, vector<float>(p, 0.0f));
	vector<vector<float>> B_tran = transpose(B);

	for (size_t i = 0; i < m; i++)
		for (size_t j = 0; j < p; j++)
			for (size_t k = 0; k < n; k++)
				C[i][j] += A[i][k] * B_tran[j][k];

	return C;
}

vector<vector<float>> matrix_mul_in_par
(
	Device& device,
	const vector<vector<float>>& A,
	const vector<vector<float>>& B
)
{
	validate_metrix_input(A, B);
	unique_ptr<Memory<float>> A_mem_ptr = flatten_2d_float_to_memory(device, A);
	unique_ptr<Memory<float>> B_mem_ptr = flatten_2d_float_to_memory(device, B);
	Memory<float> C(device, A_mem_ptr->capacity());

	Kernel mul_met_kernel
	(
		device,
		A_mem_ptr->capacity(),
		"mul_met_kernel", 
		*A_mem_ptr, *B_mem_ptr, C,
		(uint)A.size(),
		(uint)A[0].size(),
		(uint)B[0].size()
	);

	A_mem_ptr->write_to_device();
	B_mem_ptr->write_to_device();
	
	mul_met_kernel.run();

	C.read_from_device();
	return memory_to_2d_matrix(C, A.size(), B[0].size());
}

#include <fstream>

int main() // test
{
	ofstream out("out.txt");
	try
	{
		Device device(select_device_with_most_flops());
		cout << "program started" << endl;
		using clock_t = std::chrono::high_resolution_clock;
		using ms = std::chrono::duration<double, std::milli>;

		for (int i = 3; i <= 1000; i++)
		{
			vector<vector<float>> A = random_matrix(i, i);
			vector<vector<float>> B = random_matrix(i, i);

			auto t1 = clock_t::now();
			vector<vector<float>> C_seq = matrix_mul(A, B);
			auto t2 = clock_t::now();

			auto t3 = clock_t::now();
			vector<vector<float>> C_par = matrix_mul_in_par(device, A, B);
			auto t4 = clock_t::now();

			double seq_time = ms(t2 - t1).count();
			double par_time = ms(t4 - t3).count();

			//printf(
			//	"mat %dx%d : seq = %8.3f ms | par = %8.3f ms | mat eq = %s | speedup = %6.2fx\n",
			//	i, i,
			//	seq_time,
			//	par_time,
			//	(check_met_eq(C_seq, C_par) ? "true" : "false"),
			//	seq_time / par_time
			//);
			out
				<< "mat " << i << "x" << i
				<< " : seq = " << seq_time << " ms"
				<< " | par = " << par_time << " ms"
				<< " | mat eq = " << (check_met_eq(C_seq, C_par) ? "true" : "false")
				<< " | speedup = " << (seq_time / par_time) << "x\n";
		}
	}
	catch (const std::exception& err)
	{
		cout << err.what();
		out.close();
	}
	catch (...)
	{
		cout << "unknow error" << endl;
		out.close();
	}
}

//int main() // test
//{
//	try
//	{
//		cout << "program started" << endl;
//		vector<vector<float>> A = {
//		{1, 2, 3},
//		{4, 5, 6},
//		{7, 8, 9}
//				};
//
//		vector<vector<float>> B = {
//		{1, 2},
//		{4, 5},
//		{7, 8}
//		};
//
//		vector<vector<float>> C_seq = matrix_mul(A, B);
//		vector<vector<float>> C_par = matrix_mul_in_par(A, B);
//		//print_met(C);
//		//cout << "test";
//		cout << "metrix eq check = " << (check_met_eq(C_seq, C_par) ? "true" : "false") << endl;
//		cin.get();
//	}
//	catch (const std::exception& err)
//	{
//		cout << err.what();
//	}
//	catch (...)
//	{
//		cout << "unknow error" << endl;
//	}
//}


//int main() 
//{
//	Device device(select_device_with_most_flops()); // compile OpenCL C code for the fastest available device
//
//	const uint N = 1024u; // size of vectors
//	Memory<float> A(device, N); // allocate memory on both host and device
//	Memory<float> B(device, N);
//	Memory<float> C(device, N);
//
//	Kernel add_kernel(device, N, "add_kernel", A, B, C); // kernel that runs on the device
//
//	for(uint n=0u; n<N; n++) {
//		A[n] = 3.0f; // initialize memory
//		B[n] = 2.0f;
//		C[n] = 1.0f;
//	}
//
//	print_info("Value before kernel execution: C[0] = "+to_string(C[0]));
//
//	A.write_to_device(); // copy data from host memory to device memory
//	B.write_to_device();
//	add_kernel.run(); // run add_kernel on the device
//	C.read_from_device(); // copy data from device memory to host memory
//
//		print_info("Value after kernel execution: C[0] = "+to_string(C[0]));
//
//		wait();
//		return 0;
//}