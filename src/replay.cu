// The port one policy step at a time from the source environment's own states (reference/record_policy.py):
//   build/replay episodes.bin replayed.bin
// Writes, for every step and world, where the port gets to from the recorded state under the recorded action. Or
//   build/replay episodes.bin played.bin policy.bin
//   build/replay episodes.bin played.bin -     plays the recorded actions from the recorded starts; and with a policy.bin
// plays the policy (tools/export_policy.py --raw policy.bin) in the port from the recorded starts, worlds and parameters.
#include "net.cuh"
#include "thread_world.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

static void check(cudaError_t e)
{
	if (e != cudaSuccess)
		std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), std::exit(1);
}
__global__ void commandKernel(int n, const WorldState* s, const float* a, Command* c)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w < n)
		c[w] = command(s[w].q, a + w * kActions);
}
int main(int argc, char** argv)
{
	int head[2];
	std::ifstream in(argc > 2 ? argv[1] : "", std::ios::binary);
	if (!in.read(reinterpret_cast<char*>(head), sizeof(head)))
		return std::fprintf(stderr, "usage: replay episodes.bin replayed.bin\n"), 1;
	const int n = head[0], steps = head[1];
	std::vector<WorldParams> params(n);
	std::vector<float> fixed(n * 14), state(size_t(steps + 1) * n * 37), action(size_t(steps) * n * kActions);
	auto read = [&](auto& v) { in.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(v[0])); };
	read(params), read(fixed), read(state), read(action);
	if (!in)
		return std::fprintf(stderr, "a short file\n"), 1;
	cudaStream_t stream;
	check(cudaStreamCreate(&stream));
	WorldState* s;
	WorldParams* p;
	Command* c;
	float* a;
	check(cudaMalloc(&s, n * sizeof(*s)));
	check(cudaMalloc(&p, n * sizeof(*p)));
	check(cudaMalloc(&c, n * sizeof(*c)));
	check(cudaMalloc(&a, n * kActions * 4));
	check(cudaMemcpy(p, params.data(), n * sizeof(*p), cudaMemcpyHostToDevice));
	ThreadWorld world(n, 20, stream);
	if (const char* sweeps = std::getenv("SWEEPS"))
		world.sweep({std::atoi(sweeps)});  // (Gauss-Seidel sweeps instead of Newton's method)
	std::vector<WorldState> host(n);
	std::ofstream out(argv[2], std::ios::binary);
	const bool whole = argc > 3, blind = whole && !std::strcmp(argv[3], "-");
	const float* net = whole && !blind ? loadNet(argv[3]) : nullptr;
	if (net)
		check(cudaMemset(a, 0, n * kActions * 4));
	for (int t = 0; t < steps; ++t)
	{
		for (int w = 0; w < n && (!whole || !t); ++w)
		{
			std::memcpy(&host[w], &state[(size_t(t) * n + w) * 37], 37 * 4);
			std::memcpy(host[w].boardP, &fixed[w * 14], 14 * 4);
		}
		if (!whole || !t)
			check(cudaMemcpy(s, host.data(), n * sizeof(*s), cudaMemcpyHostToDevice));
		if (net)
			policyKernel<<<n / 64 + 1, 64, 0, stream>>>(n, s, net, a, a, kActions, 0);
		else
			check(cudaMemcpy(a, &action[size_t(t) * n * kActions], n * kActions * 4, cudaMemcpyHostToDevice));
		commandKernel<<<n / 64 + 1, 64, 0, stream>>>(n, s, a, c);
		world.advance(s, p, c, kTicks);
		check(cudaStreamSynchronize(stream));
		check(cudaMemcpy(host.data(), s, n * sizeof(*s), cudaMemcpyDeviceToHost));
		for (int w = 0; w < n; ++w)
			out.write(reinterpret_cast<char*>(&host[w]), 37 * 4);
	}
	return 0;
}
