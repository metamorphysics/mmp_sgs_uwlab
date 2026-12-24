// An exported policy (tools/export_policy.py --raw) for the test programs; the trainer runs its own through mmp_ppo.
#pragma once
#include "task.cuh"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

//	The mean action: layers of [in, out, weights (in x out), biases], after the normalizer. add: onto what is
//	in `action` (noise).
__global__ void policyKernel(int n, const WorldState* s, const float* net, const float* last, float* action, int row, int add)
{
	const int world = blockIdx.x * blockDim.x + threadIdx.x;
	if (world >= n)
		return;
	float x[512], y[512], o[kObservation];
	observe(s[world], last + world * kActions, o);
	const int layers = int(net[0]), inputs = int(net[1]);
	const float clip = net[2], *mean = net + 3, *deviation = mean + inputs;
	const int known = inputs == 64 ? kObservation - kFine : kObservation;  // (64: networks from before the last inputs)
	for (int i = 0; i < inputs; ++i)
		x[i] = clampf(((i < known ? o[i] : 0.f) - mean[i]) / (deviation[i] + 0.01f), -clip, clip);
	const float* p = deviation + inputs;
	for (int k = 0; k < layers; ++k)
	{
		const int in = int(p[0]), out = int(p[1]);
		const float *w = p + 2, *b = w + in * out;
		for (int j = 0; j < out; ++j)
		{
			float t = b[j];
			for (int i = 0; i < in; ++i)
				t += x[i] * w[i * out + j];
			y[j] = k + 1 < layers && t < 0 ? expm1f(t) : t;
		}
		for (int j = 0; j < out; ++j)
			x[j] = y[j];
		p = b + out;
	}
	for (int i = 0; i < kActions; ++i)
		action[world * row + i] = add ? action[world * row + i] + x[i] : x[i];
}
inline const float* loadNet(const std::string& path)
{
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	std::vector<float> v(f ? size_t(f.tellg()) / 4 : 0);
	f.seekg(0);
	f.read(reinterpret_cast<char*>(v.data()), v.size() * 4);
	float* net = nullptr;
	if (v.empty() || !f || cudaMalloc(&net, v.size() * 4) != cudaSuccess ||
		cudaMemcpy(net, v.data(), v.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
		std::fprintf(stderr, "no policy at %s\n", path.c_str()), std::exit(1);
	return net;
}
