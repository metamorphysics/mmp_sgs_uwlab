// A trained policy outside the trainer, which runs its own through mmp_ppo: for build/play and the test programs.
#pragma once
#include "checkpoint.h"
#include "task.cuh"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

constexpr int kNetWidth = 512;  // of a layer, at most
//	The networks' last layer in x (kNetWidth floats) for a world's state: layers of [in, out, weights (in x out), biases],
//	after the normalizer. Returns how many numbers it is: the means of the actions, or a row of kActions means, zeros, as
//	many logarithms of the training noise's standard deviations, zeros.
__device__ __forceinline__ int runNet(const float* net, const WorldState& s, const float* last, float* x)
{
	float y[kNetWidth], o[kObservation];
	observe(s, last, o);
	const int layers = int(net[0]), inputs = int(net[1]);
	const float clip = net[2], *mean = net + 3, *deviation = mean + inputs;
	const int known = inputs == 64 ? kObservation - kFine : kObservation;  // (64: networks from before the last inputs)
	for (int i = 0; i < inputs; ++i)
		x[i] = clampf(((i < known ? o[i] : 0.f) - mean[i]) / (deviation[i] + 0.01f), -clip, clip);
	const float* p = deviation + inputs;
	int out = 0;
	for (int k = 0; k < layers; ++k)
	{
		const int in = int(p[0]);
		out = int(p[1]);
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
	return out;
}

//	The mean action. add: onto what is in `action` (noise).
__global__ void policyKernel(int n, const WorldState* s, const float* net, const float* last, float* action, int row, int add)
{
	const int world = blockIdx.x * blockDim.x + threadIdx.x;
	if (world >= n)
		return;
	float x[kNetWidth];
	runNet(net, s[world], last + world * kActions, x);
	for (int i = 0; i < kActions; ++i)
		action[world * row + i] = add ? action[world * row + i] + x[i] : x[i];
}

//	A checkpoint's actor in that form, as tools/export_policy.py --raw writes it.
inline std::vector<float> actorOf(const Checkpoint& c, float clip = 10)
{
	const int inputs = c.dims.at(0), layers = int(c.hidden.size()) + 1;
	std::vector<float> v = {float(layers), float(inputs), clip};
	v.insert(v.end(), c.norm.begin(), c.norm.begin() + inputs);
	v.insert(v.end(), c.norm.begin() + 2 * inputs, c.norm.begin() + 3 * inputs);
	for (int k = 0, in = inputs; k < layers; ++k)
	{
		const int out = k + 1 < layers ? c.hidden[k] : c.dims.at(9);
		if (in > kNetWidth || out > kNetWidth)
			throw std::runtime_error("the policy's layers are wider than kNetWidth (src/net.cuh)");
		const float *w = c.params.data() + c.layout.at(2 * k), *b = c.params.data() + c.layout.at(2 * k + 1);
		v.push_back(float(in)), v.push_back(float(out));
		v.insert(v.end(), w, w + size_t(in) * out);
		v.insert(v.end(), b, b + out);
		in = out;
	}
	return v;
}

//	From a checkpoint, or from what tools/export_policy.py --raw wrote.
inline std::vector<float> readNet(const std::string& path)
{
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	std::vector<float> v(f ? size_t(f.tellg()) / 4 : 0);
	f.seekg(0);
	f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
	if (v.size() < 4 || !f)
		throw std::runtime_error("no policy at " + path);
	if (std::memcmp(v.data(), "NUTPPO01", 8) == 0)
	{
		Checkpoint c;
		c.read(path);
		return actorOf(c);
	}
	if (!(v[0] >= 1 && v[0] <= 16 && v[1] >= 1 && v[1] <= kNetWidth && v[2] > 0))
		throw std::runtime_error(path + " is neither a checkpoint nor a policy.net");
	return v;
}
inline float* onGpu(const std::vector<float>& v)
{
	float* p = nullptr;
	if (cudaMalloc(&p, v.size() * 4) != cudaSuccess || cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
		throw std::runtime_error("no room on the GPU for the policy");
	return p;
}
inline const float* loadNet(const std::string& path)  // (for the test programs: without one they end)
{
	try
	{
		return onGpu(readNet(path));
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr, "%s\n", e.what());
		std::exit(1);
	}
}
