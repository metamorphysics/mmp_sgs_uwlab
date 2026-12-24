// Times the thread engine's policy step on states as training has them (random actions after resets, with gravity as in
// the curriculum's end), and compares its results with a saved run:
// (One tick is short enough to fall between another program's turns on the GPU, so the best of many is a clean time.)
//   build/bench [--worlds 16384] [--repeat 300] [--ticks 1] [--group 1] [--policy policy.net --noise 4] [--save ref.bin] [--against ref.bin]
#include "env.h"
#include "net.cuh"
#include "thread_world.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void check(cudaError_t e)
{
	if (e != cudaSuccess)
		std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), std::exit(1);
}
__global__ void actKernel(int n, int row, float* a, float scale, uint32_t seed)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	Random r(seed * 7919u + w);
	r.next();
	for (int k = 0; k < kActions; ++k)
	{
		const float u = fmaxf(r.unit(), 1e-7f), v = r.unit();
		a[w * row + k] = scale * sqrtf(-2 * logf(u)) * cosf(6.2831853f * v);
	}
}

int main(int argc, char** argv)
{
	int n = 16384, repeat = 300, ticks = 1;
	std::string save, against, policy;
	float noise = 4;
	int group = 1, most = 20, every = 0;
	Pace pace;
	for (int i = 1; i + 1 < argc; i += 2)
	{
		const std::string k = argv[i];
		if (k == "--worlds")
			n = std::atoi(argv[i + 1]);
		else if (k == "--repeat")
			repeat = std::atoi(argv[i + 1]);
		else if (k == "--newton")
			most = std::atoi(argv[i + 1]);
		else if (k == "--group")
			group = std::atoi(argv[i + 1]);
		else if (k == "--policy")
			policy = argv[i + 1];
		else if (k == "--noise")
			noise = float(std::atof(argv[i + 1]));
		else if (k == "--ticks")
			ticks = std::atoi(argv[i + 1]);
		else if (k == "--sweeps")
			pace.sweeps = std::atoi(argv[i + 1]);  // Gauss-Seidel sweeps a substep instead of Newton's method
		else if (k == "--substeps")
			pace.substeps = std::atoi(argv[i + 1]);
		else if (k == "--looks")
			pace.looks = std::atoi(argv[i + 1]);
		else if (k == "--every")
			every = std::atoi(argv[i + 1]);  // time whole steps, grouped again after so many ticks
		else if (k == "--save")
			save = argv[i + 1];
		else if (k == "--against")
			against = argv[i + 1];
		else
			return std::fprintf(stderr, "no option %s\n", argv[i]), 1;
	}
	cudaStream_t stream;
	check(cudaStreamCreate(&stream));
	float *actions, *obs, *rewards;
	uint8_t *dones, *timeOuts;
	check(cudaMalloc(&actions, n * 8 * 4));
	check(cudaMalloc(&obs, n * 64 * 4));
	check(cudaMalloc(&rewards, n * 4));
	check(cudaMalloc(&dones, n));
	check(cudaMalloc(&timeOuts, n));
	check(cudaMemset(actions, 0, n * 8 * 4));
	EnvOptions eo;
	eo.gravity = 9.81f;
	eo.uniform = true;
	Environment env(n, eo, stream);
	env.buffers(actions, 8, obs, 64, rewards, dones, timeOuts);
	ThreadWorld world(n, most, stream);
	const EnvArrays& a = env.arrays();
	std::vector<WorldState> start(n), got(n);
	std::vector<Command> command(n);
	std::vector<WorldParams> params(n);
	env.resetAll();
	if (!against.empty())
	{
		//	the saved run's starts, so that a change in the physics does not change the question
		std::ifstream f(against, std::ios::binary);
		int m = 0;
		f.read(reinterpret_cast<char*>(&m), 4);
		if (m != n)
			return std::fprintf(stderr, "%s has %d worlds\n", against.c_str(), m), 1;
		f.read(reinterpret_cast<char*>(start.data()), n * sizeof(WorldState));
		f.read(reinterpret_cast<char*>(command.data()), n * sizeof(Command));
		f.read(reinterpret_cast<char*>(params.data()), n * sizeof(WorldParams));
		check(cudaMemcpy(a.command, command.data(), n * sizeof(Command), cudaMemcpyHostToDevice));
		check(cudaMemcpy(a.params, params.data(), n * sizeof(WorldParams), cudaMemcpyHostToDevice));
	}
	else
	{
		const float* net = policy.empty() ? nullptr : loadNet(policy);
		for (int t = 0; t < 40; ++t)
		{
			actKernel<<<(n + 255) / 256, 256, 0, stream>>>(n, 8, actions, net ? noise : 2.f, t + 1);
			if (net)
				policyKernel<<<(n + 255) / 256, 256, 0, stream>>>(n, a.state, net, a.action, actions, 8, 1);
			env.begin();
			if (t < 39)
			{
				world.advance(a.state, a.params, a.command, kTicks);
				env.end();
			}
		}
		check(cudaStreamSynchronize(stream));
		check(cudaMemcpy(start.data(), a.state, n * sizeof(WorldState), cudaMemcpyDeviceToHost));
		check(cudaMemcpy(command.data(), a.command, n * sizeof(Command), cudaMemcpyDeviceToHost));
		check(cudaMemcpy(params.data(), a.params, n * sizeof(WorldParams), cudaMemcpyDeviceToHost));
	}
	world.sweep(pace);
	if (group)
		world.group();  // (by the step before the one that is timed)
	WorldState* first;
	check(cudaMalloc(&first, n * sizeof(WorldState)));
	check(cudaMemcpy(first, start.data(), n * sizeof(WorldState), cudaMemcpyHostToDevice));
	if (every)
	{
		std::vector<double> t;
		for (int r = 0; r < repeat; ++r)
		{
			world.advance(first, a.params, a.command, 1);  // (what the step before would leave: costs to group by)
			check(cudaMemcpyAsync(a.state, start.data(), n * sizeof(WorldState), cudaMemcpyHostToDevice, stream));
			check(cudaMemcpyAsync(first, start.data(), n * sizeof(WorldState), cudaMemcpyHostToDevice, stream));
			check(cudaStreamSynchronize(stream));
			const auto t0 = std::chrono::steady_clock::now();
			for (int k = 0; k < kTicks; k += every)
			{
				world.group();
				world.advance(a.state, a.params, a.command, std::min(every, kTicks - k));
			}
			check(cudaStreamSynchronize(stream));
			t.push_back(1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
		}
		std::sort(t.begin(), t.end());
		std::printf("%d worlds, a step grouped every %d ticks: %.2f ms at best, %.2f the best tenth, %.2f median: %.2f M steps/s\n", n, every, t[0],
					t[t.size() / 10], t[t.size() / 2], n / t[0] / 1e3);
		return 0;
	}
	std::vector<double> ms;
	std::vector<int> cycles(n, 1 << 30);  // of a world's warp, the least of all launches: other programs' turns do not count
	for (int r = 0; r < repeat; ++r)
	{
		check(cudaMemcpyAsync(a.state, first, n * sizeof(WorldState), cudaMemcpyDeviceToDevice, stream));
		check(cudaStreamSynchronize(stream));
		const auto t0 = std::chrono::steady_clock::now();
		world.advance(a.state, a.params, a.command, ticks);
		check(cudaStreamSynchronize(stream));
		ms.push_back(1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
		const std::vector<int> c = world.cycles();
		for (int w = 0; w < n; ++w)
			cycles[w] = std::min(cycles[w], c[w]);
	}
	std::sort(ms.begin(), ms.end());
	double sum = 0;
	for (int c : cycles)
		sum += c;
	std::sort(cycles.begin(), cycles.end());
	std::printf("k cycles a warp and tick: %.0f mean, %.0f %.0f %.0f %.0f (10 50 90 100%%); ", sum / n / ticks / 1e3, cycles[n / 10] / 1e3 / ticks,
				cycles[n / 2] / 1e3 / ticks, cycles[size_t(n) * 9 / 10] / 1e3 / ticks, cycles[n - 1] / 1e3 / ticks);
	check(cudaMemcpyAsync(a.state, first, n * sizeof(WorldState), cudaMemcpyDeviceToDevice, stream));
	world.advance(a.state, a.params, a.command, kTicks);
	const ThreadTotals c = world.totals();
	std::printf("%d worlds, %d ticks: %.3f ms at best, %.3f the best tenth, %.2f median: %.2f ns a world and substep, %.2f M steps/s; %.2f Newton steps (most "
				"%d, cut %.3f%%), %.1f contacts (most %d)\n",
				n, ticks, ms[0], ms[ms.size() / 10], ms[ms.size() / 2], 1e6 * ms[0] / n / (ticks * kSubsteps), n / (ms[0] * kTicks / ticks) / 1e3, c.steps,
				c.mostSteps, 100 * c.cut, c.contacts, c.mostContacts);
	check(cudaMemcpy(got.data(), a.state, n * sizeof(WorldState), cudaMemcpyDeviceToHost));
	{
		//	a world must not notice which others share its warp: the same step again, with worlds of like cost together and
		//	in their plain order
		ThreadWorld other(n, most, stream);
		other.sweep(pace);
		int differ = 0;
		for (int k = 0; k < 2; ++k)
		{
			std::vector<WorldState> again(n);
			check(cudaMemcpyAsync(a.state, first, n * sizeof(WorldState), cudaMemcpyDeviceToDevice, stream));
			other.advance(a.state, a.params, a.command, kTicks);
			check(cudaStreamSynchronize(stream));
			check(cudaMemcpy(again.data(), a.state, n * sizeof(WorldState), cudaMemcpyDeviceToHost));
			for (int w = 0; w < n; ++w)
				differ += std::memcmp(&again[w], &got[w], sizeof(WorldState)) != 0;
			other.group();
		}
		if (differ)
			std::printf("WRONG: %d worlds end differently beside other worlds\n", differ);
		else
			std::printf("the same bits beside other worlds\n");
	}
	if (!save.empty())
	{
		std::ofstream f(save, std::ios::binary);
		f.write(reinterpret_cast<const char*>(&n), 4);
		f.write(reinterpret_cast<const char*>(start.data()), n * sizeof(WorldState));
		f.write(reinterpret_cast<const char*>(command.data()), n * sizeof(Command));
		f.write(reinterpret_cast<const char*>(params.data()), n * sizeof(WorldParams));
		f.write(reinterpret_cast<const char*>(got.data()), n * sizeof(WorldState));
	}
	if (!against.empty())
	{
		std::vector<WorldState> want(n);
		std::ifstream f(against, std::ios::binary);
		f.seekg(std::streamoff(4 + n * (sizeof(WorldState) + sizeof(Command) + sizeof(WorldParams))));
		f.read(reinterpret_cast<char*>(want.data()), n * sizeof(WorldState));
		std::vector<float> q, p;
		int bad = 0;
		for (int w = 0; w < n; ++w)
		{
			float dq = 0, dp = 0;
			for (int j = 0; j < 7; ++j)
				dq = std::fmax(dq, std::fabs(got[w].q[j] - want[w].q[j]));
			for (int j = 0; j < 3; ++j)
				dp = std::fmax(dp, std::fabs(got[w].nutP[j] - want[w].nutP[j]));
			bad += !std::isfinite(got[w].q[0] + got[w].nutP[0]);
			q.push_back(dq), p.push_back(dp);
		}
		std::sort(q.begin(), q.end()), std::sort(p.begin(), p.end());
		auto at = [&](const std::vector<float>& v, double f) { return 1e6 * v[size_t(f * (v.size() - 1))]; };
		std::printf("against %s after the step: joints off by %.2f / %.1f / %.0f urad, the nut by %.2f / %.1f / %.0f um (median, 90%%, 99%%); %d not finite\n",
					against.c_str(), at(q, .5), at(q, .9), at(q, .99), at(p, .5), at(p, .9), at(p, .99), bad);
	}
}
