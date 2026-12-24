// The port against rollouts recorded from the unmodified source environment (reference/record_parity.py):
//   build/parity [--engine thread|bullet] [--in data/parity.bin] [--out data/port.bin] [--newton 20]
// First the task's formulas on the recorded states (observation, points, progress), then the physics: the same worlds
// from the same states under the same actions. Writes data/port.bin (the port's ticks); tools/compare_parity.py reads it.
#include "bullet4_world.h"
#include "thread_world.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void check(cudaError_t e)
{
	if (e != cudaSuccess)
	{
		std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
		std::exit(1);
	}
}

__global__ void termsKernel(int n, const WorldState* s, const float* last, float* obs, float* points, float* metrics)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	float* o = obs + w * kObservation;
	observe(s[w], last + w * kActions, o);
	//	the source's nut and bolt points from the policy's frames
	for (int b = 0; b < 2; ++b)
		for (int k = 0; k < 128; ++k)
		{
			const float* f = o + kProprio + 12 * b;
			const float* p = (b ? dscene::kBoltPoints : dscene::kNutPoints) + 3 * k;
			for (int i = 0; i < 3; ++i)
				points[w * 768 + 384 * b + 3 * k + i] = f[i] * p[0] + f[3 + i] * p[1] + f[6 + i] * p[2] + f[9 + i];
		}
	const Progress p = progress(s[w]);
	metrics[4 * w] = p.angle;
	metrics[4 * w + 1] = p.xy;
	metrics[4 * w + 2] = p.z;
	metrics[4 * w + 3] = p.success;
}
__global__ void commandKernel(int n, const WorldState* s, const float* a, Command* c)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w < n)
		c[w] = command(s[w].q, a + w * kActions);
}

int main(int argc, char** argv)
{
	std::string engine = "thread", input = "data/parity.bin", output = "data/port.bin";
	int newton = 20;
	for (int i = 1; i + 1 < argc; i += 2)
	{
		const std::string k = argv[i];
		if (k == "--engine")
			engine = argv[i + 1];
		else if (k == "--in")
			input = argv[i + 1];
		else if (k == "--out")
			output = argv[i + 1];
		else if (k == "--newton")
			newton = std::atoi(argv[i + 1]);
		else
			return std::fprintf(stderr, "no option %s\n", argv[i]), 1;
	}
	if (engine != "thread" && engine != "bullet")
		return std::fprintf(stderr, "no engine %s\n", engine.c_str()), 1;
	std::ifstream in(input, std::ios::binary);
	int head[3];
	if (!in.read(reinterpret_cast<char*>(head), sizeof(head)))
		return std::fprintf(stderr, "no data/parity.bin (reference/export_parity.py)\n"), 1;
	const int n = head[0], steps = head[1], rollouts = head[2], ticks = steps * kTicks + 1;
	auto read = [&](auto& v, size_t count) {
		v.resize(count);
		in.read(reinterpret_cast<char*>(v.data()), count * sizeof(v[0]));
		if (!in)
			std::fprintf(stderr, "short file\n"), std::exit(1);
	};
	cudaStream_t stream;
	check(cudaStreamCreate(&stream));
	WorldState* dState;
	WorldParams* dParams;
	Command* dCommand;
	float *dAction, *dObs, *dPoints, *dMetrics;
	check(cudaMalloc(&dState, n * sizeof(WorldState)));
	check(cudaMalloc(&dParams, n * sizeof(WorldParams)));
	check(cudaMalloc(&dCommand, n * sizeof(Command)));
	check(cudaMalloc(&dAction, n * kActions * 4));
	check(cudaMalloc(&dObs, n * kObservation * 4));
	check(cudaMalloc(&dPoints, n * 768 * 4));
	check(cudaMalloc(&dMetrics, n * 4 * 4));
	std::ofstream out(output, std::ios::binary);
	out.write(reinterpret_cast<char*>(head), sizeof(head));
	double worstObs = 0, worstPoint = 0, worstMetric = 0;
	int successWrong = 0;
	std::unique_ptr<Bullet4World> world;
	std::unique_ptr<ThreadWorld> threads;
	if (engine == "thread")
		threads = std::make_unique<ThreadWorld>(n, newton, stream);
	for (int r = 0; r < rollouts; ++r)
	{
		std::vector<WorldParams> params;
		std::vector<WorldState> start, states(n);
		std::vector<float> actions, tick, obs, points, metrics;
		read(params, n);
		read(start, n);
		read(actions, size_t(steps) * n * 7);
		read(tick, size_t(ticks) * n * 37);
		read(obs, size_t(steps + 1) * n * 25);
		read(points, size_t(steps + 1) * n * 1152);
		read(metrics, size_t(steps) * n * 6);
		//	the formulas
		std::vector<float> myObs(n * kObservation), myPoints(n * 768), myMetrics(n * 4), zero(n * 7, 0.f);
		for (int t = 0; t <= steps; ++t)
		{
			for (int w = 0; w < n; ++w)
			{
				states[w] = start[w];
				std::memcpy(&states[w], &tick[(size_t(t) * kTicks * n + w) * 37], 37 * 4);
			}
			check(cudaMemcpy(dState, states.data(), n * sizeof(WorldState), cudaMemcpyHostToDevice));
			check(cudaMemcpy(dAction, t ? &actions[size_t(t - 1) * n * 7] : zero.data(), n * 7 * 4, cudaMemcpyHostToDevice));
			termsKernel<<<n / 64 + 1, 64>>>(n, dState, dAction, dObs, dPoints, dMetrics);
			check(cudaMemcpy(myObs.data(), dObs, myObs.size() * 4, cudaMemcpyDeviceToHost));
			check(cudaMemcpy(myPoints.data(), dPoints, myPoints.size() * 4, cudaMemcpyDeviceToHost));
			check(cudaMemcpy(myMetrics.data(), dMetrics, myMetrics.size() * 4, cudaMemcpyDeviceToHost));
			for (int w = 0; w < n; ++w)
			{
				for (int i = 0; i < 25; ++i)
				{
					double e = std::fabs(myObs[w * kObservation + i] - obs[(size_t(t) * n + w) * 25 + i]);
					if (i >= 22)  // (a rotation by nearly half a turn has two vectors)
						e = std::fmin(e, std::fabs(std::fabs(myObs[w * kObservation + i]) - std::fabs(obs[(size_t(t) * n + w) * 25 + i])));
					worstObs = std::fmax(worstObs, e);
				}
				for (int i = 0; i < 768; ++i)
					worstPoint = std::fmax(worstPoint, std::fabs(myPoints[w * 768 + i] - points[(size_t(t) * n + w) * 1152 + 384 + i]));
				if (t)
				{
					const float* m = &metrics[(size_t(t - 1) * n + w) * 6];
					for (int i = 0; i < 3; ++i)
						worstMetric = std::fmax(worstMetric, std::fabs(myMetrics[4 * w + i] - m[i]));
					successWrong += myMetrics[4 * w + 3] != m[3];
				}
			}
		}
		//	the physics
		if (!threads && !world)
			world = std::make_unique<Bullet4World>(n, params.data(), Bullet4Options(), stream);
		check(cudaMemcpy(dState, start.data(), n * sizeof(WorldState), cudaMemcpyHostToDevice));
		check(cudaMemcpy(dParams, params.data(), n * sizeof(WorldParams), cudaMemcpyHostToDevice));
		if (world)
			world->load(dState, dParams, nullptr);
		auto save = [&] {
			check(cudaStreamSynchronize(stream));
			check(cudaMemcpy(states.data(), dState, n * sizeof(WorldState), cudaMemcpyDeviceToHost));
			for (int w = 0; w < n; ++w)
				out.write(reinterpret_cast<char*>(&states[w]), 37 * 4);
		};
		save();
		int most[4] = {};
		ThreadTotals sum = {};
		const auto t0 = std::chrono::steady_clock::now();
		for (int t = 0; t < steps; ++t)
		{
			check(cudaMemcpy(dAction, &actions[size_t(t) * n * 7], n * 7 * 4, cudaMemcpyHostToDevice));
			commandKernel<<<n / 64 + 1, 64, 0, stream>>>(n, dState, dAction, dCommand);
			for (int k = 0; k < kTicks; ++k)
			{
				if (threads)
				{
					threads->advance(dState, dParams, dCommand, 1);
					const ThreadTotals c = threads->totals();
					sum.steps += c.steps / (steps * kTicks), sum.cut += c.cut / (steps * kTicks), sum.contacts += c.contacts / (steps * kTicks);
					sum.mostSteps = std::max(sum.mostSteps, c.mostSteps), sum.mostContacts = std::max(sum.mostContacts, c.mostContacts);
				}
				else
				{
					world->tick(dCommand, dParams);
					world->store(dState);
				}
				save();
			}
			if (threads)
				continue;
			int c[4];
			world->counts(c);
			for (int i = 0; i < 4; ++i)
				most[i] = std::max(most[i], c[i]);
		}
		if (threads)
		{
			std::printf("rollout %d: %.2f Newton steps a substep (most %d, cut short %.3f%%), %.1f contacts (most %d)\n", r, sum.steps, sum.mostSteps,
						100 * sum.cut, sum.contacts, sum.mostContacts);
			continue;
		}
		std::printf("rollout %d: %.1f ms a tick; most pairs %d, child pairs %d, manifolds %d (reduced %d) in %d worlds\n", r,
					1000 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / (steps * kTicks), most[0],
					most[1], most[2], most[3], n);
		std::fflush(stdout);
	}
	std::printf("formulas on the recorded states: observation %.2g, points %.2g m, progress %.2g, success wrong %d times\n",
				worstObs, worstPoint, worstMetric, successWrong);
	return worstObs < 1e-4 && worstPoint < 1e-5 && worstMetric < 1e-4 && !successWrong ? 0 : 1;
}
