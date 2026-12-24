// A scripted motion instead of a policy: does holding, pressing and turning start the thread?
//   build/probe bank.bin family sweeps lowest highest   (0 sweeps: Newton; heights above the bolt's end [mm])
#include "env.h"
#include "thread_world.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

static void check(cudaError_t e)
{
	if (e != cudaSuccess)
	{
		std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
		std::exit(1);
	}
}
__global__ void moveKernel(int n, const WorldState* s, const float* action, Command* c)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w < n)
		c[w] = command(s[w].q, action + w * kActions);
}
//	The nut in the hand's frame, and in the bolt's: beside the axis, height, tilt [mm, mm, degrees].
struct Held
{
	float x[3], side, height, tilt;
};
__global__ void heldKernel(int n, const WorldState* s, Held* h)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	const ArmPose a = armPose(s[w].q);
	const Q4 nut = q4(s[w].nutQ), bolt = q4(s[w].boltQ);
	const V3 c = v3(s[w].nutP) + rotate(nut, v3(dscene::kNutCom)), x = rotate(conj(a.q), c - a.p[5]);
	const V3 r = 1e3f * rotate(conj(bolt), v3(s[w].nutP) - v3(s[w].boltP));
	const float z = dot(zAxis(nut), zAxis(bolt));
	h[w] = {{x.x, x.y, x.z}, sqrtf(r.x * r.x + r.y * r.y), z > 0 ? r.z : r.z - 38.4f, 57.29578f * acosf(fminf(fabsf(z), 1.f))};
}

int main(int argc, char** argv)
{
	//	probe bank.bin family sweeps: the gripper closed, one constant motion for all of a column's worlds
	const int family = std::atoi(argv[2]), n = 16384;
	std::ifstream in(argv[1], std::ios::binary);
	int shape[2] = {};
	in.read(reinterpret_cast<char*>(shape), 8);
	std::vector<float> bank(size_t(shape[0]) * 34);
	in.read(reinterpret_cast<char*>(bank.data()), std::streamsize(bank.size() * 4));
	const float low = std::atof(argv[4]), high = std::atof(argv[5]);
	std::vector<int> rows;
	for (int k = 0; k < shape[0]; ++k)
	{
		const float* b = &bank[size_t(k) * 34];
		const V3 c = v3(0, 0, 0.019156f), r = 1e3f * rotate(conj(q4(b + 29)), v3(b + 12) + rotate(q4(b + 15), c) - v3(b + 26));
		const float side = sqrtf(r.x * r.x + r.y * r.y), up = r.z - 19.156f - 22.3f;
		if (int(b[33]) == family && up > low && up < high && side < 3)
			rows.push_back(k);
	}
	std::printf("%zu states\n", rows.size());
	cudaStream_t stream;
	check(cudaStreamCreate(&stream));
	EnvOptions eo;
	eo.bank = "data/reset_bank.bin";
	eo.gravity = 9.81f;
	Environment env(n, eo, stream);
	float *actions, *none;
	uint8_t* flags;
	Held* held;
	check(cudaMalloc(&actions, n * kActions * 4));
	check(cudaMalloc(&none, n * 64 * 4));
	check(cudaMalloc(&flags, n));
	check(cudaMalloc(&held, n * sizeof(Held)));
	env.buffers(actions, kActions, none, 64, none, flags, flags);
	env.resetAll();
	const EnvArrays& a = env.arrays();
	ThreadWorld world(n, 20, stream);
	Pace pace;
	pace.sweeps = std::atoi(argv[3]);
	world.sweep(pace);
	const float down[4] = {0, -0.5f, -1.5f, -4}, turn[8] = {-6, -3, -1.5f, -0.75f, 0.75f, 1.5f, 3, 6};
	std::vector<WorldState> s(n);
	std::vector<Held> h(n);
	std::vector<float> act(size_t(n) * kActions);
	check(cudaMemcpy(s.data(), a.state, n * sizeof(WorldState), cudaMemcpyDeviceToHost));
	for (int w = 0; w < n; ++w)
	{
		const float* b = &bank[size_t(rows[size_t(w / 32) * 7919 % rows.size()]) * 34];
		WorldState& o = s[w];
		std::memset(&o, 0, sizeof(o));
		std::memcpy(o.q, b, 12 * 4);
		std::memcpy(o.nutP, b + 12, 12), std::memcpy(o.nutQ, b + 15, 16);
		std::memcpy(o.boardP, b + 19, 12), std::memcpy(o.boardQ, b + 22, 16);
		std::memcpy(o.boltP, b + 26, 12), std::memcpy(o.boltQ, b + 29, 16);
		act[size_t(w) * kActions + 2] = down[w % 32 / 8], act[size_t(w) * kActions + 5] = turn[w % 8], act[size_t(w) * kActions + 6] = -1;
	}
	check(cudaMemcpy(a.state, s.data(), n * sizeof(WorldState), cudaMemcpyHostToDevice));
	check(cudaMemcpy(actions, act.data(), act.size() * 4, cudaMemcpyHostToDevice));
	for (int k = 1; k <= 40; ++k)
	{
		moveKernel<<<(n + 255) / 256, 256, 0, stream>>>(n, a.state, actions, a.command);
		world.group();
		world.advance(a.state, a.params, a.command, kTicks);
		if (k != 5 && k != 10 && k != 20 && k != 40)
			continue;
		heldKernel<<<(n + 255) / 256, 256, 0, stream>>>(n, a.state, held);
		check(cudaStreamSynchronize(stream));
		check(cudaMemcpy(h.data(), held, n * sizeof(Held), cudaMemcpyDeviceToHost));
		std::printf("after %d steps: on the thread (at least 1 mm down; median height) / off the bolt [%%], columns: turn", k);
		for (float t : turn)
			std::printf(" %11.2f", t);
		std::printf("\n");
		for (int d = 0; d < 4; ++d)
		{
			std::printf("   down %4.1f:", down[d]);
			for (int t = 0; t < 8; ++t)
			{
				int in = 0, off = 0, all = 0;
				std::vector<float> z;
				for (int w = d * 8 + t; w < n; w += 32, ++all)
					in += h[w].side < 2 && h[w].height < 21.3f, off += h[w].side > 3, z.push_back(h[w].height);
				std::sort(z.begin(), z.end());
				std::printf("  %3d(%4.1f)/%3d", 100 * in / all, z[z.size() / 2], 100 * off / all);
			}
			std::printf("\n");
		}
	}
	return 0;
}
