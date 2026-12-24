#ifndef THREAD_WORLD_FAST_MATH
#error "Build this file with -use_fast_math, as CMakeLists.txt does: without it ptxas makes a kernel that crashes (docs/ptxas_bug)"
#endif
#include "thread_world.h"
#include "thread_world.cuh"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
		throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#ifndef GROUP_STEPS
#define GROUP_STEPS 12
#endif
namespace nutthread
{
__constant__ Gripper gGripper;

//	Worlds in a warp wait for each other, so those of like cost go together: a counting sort by the last step's Newton
//	steps, then contacts.
constexpr int kBins = 2048;
__global__ void costKernel(int n, const Counts* counts, unsigned* bins, int* order)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	const float steps = float(counts[w].steps) / fmaxf(counts[w].substeps, 1), contacts = float(counts[w].contacts) / fmaxf(counts[w].substeps, 1) * kRefresh;
	const int a = clampf(GROUP_STEPS * log2f(fmaxf(steps, 1)), 0, 63), b = clampf(contacts * 1.5f, 0, 31);
	const int key = a * 32 + (a & 1 ? 31 - b : b);  // (there and back, so that neighbours are alike)
	order[w] = key;
	atomicAdd(bins + key, 1u);
}
__global__ void startKernel(unsigned* bins)  // one block of kBins / 8 threads: counts -> where each bin starts
{
	__shared__ unsigned sum[kBins / 8];
	const int t = threadIdx.x;
	unsigned mine = 0;
	for (int k = 0; k < 8; ++k)
		mine += bins[8 * t + k];
	sum[t] = mine;
	__syncthreads();
	unsigned before = 0;
	for (int k = 0; k < t; ++k)
		before += sum[k];
	for (int k = 0; k < 8; ++k)
	{
		const unsigned c = bins[8 * t + k];
		bins[8 * t + k] = before;
		before += c;
	}
}
__global__ void orderKernel(int n, const int* keys, unsigned* bins, int* order)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w < n)
		order[atomicAdd(bins + keys[w], 1u)] = w;
}

template <bool kSweeps>
__global__ void advanceKernel(int n, const int* order, WorldState* states, const WorldParams* params, const Command* commands, int ticks,
							  int most, Counts* counts, Pace pace, Kept* kept)
{
	const int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= n)
		return;
	const int w = order[t];
	const unsigned began = unsigned(clock64());
	Counts c = {0, 0, 0, 0, 0, ticks * (kSweeps ? pace.looks * kRefresh : kSubsteps)};
	WorldState s = states[w];
	WorldParams p = params[w];
	if (kSweeps)
		p.nutMass *= pace.inertia, p.gravity /= pace.inertia;
	const Command command = commands[w];
	advance<kSweeps>(s, p, command, gGripper, ticks, most, c, pace, kept + w);
	//	(the board and the bolt stay)
	WorldState& o = states[w];
	for (int j = 0; j < kJoints; ++j)
		o.q[j] = s.q[j], o.qd[j] = s.qd[j];
	for (int k = 0; k < 3; ++k)
		o.nutP[k] = s.nutP[k], o.nutV[k] = s.nutV[k], o.nutW[k] = s.nutW[k];
	for (int k = 0; k < 4; ++k)
		o.nutQ[k] = s.nutQ[k];
	c.cycles = int(unsigned(clock64()) - began);
	counts[w] = c;
}

//	The gripper's bodies in the wrist's frame with the finger joint at g.
struct Pose
{
	V3 p;
	Q4 q;
};
static std::vector<Pose> gripperPoses(float g)
{
	std::vector<Pose> pose(13);
	pose[6] = {v3(0, 0, 0), q4(0, 0, 0, 1)};
	for (int b = 7; b < 13; ++b)
	{
		const Pose& up = pose[scene::kParent[b]];
		pose[b].p = up.p + rotate(up.q, v3(scene::kJointTranslation + 3 * b));
		pose[b].q = normalized(up.q * q4(scene::kJointRotation + 4 * b) * aboutZ(scene::kJointAxisZ[b] * scene::kCouplingMultiplier[b] * g));
	}
	return pose;
}
//	a + b cos g + c sin g through three angles' values
static void fit(const V3 v[3], V3& a, V3& b, V3& c)
{
	a = 0.5f * (v[0] + v[2]), b = 0.5f * (v[0] - v[2]), c = v[1] - a;
}

static Gripper makeGripper()
{
	constexpr float kPi = 3.14159265358979f;
	const float angles[3] = {0, 0.5f * kPi, kPi};
	const std::vector<Pose> pose[3] = {gripperPoses(angles[0]), gripperPoses(angles[1]), gripperPoses(angles[2])};
	Gripper G = {};
	const int tips[2] = {9, 11};  // the inner fingers
	V3 pad[2][2][3];  // a finger's pad at its two ends, for the three angles
	for (int f = 0; f < 2; ++f)
	{
		V3 v[3];
		for (int k = 0; k < 3; ++k)
		{
			v[k] = pose[k][tips[f]].p;
			for (int end = 0; end < 2; ++end)
				pad[f][end][k] = v[k] + rotate(pose[k][tips[f]].q, v3(end ? 0.0445f : 0.0065f, f ? 0.00736f : -0.00736f, 0));
		}
		fit(v, G.a[f], G.b[f], G.c[f]);
		G.q[f] = pose[0][tips[f]].q;
		const Q4 turned = conj(G.q[f]) * pose[1][tips[f]].q;
		if (length(v3(turned.x, turned.y, turned.z)) > 1e-3f)
			throw std::runtime_error("a fingertip turns with the finger joint");
	}
	const V3 outward = -yAxis(G.q[0]);
	float gap[3];  // (the pads are 2.5 degrees from parallel: one end meets first)
	const int end = dot(pad[1][1][0] - pad[0][1][0], outward) < dot(pad[1][0][0] - pad[0][0][0], outward);
	for (int k = 0; k < 3; ++k)
		gap[k] = dot(pad[1][end][k] - pad[0][end][k], outward);
	G.gapA = 0.5f * (gap[0] + gap[2]), G.gapB = 0.5f * (gap[0] - gap[2]), G.gapC = gap[1] - G.gapA;
	const std::vector<Pose> middle = gripperPoses(0.6f);
	const float C = cosf(0.6f), S = sinf(0.6f);
	for (int b = 7; b < 13; ++b)
	{
		const int i = b - 7;
		V3 v[3];
		for (int k = 0; k < 3; ++k)
			v[k] = pose[k][b].p + rotate(pose[k][b].q, v3(scene::kCom + 3 * b));
		fit(v, G.la[i], G.lb[i], G.lc[i]);
		G.mass[i] = scene::kMass[b];
		//	R I R'
		const float* I = scene::kInertia + 6 * b;
		const V3 X = xAxis(middle[b].q), Y = yAxis(middle[b].q), Z = zAxis(middle[b].q);
		const V3 x = I[0] * X + I[3] * Y + I[4] * Z, y = I[3] * X + I[1] * Y + I[5] * Z, z = I[4] * X + I[5] * Y + I[2] * Z;
		G.inertia[0] += x.x * X.x + y.x * Y.x + z.x * Z.x;
		G.inertia[1] += x.y * X.y + y.y * Y.y + z.y * Z.y;
		G.inertia[2] += x.z * X.z + y.z * Y.z + z.z * Z.z;
		G.inertia[3] += x.x * X.y + y.x * Y.y + z.x * Z.y;
		G.inertia[4] += x.x * X.z + y.x * Y.z + z.x * Z.z;
		G.inertia[5] += x.y * X.z + y.y * Y.z + z.y * Z.z;
		//	the finger joint moves it: its translation, its turning (not the fingertips'), its armature
		const V3 rate = C * G.lc[i] - S * G.lb[i];
		const bool turns = b != tips[0] && b != tips[1];
		G.jointInertia += G.mass[i] * dot(rate, rate) + (turns ? I[2] : 0.f) + scene::kArmature[b - 1];
	}
	return G;
}

//	Points of the nut's thread (both flanks, near the tip and near the groove; its two ends), and of the bolt's end.
static std::vector<float4> nutPoints()
{
	constexpr int kAround = 12;  // a turn
	constexpr float kPi2 = 6.28318530718f, kNutGroove = 0.007853f, kHalfWidth = 0.4202f;  // [pitches] at the groove
	auto width = [&](float r) { return kHalfWidth * (r - kNutTip) / (kNutGroove - kNutTip); };
	std::vector<float4> v;
	for (int side = -1; side <= 1; side += 2)
		for (float r : {kNutTip + 0.00002f, kBoltCrest - 0.00003f})  // (where the flanks of two threads end on each other)
			for (int n = -3 * kAround; n < 20 * kAround; ++n)
			{
				const float t = kPi2 * n / kAround, z = P * (n / float(kAround) + kNutPhase + side * width(r));
				if (z >= kNutLow && z <= kNutHigh)
					v.push_back(make_float4(r * cosf(t), kSqueeze * r * sinf(t), z, 0));
			}
	for (float z : {kNutLow, kNutHigh})
		for (float r : {0.00645f, 0.0069f, 0.00735f})
			for (int n = 0; n < 24; ++n)
			{
				float u = z / P - n / 24.f - kNutPhase;
				u -= rintf(u);
				if (fabsf(u) <= width(r))
					v.push_back(make_float4(r * cosf(kPi2 * n / 24), kSqueeze * r * sinf(kPi2 * n / 24), z, 0));
			}
	return v;
}
static std::vector<float4> boltPoints()
{
	constexpr float kPi2 = 6.28318530718f;
	std::vector<float4> v;
	for (int n = 0; n < 16; ++n)
		v.push_back(make_float4(kChamfer * cosf(kPi2 * n / 16), kChamfer * sinf(kPi2 * n / 16), kBoltEnd, 0));
	const float top = kBoltEnd - (kBoltCrest - kChamfer);  // the crest's last turn below the chamfer
	for (int n = 0; n < 16; ++n)
	{
		const float z = top - P * n / 16, t = kPi2 * (z / P - 0.5f);
		v.push_back(make_float4(kBoltCrest * cosf(t), kBoltCrest * sinf(t), z, 0));
	}
	//	Where the chamfer cuts the thread's flanks, from the bolt's end out to the crest: a nut that hasn't found the
	//	thread rests on these two edges (the upper flank's goes once around the bolt, the lower one's a quarter).
	for (int side = 1; side >= -1; side -= 2)
		for (int n = 0, count = side > 0 ? 36 : 12; n < count; ++n)
		{
			const float r = kChamfer + 0.00002f + (kBoltCrest - kChamfer - 0.00002f) * n / (count - 1), z = kBoltEnd - (r - kChamfer);
			const float u = side * (kFlank * (r - kBoltRoot) - kFacets / 0.8660254f) / P, t = kPi2 * (z / P - u);
			v.push_back(make_float4(r * cosf(t), r * sinf(t), z, 0));
		}
	for (float4& p : v)
		p.w = std::min(kSectors - 1, std::max(0, int((atan2f(p.y, p.x) / kPi2 + 0.5f) * kSectors)));
	return v;
}
}  // namespace nutthread

using namespace nutthread;

ThreadWorld::ThreadWorld(int worlds, int most, cudaStream_t stream) : m_worlds(worlds), m_most(most), m_stream(stream)
{
	Gripper G = makeGripper();
	const std::vector<float4> nut = nutPoints(), bolt = boltPoints();
	if (nut.size() > kNutPointsMost || bolt.size() > kBoltPointsMost)
		throw std::runtime_error("too many points on the threads");
	G.nutPoints = int(nut.size());
	G.boltPoints = int(bolt.size());
	check(cudaMemcpyToSymbol(gGripper, &G, sizeof(G)), "the gripper");
	check(cudaMemcpyToSymbol(gNutPoints, nut.data(), nut.size() * sizeof(float4)), "the nut's points");
	check(cudaMemcpyToSymbol(gBoltPoints, bolt.data(), bolt.size() * sizeof(float4)), "the bolt's points");
	check(cudaMalloc(&m_counts, worlds * sizeof(Counts)), "the counts");
	check(cudaMemset(m_counts, 0, worlds * sizeof(Counts)), "the counts");
	check(cudaMalloc(&m_order, 2 * worlds * sizeof(int)), "the groups");
	check(cudaMalloc(&m_bins, kBins * sizeof(unsigned)), "the groups");
	std::vector<int> order(worlds);
	for (int w = 0; w < worlds; ++w)
		order[w] = w;
	check(cudaMemcpy(m_order, order.data(), worlds * sizeof(int), cudaMemcpyHostToDevice), "the groups");
}
ThreadWorld::~ThreadWorld()
{
	cudaFree(m_counts);
	cudaFree(m_kept);
	cudaFree(m_order);
	cudaFree(m_bins);
}

void ThreadWorld::sweep(const Pace& pace)
{
	m_pace = pace;
	m_pace.h = 0.01f / pace.substeps;
	if (pace.sweeps && !m_kept)
	{
		check(cudaMalloc(&m_kept, m_worlds * sizeof(Kept)), "the impulses");
		check(cudaMemset(m_kept, 0xff, m_worlds * sizeof(Kept)), "the impulses");  // (not a number: equal to no state)
	}
}

void ThreadWorld::group()
{
	constexpr int kBlock = 256;
	const int blocks = (m_worlds + kBlock - 1) / kBlock;
	int* keys = m_order + m_worlds;
	check(cudaMemsetAsync(m_bins, 0, kBins * sizeof(unsigned), m_stream), "the groups");
	costKernel<<<blocks, kBlock, 0, m_stream>>>(m_worlds, static_cast<const Counts*>(m_counts), m_bins, keys);
	startKernel<<<1, kBins / 8, 0, m_stream>>>(m_bins);
	orderKernel<<<blocks, kBlock, 0, m_stream>>>(m_worlds, keys, m_bins, m_order);
	check(cudaGetLastError(), "the groups");
}

void ThreadWorld::advance(WorldState* states, const WorldParams* params, const Command* commands, int ticks)
{
	constexpr int kBlock = 32;  // a warp a block: they do not wait for each other
	const int blocks = (m_worlds + kBlock - 1) / kBlock;
	Counts* counts = static_cast<Counts*>(m_counts);
	if (m_pace.sweeps)
		advanceKernel<true><<<blocks, kBlock, 0, m_stream>>>(m_worlds, m_order, states, params, commands, ticks, 0, counts, m_pace, static_cast<Kept*>(m_kept));
	else
		advanceKernel<false><<<blocks, kBlock, 0, m_stream>>>(m_worlds, m_order, states, params, commands, ticks, m_most, counts, m_pace, nullptr);
	check(cudaGetLastError(), "the physics");
	m_ticks = ticks;
}

std::vector<int> ThreadWorld::cycles()
{
	std::vector<Counts> c(m_worlds);
	std::vector<int> v;
	check(cudaStreamSynchronize(m_stream), "the physics");
	check(cudaMemcpy(c.data(), m_counts, c.size() * sizeof(Counts), cudaMemcpyDeviceToHost), "the counts");
	for (const Counts& k : c)
		v.push_back(k.cycles);
	return v;
}

ThreadTotals ThreadWorld::totals()
{
	std::vector<Counts> c(m_worlds);
	check(cudaStreamSynchronize(m_stream), "the physics");
	check(cudaMemcpy(c.data(), m_counts, c.size() * sizeof(Counts), cudaMemcpyDeviceToHost), "the counts");
	ThreadTotals t = {};
	for (const Counts& k : c)
	{
		t.steps += k.steps, t.cut += k.cut, t.contacts += k.contacts;
		t.mostSteps = std::max(t.mostSteps, k.mostSteps), t.mostContacts = std::max(t.mostContacts, k.mostContacts);
	}
	const double substeps = double(m_worlds) * std::max(m_ticks, 1) * kSubsteps;
	t.steps /= substeps, t.cut /= substeps, t.contacts /= substeps / kRefresh;
	return t;
}
