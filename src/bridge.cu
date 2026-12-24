// Reset states on the way from the source's grasped nuts to threaded ones: a reverse curriculum from demonstrations.
//   build/bridge data/reset_bank.bin data/train_bank.bin [states] [seed]
// A nut in the grip sits up to 3 cm beside the hand's axis, so turning it on the spot takes a circle of the arm, and the
// joints' friction swallows any action below about 1: noise does not find that. Here a script that knows the model does
// it, with the task's own seven actions in the port's physics (Newton's method, full gravity), from the source's own
// reset states. At full gravity a nut of those that start in the gripper falls out of it before it can close, there as
// here; so the script fetches it from the board: over it, across two of its sides, down, close (a nut on its edge is
// toppled first); then straighten it over the bolt, lower it, press and turn until the thread holds. Moments of its
// successful runs become reset states (family 3), next to the source's: the assembled ones as they are, the grasped ones
// as they are 0.6 s later, when the nut has fallen. The policy never sees an action of the script, and is judged on the
// source's states alone.
#include "env.h"
#include "thread_world.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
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
constexpr int kRow = 34, kSteps = 159, kStages = 5;

//	Where the nut is: beside the bolt's axis, over its goal's height, tilted [mm, mm, degrees]; the script's state.
struct Place
{
	float side, height, tilt;
	int phase, since;
};
enum Phase
{
	kGrip,      // stay, close the gripper
	kCarry,     // over the bolt, straight
	kThread,    // lower, press, turn
	kOver,      // the open gripper over a nut that lies flat, across two of its sides
	kDown,      // around it
	kBeside,    // the closed gripper beside a nut that stands on its edge
	kTopple     // through its upper half
};
//	The turn that takes the hand's axes to these: half the sum of the crosses, sin(angle) about the axis.
__device__ V3 turnTo(V3 x, V3 y, V3 x1, V3 y1)
{
	return 0.5f * (cross(x, x1) + cross(y, y1) + cross(cross(x, y), cross(x1, y1)));
}

__global__ void scriptKernel(int n, const WorldState* s, const WorldParams* params, Place* place, float* action, int step)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	const ArmPose a = armPose(s[w].q);
	const Q4 nut = q4(s[w].nutQ), bolt = q4(s[w].boltQ);
	const V3 c = v3(s[w].nutP) + rotate(nut, v3(0, 0, 0.019156f)), up = zAxis(bolt), nutX = xAxis(nut);
	V3 axis = zAxis(nut);
	if (dot(axis, up) < 0)
		axis = -1.f * axis;
	const V3 r = c - v3(s[w].boltP);
	const float height = dot(r, up) - 0.019156f;
	const V3 aside = r - dot(r, up) * up, lean = cross(axis, up);
	Place& p = place[w];
	const auto enter = [&](int phase) { p.phase = phase, p.since = 0; };
	if (step == 0)
		enter(kGrip);
	else
		++p.since;
	p.side = 1e3f * length(aside), p.height = 1e3f * height;
	p.tilt = 57.29578f * acosf(fminf(dot(axis, up), 1.f));
	//	the middle between the fingertips: x away from the wrist, y the way they close
	V3 tip;
	Q4 tipQ;
	fingertips(a, tip, tipQ);
	const V3 x = xAxis(tipQ), y = yAxis(tipQ), off = c - tip, fromBolt = p.side > 1 ? (1e3f / p.side) * aside : v3(1, 0, 0);
	const bool far = dot(off, off) > 0.035f * 0.035f, flat = p.tilt < 62;
	const float finger = s[w].q[6];
	//	(what follows is one step of the state machine; then the motion the state asks for)
	if (p.phase == kGrip && p.since >= 7)
		enter(kCarry);
	if ((p.phase == kCarry || p.phase == kThread) && far && p.side > 3)
		enter(flat ? kOver : kBeside);
	if (p.phase == kCarry && p.side < 0.6f && p.tilt < 1.5f)
		enter(kThread);
	if (p.phase == kThread && p.side > 2.5f)
		enter(kCarry);
	if (p.phase == kBeside && flat)
		enter(kOver);
	if ((p.phase == kOver || p.phase == kDown) && !flat && p.since > 3)
		enter(kBeside);
	V3 v = v3(0, 0, 0), turn = v3(0, 0, 0);
	bool closed = true;
	if (p.phase == kCarry || p.phase == kThread)
	{
		//	the nut's motion as wished; the wrist's
		turn = 5.f * lean;
		if (height > 0.024f || p.side < 2.5f)
			v = -6.f * aside;
		if (p.phase == kCarry)
			v += clampf(6.f * (0.0263f - height), -0.15f, 0.15f) * up;
		else
		{
			v += clampf(4.f * (0.0215f - height), -0.05f, -0.004f) * up;
			turn += (height < 0.0232f ? -1.8f : 0.f) * up;
		}
	}
	else if (p.phase == kOver || p.phase == kDown)
	{
		//	of the sides' three directions the one across from a near bolt, else the nearest to the hand's
		V3 best = y;
		float score = -2;
		for (int k = 0; k < 3; ++k)
		{
			const float angle = 1.04719755f * k;
			V3 d = cosf(angle) * nutX + sinf(angle) * cross(axis, nutX);
			if (dot(d, y) < 0)
				d = -1.f * d;
			const float mine = p.side < 75 ? -fabsf(dot(d, fromBolt)) : dot(d, y);
			if (mine > score)
				score = mine, best = d;
		}
		turn = 5.f * turnTo(x, y, -1.f * axis, best);
		closed = false;
		const V3 aim = c + (p.phase == kOver ? 0.045f : 0.0045f) * axis, to = aim - tip;
		const V3 beside = to - dot(to, up) * up;
		v = 6.f * to;
		if (p.phase == kOver && length(beside) > 0.02f && dot(to, up) > -0.02f)
			v = 6.f * dot(to, up) * up + 3.f * beside;
		const float skew = length(turn) / 5.f;
		if (p.phase == kOver && length(to) < 0.006f && skew < 0.08f && finger < 0.15f)
			enter(kDown);
		else if (p.phase == kDown && (length(to) < 0.0025f || p.since > 12))
			enter(kGrip), v = turn = v3(0, 0, 0), closed = true;
	}
	else if (p.phase == kBeside || p.phase == kTopple)
	{
		V3 along = axis - dot(axis, up) * up;
		along = (1 / fmaxf(length(along), 1e-3f)) * along;
		if (dot(along, off) < 0)
			along = -1.f * along;
		//	(not into the bolt, and not from its side)
		if (p.side < 60 && dot(along, fromBolt) < -0.3f)
			along = -1.f * along;
		const V3 across = cross(up, along), wide = dot(across, y) < 0 ? -1.f * across : across;
		turn = 5.f * turnTo(x, y, -1.f * up, wide);
		const V3 to = c - (p.phase == kBeside ? 0.045f : -0.03f) * along + 0.017f * up - tip;
		const V3 beside = to - dot(to, up) * up;
		const bool high = length(beside) > 0.012f && p.phase == kBeside;
		v = 6.f * (high ? to + 0.045f * up : to);
		if (p.phase == kTopple)
			v = (0.25f / fmaxf(length(to), 0.02f)) * to;
		if (p.phase == kBeside && length(to) < 0.006f && finger > 0.6f)
			enter(kTopple);
		else if (p.phase == kTopple && (length(to) < 0.01f || p.since > 8))
			enter(kBeside);
	}
	const bool carrying = p.phase == kCarry || p.phase == kThread;
	const float speed = length(v), spin = length(turn);
	if (speed > 0.3f)
		v = (0.3f / speed) * v;
	if (spin > 2.f)
		turn = (2.f / spin) * turn;
	//	the wrist's, the joints', the force that takes against damping and friction, and the action that gives it
	const WorldParams& q = params[w];
	const V3 wrist = v + cross(turn, a.p[5] - (carrying ? c : tip));
	float m[6][7];
	for (int i = 0; i < 6; ++i)
	{
		const V3 l = cross(a.z[i], a.p[5] - a.p[i]);
		m[0][i] = l.x, m[1][i] = l.y, m[2][i] = l.z, m[3][i] = a.z[i].x, m[4][i] = a.z[i].y, m[5][i] = a.z[i].z;
	}
	float jacobian[6][6];
	for (int i = 0; i < 36; ++i)
		jacobian[i / 6][i % 6] = m[i / 6][i % 6];
	auto solve = [&]
	{
		for (int k = 0; k < 6; ++k)
		{
			int best = k;
			for (int i = k + 1; i < 6; ++i)
				if (fabsf(m[i][k]) > fabsf(m[best][k]))
					best = i;
			for (int j = k; j < 7; ++j)
			{
				const float t = m[k][j];
				m[k][j] = m[best][j], m[best][j] = t;
			}
			const float pivot = fabsf(m[k][k]) > 1e-4f ? m[k][k] : 1e-4f;
			for (int i = 0; i < 6; ++i)
				if (i != k)
				{
					const float f = m[i][k] / pivot;
					for (int j = k; j < 7; ++j)
						m[i][j] -= f * m[k][j];
				}
			for (int j = k; j < 7; ++j)
				m[k][j] /= pivot;
		}
	};
	m[0][6] = wrist.x, m[1][6] = wrist.y, m[2][6] = wrist.z, m[3][6] = turn.x, m[4][6] = turn.y, m[5][6] = turn.z;
	solve();
	float rub[6];
	for (int i = 0; i < 6; ++i)
		rub[i] = q.loss[i] * m[i][6] / (fabsf(m[i][6]) + 0.003f) + q.viscous[i] * m[i][6];
	for (int i = 0; i < 6; ++i)
	{
		for (int j = 0; j < 6; ++j)
			m[i][j] = jacobian[j][i];
		m[i][6] = rub[i];
	}
	solve();
	const V3 dp = (1.f / q.kp[0]) * (v3(m[0][6], m[1][6], m[2][6]) + q.kd[0] * wrist);
	const V3 dr = (1.f / q.kp[1]) * (v3(m[3][6], m[4][6], m[5][6]) + q.kd[1] * turn);
	float* act = action + w * kActions;
	put(act, 50.f * dp);
	act[3] = 50.f * dr.x, act[4] = 50.f * dr.y, act[5] = 5.f * dr.z, act[6] = closed ? -1 : 1;
	for (int k = 0; k < 6; ++k)
		act[k] = clampf(act[k], -30.f, 30.f);
}
__global__ void gravityKernel(int n, WorldParams* p, float g)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w < n)
		p[w].gravity = g;
}
__global__ void seeKernel(int n, const WorldState* s, const float* lastAction, float* o)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w < n)
		observe(s[w], lastAction + w * kActions, o + w * kObservation);
}
__global__ void moveKernel(int n, const WorldState* s, const float* action, Command* c)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w < n)
		c[w] = command(s[w].q, action + w * kActions);
}

int main(int argc, char** argv)
{
	if (argc < 3)
		return std::fprintf(stderr, "usage: bridge reset_bank.bin bridge_bank.bin [states] [seed] [gravity] [rounds] [floating steps] [demonstrations.bin]\n"), 1;
	const int want = argc > 3 ? std::atoi(argv[3]) : 32768, seed = argc > 4 ? std::atoi(argv[4]) : 1, n = 8192;
	const float weight = argc > 5 ? std::atof(argv[5]) : 9.81f;
	std::ifstream in(argv[1], std::ios::binary);
	int shape[2] = {};
	in.read(reinterpret_cast<char*>(shape), 8);
	std::vector<float> bank(size_t(shape[0]) * kRow);
	in.read(reinterpret_cast<char*>(bank.data()), std::streamsize(bank.size() * 4));
	if (!in || shape[1] != kRow)
		return std::fprintf(stderr, "no reset bank at %s\n", argv[1]), 1;
	std::vector<int> grasped;
	for (int k = 0; k < shape[0]; ++k)
		if (bank[size_t(k) * kRow + 33] != 1)
			grasped.push_back(k);
	cudaStream_t stream;
	check(cudaStreamCreate(&stream));
	EnvOptions eo;
	eo.bank = argv[1];
	eo.gravity = 9.81f;
	eo.seed = uint32_t(seed);
	Environment env(n, eo, stream);
	float *actions, *none;
	uint8_t* flags;
	Place* place;
	check(cudaMalloc(&actions, n * kActions * 4));
	check(cudaMalloc(&none, n * 64 * 4));
	check(cudaMalloc(&flags, n));
	check(cudaMalloc(&place, n * sizeof(Place)));
	env.buffers(actions, kActions, none, 64, none, flags, flags);
	const EnvArrays& a = env.arrays();
	ThreadWorld world(n, 20, stream);
	std::mt19937 g(seed);
	std::vector<float> found;
	int tried[3] = {}, threaded[3] = {}, stages[kStages] = {};
	std::vector<int> labels;  // (each demonstrated state's stage, and the steps from it until the nut is on the thread)
	std::vector<float> landed;  // the source's grasped states once the nut has fallen: 0.6 s later
	std::vector<std::vector<WorldState>> film(kSteps + 1, std::vector<WorldState>(n));
	std::vector<std::vector<Place>> places(kSteps + 1, std::vector<Place>(n));
	std::vector<int> row(n);
	//	What the policy would have seen and what the script did, for train --clone.
	const char* lessons = argc > 8 ? argv[8] : nullptr;
	float *seen = nullptr, *before = nullptr;
	std::vector<float> looks, moves, taught;
	if (lessons)
	{
		check(cudaMalloc(&seen, size_t(n) * kObservation * 4));
		check(cudaMalloc(&before, size_t(n) * kActions * 4));
		looks.resize(size_t(kSteps + 1) * n * kObservation), moves.resize(size_t(kSteps + 1) * n * kActions);
	}
	const int float_ = argc > 7 ? std::atoi(argv[7]) : 0;  // steps without gravity at first
	const int rounds = argc > 6 ? std::atoi(argv[6]) : 8;
	for (int round = 0; int(found.size() / kRow) < want && round < rounds; ++round)
	{
		env.resetAll();  // (new gains, frictions)
		std::vector<WorldState>& s = film[0];
		check(cudaStreamSynchronize(stream));
		for (int w = 0; w < n; ++w)
		{
			row[w] = grasped[size_t(g()) % grasped.size()];
			const float* b = &bank[size_t(row[w]) * kRow];
			WorldState& o = s[w];
			std::memset(&o, 0, sizeof(o));
			std::memcpy(o.q, b, 12 * 4);
			std::memcpy(o.nutP, b + 12, 12), std::memcpy(o.nutQ, b + 15, 16);
			std::memcpy(o.boardP, b + 19, 12), std::memcpy(o.boardQ, b + 22, 16);
			std::memcpy(o.boltP, b + 26, 12), std::memcpy(o.boltQ, b + 29, 16);
		}
		check(cudaMemcpy(a.state, s.data(), n * sizeof(WorldState), cudaMemcpyHostToDevice));
		for (int k = 0; k <= kSteps; ++k)
		{
			if (lessons)
			{
				if (k)
					check(cudaMemcpyAsync(before, actions, size_t(n) * kActions * 4, cudaMemcpyDeviceToDevice, stream));
				else
					check(cudaMemsetAsync(before, 0, size_t(n) * kActions * 4, stream));
			}
			scriptKernel<<<(n + 127) / 128, 128, 0, stream>>>(n, a.state, a.params, place, actions, k);
			if (lessons)
			{
				seeKernel<<<(n + 127) / 128, 128, 0, stream>>>(n, a.state, before, seen);
				check(cudaMemcpyAsync(&looks[size_t(k) * n * kObservation], seen, size_t(n) * kObservation * 4, cudaMemcpyDeviceToHost, stream));
				check(cudaMemcpyAsync(&moves[size_t(k) * n * kActions], actions, size_t(n) * kActions * 4, cudaMemcpyDeviceToHost, stream));
			}
			check(cudaMemcpyAsync(places[k].data(), place, n * sizeof(Place), cudaMemcpyDeviceToHost, stream));
			check(cudaMemcpyAsync(film[k].data(), a.state, n * sizeof(WorldState), cudaMemcpyDeviceToHost, stream));
			if (k == 0 || k == float_)
				gravityKernel<<<(n + 127) / 128, 128, 0, stream>>>(n, a.params, k < float_ ? 0.f : weight);
			moveKernel<<<(n + 127) / 128, 128, 0, stream>>>(n, a.state, actions, a.command);
			world.group();
			world.advance(a.state, a.params, a.command, kTicks);
		}
		check(cudaStreamSynchronize(stream));
		for (int w = 0; w < n; ++w)
		{
			const float* b = &bank[size_t(row[w]) * kRow];
			const int family = int(b[33]);
			++tried[family];
			if (float_ == 0 && landed.size() < size_t(grasped.size()) * kRow)
			{
				//	(with the hand where it was: the script's first steps are the gripper's closing)
				const WorldState& o = film[6][w];
				const size_t at = landed.size();
				landed.insert(landed.end(), b, b + kRow);
				std::memcpy(&landed[at], o.q, 12 * 4);
				std::memcpy(&landed[at + 12], o.nutP, 12), std::memcpy(&landed[at + 15], o.nutQ, 16);
			}
			int end = 0;  // the thread holds: 1.2 mm down
			for (int k = 1; k <= kSteps && !end; ++k)
				if (places[k][w].side < 1 && places[k][w].height < 21.1f && places[k][w].height > 15)
					end = k;
			if (!end)
				continue;
			++threaded[family];
			for (int k = 0; lessons && k <= std::min(kSteps, end + 25); ++k)
			{
				const size_t at = size_t(k) * n + w;
				taught.insert(taught.end(), &looks[at * kObservation], &looks[at * kObservation] + kObservation);
				taught.insert(taught.end(), &moves[at * kActions], &moves[at * kActions] + kActions);
			}
			//	A moment each from five stretches of the time that is left until the nut is on the thread: a policy learns
			//	them from the last to the first, and none may be thin. (The third is the hardest: the nut lies on the bolt's
			//	end and needs up to a whole turn.)
			int of[kStages] = {}, at_[kStages] = {};
			for (int k = std::min(kSteps, end + 25); k >= 3; --k)
			{
				const int left = end - k, stage = left < 0 ? 0 : left < 12 ? 1 : left < 30 ? 2 : left < 60 ? 3 : 4;
				if (g() % uint32_t(++of[stage]) == 0)
					at_[stage] = k;
			}
			for (int stage = 0; stage < kStages && int(found.size() / kRow) < want; ++stage)
			{
				if (!of[stage])
					continue;
				++stages[stage];
				const WorldState& o = film[at_[stage]][w];
				const size_t at = found.size();
				found.insert(found.end(), b, b + kRow);
				std::memcpy(&found[at], o.q, 12 * 4);
				//	The hand turns the nut with the last wrist joint alone, up to its limit. A whole turn less is the same
				//	pose, and does not teach to wind the wrist up: what a policy finds from there ends at the limit.
				found[at + 5] = std::remainder(found[at + 5], 6.2831853f);
				std::memcpy(&found[at + 12], o.nutP, 12), std::memcpy(&found[at + 15], o.nutQ, 16);
				found[at + 33] = 3;
				labels.push_back(stage), labels.push_back(end - at_[stage]);
			}
		}
		if (round == 0)
			for (int family : {0, 2})
			{
				int count[7][4] = {};
				for (int w = 0; w < n; ++w)
					if (int(bank[size_t(row[w]) * kRow + 33]) == family)
					{
						const Place& p = places[kSteps][w];
						++count[p.phase][p.side < 1 && p.height < 21.1f ? 0 : p.tilt < 12 ? 1 : p.tilt < 62 ? 2 : 3];
					}
				std::printf("the end: phase (grip carry thread over down beside topple): threaded, flat, leaning, on edge\n");
				for (auto& c : count)
					std::printf("   %5d %5d %5d %5d\n", c[0], c[1], c[2], c[3]);
				std::printf("from family %d, step: held (no more than 12 cm over the thread, 6 beside), on the axis, threaded [%%]; median beside, height, tilt\n", family);
				for (int k = 0; k <= kSteps; k += 15)
				{
					int all = 0, held = 0, on = 0, in = 0;
					std::vector<float> x[3];
					for (int w = 0; w < n; ++w)
						if (int(bank[size_t(row[w]) * kRow + 33]) == family)
						{
							const Place& p = places[k][w];
							++all, held += p.height > 19 && p.side < 60, on += p.side < 1 && p.height < 30, in += p.side < 1 && p.height < 21.1f && p.height > 10;
							x[0].push_back(p.side), x[1].push_back(p.height), x[2].push_back(p.tilt);
						}
					for (auto& v : x)
						std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
					std::printf("  %3d: %5.1f %5.1f %5.1f;  %5.1f %5.1f %5.1f\n", k, 100. * held / all, 100. * on / all, 100. * in / all, x[0][x[0].size() / 2], x[1][x[1].size() / 2], x[2][x[2].size() / 2]);
				}
			}
	}
	if (lessons)
	{
		const int columns = kObservation + kActions, shape[2] = {int(taught.size() / columns), columns};
		std::ofstream f(lessons, std::ios::binary);
		f.write(reinterpret_cast<const char*>(shape), 8);
		f.write(reinterpret_cast<const char*>(taught.data()), std::streamsize(taught.size() * 4));
		std::printf("%d steps of demonstrations\n", shape[0]);
	}
	const int demonstrated = int(found.size() / kRow);
	std::ofstream out(argv[2], std::ios::binary);
	std::printf("states on the thread %d, up to 1.2 s before %d, 3 s %d, 6 s %d, earlier %d\n", stages[0], stages[1], stages[2], stages[3], stages[4]);
	{
		//	in the order of the time left, so that the sampler can judge a state by its neighbours (EnvOptions::focus)
		std::vector<int> order(demonstrated + 0u);
		std::iota(order.begin(), order.end(), 0);
		std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return labels[2 * x + 1] < labels[2 * y + 1]; });
		std::vector<float> f(found.size());
		std::vector<int> l(labels.size());
		for (int k = 0; k < demonstrated; ++k)
		{
			std::memcpy(&f[size_t(k) * kRow], &found[size_t(order[k]) * kRow], kRow * 4);
			l[2 * k] = labels[2 * order[k]], l[2 * k + 1] = labels[2 * order[k] + 1];
		}
		found.swap(f), labels.swap(l);
	}
	std::ofstream(argv[2] + std::string(".labels"), std::ios::binary).write(reinterpret_cast<const char*>(labels.data()), std::streamsize(labels.size() * 4));
	//	A whole bank for training: the source's assembled states, its grasped ones after the fall, the demonstrations.
	for (int k = 0; k < shape[0]; ++k)
		if (bank[size_t(k) * kRow + 33] == 1)
			found.insert(found.end(), &bank[size_t(k) * kRow], &bank[size_t(k) * kRow] + kRow);
	found.insert(found.end(), landed.begin(), landed.end());
	std::printf("and %zu after the fall\n", landed.size() / kRow);
	const int head[2] = {int(found.size() / kRow), kRow};
	out.write(reinterpret_cast<const char*>(head), 8);
	out.write(reinterpret_cast<const char*>(found.data()), std::streamsize(found.size() * 4));
	for (int family : {0, 2})
		std::printf("family %d: %d of %d threaded\n", family, threaded[family], tried[family]);
	std::printf("%d demonstrated states, %d in all\n", demonstrated, head[0]);
	return 0;
}
