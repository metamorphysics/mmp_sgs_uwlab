#include "env.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

namespace
{
void check(cudaError_t e)
{
	if (e != cudaSuccess)
		throw std::runtime_error(std::string("Environment: ") + cudaGetErrorString(e));
}
constexpr int kBankRow = 34, kFamily = 33, kWindow = 100, kLevel = 1 + kFamilies, kSumThreads = 4096;

//	A slot's success rate over its last hundred episodes; 0.5 before its first.
__device__ __forceinline__ float rate(const EnvArrays& a, int slot)
{
	const int count = a.outcomes[slot];
	if (!count)
		return 0.5f;
	int ones = 0;
	for (int k = 0; k < 4; ++k)
		ones += __popc(a.history[4 * slot + k]);
	return float(ones) / min(count, a.window);
}

//	The source draws slots with probabilities softmax(log(w + eps) / 2), w = max(sqrt((s + eps)(1 - s + eps)), eps) of
//	the slot's success rate s: proportional to sqrt(w + eps) < 0.7073, so by rejection, without a table.
__device__ int sampleSlot(const EnvArrays& a, Random& random, bool uniform)
{
	constexpr float eps = 1e-4f;
	int slot = 0;
	for (int k = 0; k < 128; ++k)
	{
		slot = min(int(random.unit() * a.slots), a.slots - 1);
		if (uniform)
			break;
		if (a.focus)
		{
			//	Demonstrated states lie in the order of the time left: their rate is their neighbours' (sumKernel).
			const bool shown = int(a.bank[size_t(slot) * kBankRow + kFamily]) == 3;
			const float r = shown ? a.groupRate[slot / a.group] : rate(a, slot), x = 4 * r * (1 - r);
			if (random.unit() < fmaxf(x * sqrtf(x), shown && r < 0.5f ? 0.01f : 0.03f))
				break;
			continue;
		}
		const float s = rate(a, slot), w = fmaxf(sqrtf((s + eps) * (1 - s + eps)), eps);
		if (random.unit() * 0.7073f < sqrtf(w + eps))
			break;
	}
	return slot;
}

__device__ void sampleReset(const EnvArrays& a, int w, Random& random, float gravity, bool uniform, WorldState& s)
{
	const int slot = sampleSlot(a, random, uniform);
	a.slot[w] = slot;
	const float* b = a.bank + size_t(slot) * kBankRow;
	for (int j = 0; j < kJoints; ++j)
	{
		s.q[j] = b[j];
		s.qd[j] = 0;
	}
	for (int k = 0; k < 3; ++k)
	{
		s.nutP[k] = b[12 + k];
		s.boardP[k] = b[19 + k];
		s.boltP[k] = b[26 + k];
		s.nutV[k] = s.nutW[k] = 0;
	}
	for (int k = 0; k < 4; ++k)
	{
		s.nutQ[k] = b[15 + k];
		s.boardQ[k] = b[22 + k];
		s.boltQ[k] = b[29 + k];
	}
	WorldParams& p = a.params[w];
	for (int i = 0; i < kArm; ++i)
	{
		const float rest = dscene::kStaticFriction[i] * random.uniform(0.8f, 1.2f);
		p.armature[i] = dscene::kArmature[i] * random.uniform(0.8f, 1.2f);
		p.loss[i] = fminf(dscene::kDynamicRatio[i] * random.uniform(0.8f, 1.2f) * rest, rest);
		p.viscous[i] = dscene::kViscous[i] * random.uniform(0.8f, 1.2f);
	}
	for (int k = 0; k < 2; ++k)
	{
		p.kp[k] = (k ? 50.f : 1000.f) * random.uniform(0.8f, 1.2f);
		p.kd[k] = 2 * sqrtf(p.kp[k]) * random.uniform(0.8f, 1.2f);
	}
	const float ln2 = 0.69314718f;
	p.gripKp = 17.f * expf(random.uniform(-ln2, ln2));
	p.gripKd = 5.f * expf(random.uniform(-ln2, ln2));
	p.gravity = gravity;
}

__global__ void resetAllKernel(EnvArrays a, float gravity, bool uniform, bool staggered)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= a.n)
		return;
	Random random(a.random[w]);
	WorldState s;
	sampleReset(a, w, random, fmaxf(gravity, 0.f), uniform, s);
	a.remaining[w] = remaining(s);
	a.state[w] = s;
	a.age[w] = staggered ? int(random.unit() * *a.episodeSteps) : 0;
	a.returns[w] = 0;
	a.reset[w] = 1;
	a.level[w] = 0;
	a.episodes[w] = 0;
	for (int k = 0; k < kActions; ++k)
		a.action[w * kActions + k] = a.previous[w * kActions + k] = 0;
	a.random[w] = random.s;
	observe(s, a.action + w * kActions, a.obs + size_t(w) * a.obsRow);
}

__global__ void beginKernel(EnvArrays a)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= a.n)
		return;
	const float* act = a.actions + size_t(w) * a.actionRow;
	for (int k = 0; k < kActions; ++k)
	{
		a.previous[w * kActions + k] = a.action[w * kActions + k];
		a.action[w * kActions + k] = act[k];
	}
	a.command[w] = command(a.state[w].q, act);
}

//	The bank's success rates and the curriculum's mean level: sums in one launch, means in the next.
__global__ void sumKernel(EnvArrays a)
{
	const int threads = gridDim.x * blockDim.x, t = blockIdx.x * blockDim.x + threadIdx.x;
	const int slots = a.group, worlds = (a.n + threads - 1) / threads;
	float mine[kFamilies + 1] = {}, all = 0;
	const int first = t * slots, end = min(first + slots, a.slots);
	for (int s = first; s < end; ++s)
	{
		const float r = rate(a, s);
		mine[int(a.bank[size_t(s) * kBankRow + kFamily])] += r;
		all += r;
	}
	if (first < end)
		a.groupRate[t] = all / (end - first);
	for (int w = t * worlds; w < min((t + 1) * worlds, a.n); ++w)
		mine[kFamilies] += a.level[w];
	for (int k = 0; k <= kFamilies; ++k)
		if (mine[k] != 0)
			atomicAdd(a.sums + k, mine[k]);
}
__global__ void meanKernel(EnvArrays a, int f0, int f1, int f2, int f3)
{
	const int count[kFamilies] = {f0, f1, f2, f3};
	a.shared[0] = (a.sums[0] + a.sums[1] + a.sums[2]) / max(f0 + f1 + f2, 1);
	for (int k = 0; k < kFamilies; ++k)
		a.shared[1 + k] = a.sums[k] / max(count[k], 1);
	a.shared[kLevel] = a.sums[kFamilies] / a.n;
	for (int k = 0; k <= kFamilies; ++k)
		a.sums[k] = 0;
}

__global__ void endKernel(EnvArrays a, float gravity, bool uniform, float curriculumRate, bool firstOnly, float shape, float gamma, int giveUp, float wind)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= a.n)
		return;
	WorldState s = a.state[w];
	const float *act = a.action + w * kActions, *before = a.previous + w * kActions;
	const int age = ++a.age[w];
	bool blown = false, fast = false;
	float still = 0, size = 0, change = 0;
	for (int j = 0; j < kJoints; ++j)
	{
		blown |= !(fabsf(s.q[j]) < 100.f) || !(fabsf(s.qd[j]) < 1e6f);
		fast |= fabsf(s.qd[j]) > 2 * dscene::kSpeedLimit[j];
	}
	for (int k = 0; k < 3; ++k)
		blown |= !(fabsf(s.nutP[k]) < 1e3f) || !(fabsf(s.nutV[k]) < 1e6f) || !(fabsf(s.nutW[k]) < 1e6f);
	for (int k = 0; k < 4; ++k)
		blown |= !(fabsf(s.nutQ[k]) < 2.f);
	for (int j = 0; j < kArm; ++j)
		still += s.qd[j] * s.qd[j];
	for (int k = 0; k < kActions; ++k)
	{
		size += act[k] * act[k];
		change += (act[k] - before[k]) * (act[k] - before[k]);
	}
	bool success = false, lost = false;
	if (!blown)
	{
		success = progress(s).success;
		lost = s.nutP[0] < -0.2f || s.nutP[0] > 1.f || fabsf(s.nutP[1]) > 0.675f || s.nutP[2] < -0.1f || s.nutP[2] > 1.f;
	}
	const bool failed = blown || fast || lost;
	bool gone = false;
	if (giveUp && !failed && !success)
	{
		a.away[w] = dropped(s) ? a.away[w] + 1 : 0;
		gone = a.away[w] >= giveUp;
	}
	if (wind > 0 && !failed && !success)
		gone |= fabsf(s.q[kArm - 1]) > wind;
	const bool late = age >= *a.episodeSteps && !gone, done = success || failed || gone || late;
	const float reward = kStepTime * ((success ? 100.f : 0.f) - (failed ? 1.f : 0.f) - 1e-5f * fminf(size, 1e4f) -
									  1e-4f * fminf(change, 1e4f) - (blown ? 0.f : 1e-4f * fminf(still, 1e4f)));
	const float left = blown ? 0.f : remaining(s);
	a.rewards[w] = reward + shape * (a.remaining[w] - (success || failed || gone ? 0.f : gamma * left));
	a.remaining[w] = left;
	a.dones[w] = done;
	a.timeOuts[w] = late;
	a.returns[w] += reward;
	a.reset[w] = done;
	if (done)
	{
		Random random(a.random[w]);
		const int slot = a.slot[w], family = int(a.bank[size_t(slot) * kBankRow + kFamily]);
		const float add[] = {1.f, float(success), float(late), float(fast), float(lost || gone), float(blown), a.returns[w], float(age)};
		const bool counts = a.episodes[w]++ == 0;
		if (counts && a.endSlot)
		{
			a.endSlot[3 * w] = slot, a.endSlot[3 * w + 1] = age, a.endSlot[3 * w + 2] = success;
			a.endState[w] = s;
		}
		if (counts || !firstOnly)
		{
			for (int k = 0; k < 8; ++k)  // (in the order of Stat)
				if (add[k] != 0)
					atomicAdd(a.stats + k, add[k]);
			atomicAdd(a.stats + kEndedOf + family, 1.f);
			if (success)
				atomicAdd(a.stats + kSucceededOf + family, 1.f);
		}
		//	the curriculum's step, by the rates before this episode's outcome; then the outcome
		a.level[w] = clampf(a.level[w] + (a.shared[0] > 0.8f ? curriculumRate : -curriculumRate), 0.f, 10.f);
		const int at = atomicAdd(a.outcomes + slot, 1) % a.window;
		if (success)
			atomicOr(a.history + 4 * slot + at / 32, 1u << (at % 32));
		else
			atomicAnd(a.history + 4 * slot + at / 32, ~(1u << (at % 32)));
		sampleReset(a, w, random, gravity >= 0 ? gravity : 9.81f * a.shared[kLevel] * 0.1f, uniform, s);
		a.state[w] = s;
		a.remaining[w] = remaining(s);
		a.age[w] = a.away[w] = 0;
		a.returns[w] = 0;
		for (int k = 0; k < kActions; ++k)
			a.action[w * kActions + k] = a.previous[w * kActions + k] = 0;
		a.random[w] = random.s;
	}
	observe(s, a.action + w * kActions, a.obs + size_t(w) * a.obsRow);
}

__global__ void logKernel(EnvArrays a, const float* learner, float gravity)
{
	const int it = (*a.iteration)++;
	float* row = a.log + (it % kLogRows) * kLogRow;
	*row++ = it;
	for (int k = 0; k < kStats; ++k)
	{
		*row++ = a.stats[k];
		a.stats[k] = 0;
	}
	for (int k = 0; k <= kFamilies; ++k)
		*row++ = a.shared[k];
	*row++ = gravity >= 0 ? gravity : 9.81f * a.shared[kLevel] * 0.1f;
	for (int k = 0; k < kLearnerStats; ++k)
		*row++ = learner ? learner[k] : 0;
}

int blocksOf(int n) { return (n + 127) / 128; }
}  // namespace

template <class T>
T* Environment::make(size_t count)
{
	T* p = nullptr;
	check(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
	check(cudaMemset(p, 0, count * sizeof(T)));
	m_owned.push_back(p);
	return p;
}

Environment::Environment(int worlds, const EnvOptions& options, cudaStream_t s) : o(options), stream(s)
{
	std::ifstream in(o.bank, std::ios::binary);
	int shape[2] = {};
	in.read(reinterpret_cast<char*>(shape), sizeof(shape));
	if (!in || shape[0] <= 0 || shape[1] != kBankRow)
		throw std::runtime_error("no reset bank at " + o.bank + " (reference/export_bank.py)");
	std::vector<float> bank(size_t(shape[0]) * kBankRow);
	in.read(reinterpret_cast<char*>(bank.data()), bank.size() * sizeof(float));
	if (!in)
		throw std::runtime_error(o.bank + " is cut short");
	if (o.family >= 0)
	{
		std::vector<float> some;
		for (int k = 0; k < shape[0]; ++k)
			if (int(bank[size_t(k) * kBankRow + kFamily]) == o.family)
				some.insert(some.end(), bank.begin() + size_t(k) * kBankRow, bank.begin() + size_t(k + 1) * kBankRow);
		if (some.empty())
			throw std::runtime_error("no reset states of family " + std::to_string(o.family) + " in " + o.bank);
		bank.swap(some);
		shape[0] = int(bank.size() / kBankRow);
	}
	if (!o.bridge.empty())
	{
		std::ifstream more(o.bridge, std::ios::binary);
		int size[2] = {};
		more.read(reinterpret_cast<char*>(size), sizeof(size));
		if (!more || size[0] <= 0 || size[1] != kBankRow)
			throw std::runtime_error("no reset states at " + o.bridge + " (build/bridge)");
		bank.resize(size_t(shape[0] + size[0]) * kBankRow);
		more.read(reinterpret_cast<char*>(bank.data() + size_t(shape[0]) * kBankRow), std::streamsize(size_t(size[0]) * kBankRow * 4));
		if (!more)
			throw std::runtime_error(o.bridge + " is cut short");
		shape[0] += size[0];
	}
	for (int k = 0; k < shape[0]; ++k)
		++m_families[int(bank[size_t(k) * kBankRow + kFamily])];
	a.n = worlds;
	a.slots = shape[0];
	float* slots = make<float>(bank.size());
	check(cudaMemcpy(slots, bank.data(), bank.size() * sizeof(float), cudaMemcpyHostToDevice));
	a.bank = slots;
	a.state = make<WorldState>(worlds);
	a.params = make<WorldParams>(worlds);
	a.command = make<Command>(worlds);
	a.action = make<float>(size_t(worlds) * kActions);
	a.previous = make<float>(size_t(worlds) * kActions);
	a.returns = make<float>(worlds);
	a.remaining = make<float>(worlds);
	a.age = make<int>(worlds);
	a.slot = make<int>(worlds);
	a.away = make<int>(worlds);
	a.episodeSteps = make<int>(1);
	setEpisode(o.episodeSteps);
	a.reset = make<int>(worlds);
	a.episodes = make<int>(worlds);
	a.random = make<uint32_t>(worlds);
	a.level = make<float>(worlds);
	a.history = make<uint32_t>(size_t(a.slots) * 4);
	a.outcomes = make<int>(a.slots);
	a.focus = o.focus;
	a.window = o.focus ? std::min(o.focus, 128) : kWindow;
	a.group = (a.slots + kSumThreads - 1) / kSumThreads;
	a.groupRate = make<float>(kSumThreads);
	a.shared = make<float>(2 + kFamilies);
	a.sums = make<float>(1 + kFamilies);
	a.stats = make<float>(kStats);
	a.log = make<float>(size_t(kLogRows) * kLogRow);
	a.iteration = make<int>(1);

	//	what the source randomizes once, at the start: masses and frictions
	std::mt19937 g(o.seed);
	auto uniform = [&](float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(g); };
	m_params.resize(worlds);
	std::vector<uint32_t> seeds(worlds);
	for (int w = 0; w < worlds; ++w)
	{
		WorldParams& p = m_params[w];
		std::memset(&p, 0, sizeof(p));
		for (float& m : p.massScale)
			m = uniform(0.7f, 1.3f);
		p.nutMass = 0.03f * uniform(0.7f, 1.3f);
		p.muNut = uniform(0.1f, 1.f);
		p.muBolt = uniform(0.1f, 1.f);
		p.muBoard = uniform(0.1f, 1.f);
		p.muTable = uniform(0.2f, 1.f);
		seeds[w] = uint32_t(g());
	}
	check(cudaMemcpy(a.params, m_params.data(), m_params.size() * sizeof(WorldParams), cudaMemcpyHostToDevice));
	check(cudaMemcpy(a.random, seeds.data(), seeds.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

Environment::~Environment()
{
	cudaStreamSynchronize(stream);
	for (void* p : m_owned)
		cudaFree(p);
}

void Environment::buffers(const float* actions, int actionRow, float* obs, int obsRow, float* rewards, uint8_t* dones,
						  uint8_t* timeOuts)
{
	a.actions = actions;
	a.actionRow = actionRow;
	a.obs = obs;
	a.obsRow = obsRow;
	a.rewards = rewards;
	a.dones = dones;
	a.timeOuts = timeOuts;
}

void Environment::sharedRates()
{
	sumKernel<<<kSumThreads / 256, 256, 0, stream>>>(a);
	meanKernel<<<1, 1, 0, stream>>>(a, m_families[0], m_families[1], m_families[2], m_families[3]);
}
void Environment::resetAll()
{
	sharedRates();
	resetAllKernel<<<blocksOf(a.n), 128, 0, stream>>>(a, o.gravity, o.uniform, o.staggered);
	sharedRates();
}
void Environment::begin() { beginKernel<<<blocksOf(a.n), 128, 0, stream>>>(a); }
void Environment::end()
{
	endKernel<<<blocksOf(a.n), 128, 0, stream>>>(a, o.gravity, o.uniform, o.curriculumRate, o.firstOnly, o.shape, o.gamma, o.giveUp, o.wind);
	sharedRates();
}
void Environment::log(const float* learner) { logKernel<<<1, 1, 0, stream>>>(a, learner, o.gravity); }
std::vector<float> Environment::rows(int& count)
{
	std::vector<float> v(size_t(kLogRows) * kLogRow);
	check(cudaStreamSynchronize(stream));
	check(cudaMemcpy(&count, a.iteration, sizeof(int), cudaMemcpyDeviceToHost));
	check(cudaMemcpy(v.data(), a.log, v.size() * sizeof(float), cudaMemcpyDeviceToHost));
	return v;
}

void Environment::setEpisode(int steps)
{
	check(cudaStreamSynchronize(stream));
	check(cudaMemcpy(a.episodeSteps, &steps, sizeof(steps), cudaMemcpyHostToDevice));
}

void Environment::keepEnds()
{
	a.endSlot = make<int>(size_t(a.n) * 3);
	a.endState = make<WorldState>(a.n);
}

void Environment::ends(std::vector<int>& what, std::vector<WorldState>& states)
{
	what.resize(size_t(a.n) * 3);
	states.resize(a.n);
	check(cudaStreamSynchronize(stream));
	check(cudaMemcpy(what.data(), a.endSlot, what.size() * 4, cudaMemcpyDeviceToHost));
	check(cudaMemcpy(states.data(), a.endState, states.size() * sizeof(WorldState), cudaMemcpyDeviceToHost));
}

std::vector<int> Environment::slotOutcomes()
{
	std::vector<uint32_t> bits(size_t(a.slots) * 4);
	std::vector<int> count(a.slots), v;
	check(cudaStreamSynchronize(stream));
	check(cudaMemcpy(bits.data(), a.history, bits.size() * 4, cudaMemcpyDeviceToHost));
	check(cudaMemcpy(count.data(), a.outcomes, count.size() * 4, cudaMemcpyDeviceToHost));
	for (int s = 0; s < a.slots; ++s)
	{
		int ones = 0;
		for (int k = 0; k < 4; ++k)
			ones += __builtin_popcount(bits[4 * s + k]);
		v.push_back(count[s]), v.push_back(ones);
	}
	return v;
}
