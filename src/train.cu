// Trains the nut-threading policy: the physics (one thread a world, or stock Bullet 4), the task's kernels and mmp_ppo's PPO, a whole iteration in one
// CUDA graph. Or, with --evaluate 1, plays a checkpoint's mean actions at full gravity over evenly drawn reset states.
//   build/train --worlds 4096 --iterations 1000 --out runs/first
#include "bullet4_world.h"
#include "thread_world.h"
#include "env.h"
#include "bullet4/parallel/cuda_array.h"
#include "mmp_ppo.h"
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

namespace
{
volatile std::sig_atomic_t gStop = 0;
void check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
		throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Arguments
{
	std::map<std::string, std::string> given, defaults;
	Arguments(int argc, char** argv)
	{
		for (int i = 1; i < argc; i += 2)
		{
			if (std::strncmp(argv[i], "--", 2) || i + 1 >= argc)
				throw std::runtime_error(std::string("expected --name value at ") + argv[i]);
			given[argv[i] + 2] = argv[i + 1];
		}
	}
	std::string text(const std::string& name, const std::string& otherwise)
	{
		defaults[name] = otherwise;
		const auto it = given.find(name);
		return it == given.end() ? otherwise : it->second;
	}
	double number(const std::string& name, double otherwise)
	{
		std::ostringstream s;
		s << otherwise;
		return std::stod(text(name, s.str()));
	}
	void finish() const
	{
		for (const auto& g : given)
			if (!defaults.count(g.first))
			{
				std::string all;
				for (const auto& d : defaults)
					all += " --" + d.first + " " + d.second;
				throw std::runtime_error("no option --" + g.first + "; there are" + all);
			}
	}
};

std::vector<int> sizes(const std::string& list)
{
	std::vector<int> v;
	std::stringstream s(list);
	for (std::string part; std::getline(s, part, ',');)
		v.push_back(std::stoi(part));
	if (v.empty() || v.size() > MMP_PPO_MAX_HIDDEN)
		throw std::runtime_error("bad layer sizes: " + list);
	return v;
}

//	What a checkpoint holds: enough to go on training, and for tools/export_policy.py to read the actor.
struct Checkpoint
{
	std::vector<int> hidden, dims;       // dims: mmp_ppo_dims'
	std::vector<long long> layout;       // offsets of the weights and biases, the actor's layers then the critic's
	std::vector<float> params, m, v, norm;
	float stepRate[2] = {};
	double normCount = 0;
	int iteration = 0;

	template <class T>
	static void put(std::ofstream& f, const std::vector<T>& x)
	{
		const int64_t n = int64_t(x.size());
		f.write(reinterpret_cast<const char*>(&n), 8);
		f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(n * sizeof(T)));
	}
	template <class T>
	static void get(std::ifstream& f, std::vector<T>& x)
	{
		int64_t n = 0;
		f.read(reinterpret_cast<char*>(&n), 8);
		if (!f || n < 0 || n > (int64_t(1) << 30))
			throw std::runtime_error("a damaged checkpoint");
		x.resize(size_t(n));
		f.read(reinterpret_cast<char*>(x.data()), std::streamsize(n * sizeof(T)));
	}
	void write(const std::string& path) const
	{
		{
			std::ofstream f(path + ".part", std::ios::binary);
			f.write("NUTPPO01", 8);
			put(f, hidden), put(f, dims), put(f, layout), put(f, params), put(f, norm), put(f, m), put(f, v);
			f.write(reinterpret_cast<const char*>(&normCount), 8);
			f.write(reinterpret_cast<const char*>(stepRate), 8);
			f.write(reinterpret_cast<const char*>(&iteration), 4);
			if (!f)
				throw std::runtime_error("cannot write " + path);
		}
		std::filesystem::rename(path + ".part", path);
	}
	void read(const std::string& path)
	{
		std::ifstream f(path, std::ios::binary);
		char magic[8] = {};
		f.read(magic, 8);
		if (!f || std::memcmp(magic, "NUTPPO01", 8))
			throw std::runtime_error("no checkpoint at " + path);
		get(f, hidden), get(f, dims), get(f, layout), get(f, params), get(f, norm), get(f, m), get(f, v);
		f.read(reinterpret_cast<char*>(&normCount), 8);
		f.read(reinterpret_cast<char*>(stepRate), 8);
		f.read(reinterpret_cast<char*>(&iteration), 4);
		if (!f)
			throw std::runtime_error(path + " is cut short");
	}
};

void require(int ok, const char* what)
{
	if (!ok)
		throw std::runtime_error(std::string("mmp_ppo: ") + what + " failed");
}

Checkpoint snapshot(const mmp::Ppo& ppo, const std::vector<int>& hidden, int iteration)
{
	Checkpoint c;
	c.hidden = hidden;
	c.dims.assign(16, 0);
	c.dims.resize(size_t(mmp_ppo_dims(ppo.handle(), c.dims.data())));
	c.layout.assign(4 * (hidden.size() + 1), 0);
	mmp_ppo_layout(ppo.handle(), c.layout.data());
	c.params = ppo.get_params();
	c.m.resize(c.params.size());
	c.v.resize(c.params.size());
	require(mmp_ppo_get_optim(ppo.handle(), c.m.data(), c.v.data(), c.stepRate), "get_optim");
	c.norm.resize(3 * size_t(c.dims[0]));
	require(mmp_ppo_get_norm(ppo.handle(), c.norm.data(), &c.normCount), "get_norm");
	c.iteration = iteration;
	return c;
}

//	PyTorch's initial linear layers; the actor's last layer gives the means and, from its biases alone at first, the
//	standard deviations.
std::vector<float> initialParams(const mmp::Ppo& ppo, const std::vector<int>& hidden, float std0, float grip, uint64_t seed)
{
	int d[16] = {};
	mmp_ppo_dims(ppo.handle(), d);
	const int AP = d[3], AO = d[9], layers = int(hidden.size()) + 1;
	std::vector<long long> at(4 * size_t(layers), 0);
	mmp_ppo_layout(ppo.handle(), at.data());
	std::vector<float> flat(size_t(ppo.num_params()), 0.f);
	std::mt19937 g{uint32_t(seed)};
	for (int net = 0; net < 2; ++net)
		for (int l = 0; l < layers; ++l)
		{
			const int in = l ? hidden[l - 1] : kObservation;
			const int row = l + 1 < layers ? hidden[l] : net ? 1 : AO, out = l + 1 < layers ? hidden[l] : net ? 1 : kActions;
			const long long w = at[2 * (net * layers + l)], b = at[2 * (net * layers + l) + 1];
			std::uniform_real_distribution<float> u(-1 / std::sqrt(float(in)), 1 / std::sqrt(float(in)));
			for (int r = 0; r < in; ++r)
				for (int c = 0; c < out; ++c)
					flat[size_t(w) + size_t(r) * row + c] = u(g);
			for (int c = 0; c < out; ++c)
				flat[size_t(b) + c] = u(g);
			if (!net && l + 1 == layers)
				for (int c = 0; c < AP; ++c)
					flat[size_t(b) + AP + c] = c < kActions ? std::log(std0) : 0.f;
			if (!net && l + 1 == layers)
				flat[size_t(b) + 6] = grip;
		}
	return flat;
}

template <class T>
T* onDevice(size_t n)
{
	T* p = nullptr;
	check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
	check(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
	return p;
}

//	A captured graph of what `body` enqueues on the stream.
template <class Body>
cudaGraphExec_t capture(cudaStream_t stream, Body body)
{
	cudaGraph_t graph = nullptr;
	cudaGraphExec_t exec = nullptr;
	check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin capture");
	b4_CapturedStreamRef() = stream;
	body();
	b4_CapturedStreamRef() = 0;
	check(cudaStreamEndCapture(stream, &graph), "end capture");
	size_t nodes = 0;
	check(cudaGraphGetNodes(graph, nullptr, &nodes), "graph nodes");
	check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
	check(cudaGraphDestroy(graph), "destroy graph");
	std::printf("one CUDA graph: %zu nodes\n", nodes);
	return exec;
}

//	Demonstrations as the rollout: random rows of them for the policy to see, and what the script did there.
__global__ void lessonKernel(int n, int rows, const float* lessons, uint32_t seed, float* obs, int obsRow, float* labels, int actRow)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	Random r(seed * 7919u + w);
	r.next();
	const float* x = lessons + size_t(min(rows - 1, int(r.unit() * rows))) * (kObservation + kActions);
	for (int k = 0; k < obsRow; ++k)
		obs[size_t(w) * obsRow + k] = k < kObservation ? x[k] : 0.f;
	for (int k = 0; k < actRow; ++k)
		labels[size_t(w) * actRow + k] = k < kActions ? x[kObservation + k] : 0.f;
}

//	Teaches the actor's means the demonstrations (build/bridge writes them): mmp_ppo's imitation, no physics.
void clone(const std::string& path, int updates, float rate, MmpPpoConfig cfg, const std::vector<int>& hidden, mmp::Ppo& student, float std0,
		   uint64_t seed, float* obs, float* rewards, uint8_t* dones, uint8_t* timeOuts, float* actions, cudaStream_t stream)
{
	std::ifstream in(path, std::ios::binary);
	int shape[2] = {};
	in.read(reinterpret_cast<char*>(shape), 8);
	if (!in || shape[1] != kObservation + kActions)
		throw std::runtime_error("no demonstrations at " + path);
	std::vector<float> host(size_t(shape[0]) * shape[1]);
	in.read(reinterpret_cast<char*>(host.data()), std::streamsize(host.size() * 4));
	const double t0 = now();
	const int worlds = cfg.num_envs, steps = cfg.num_steps_per_env;
	const MmpPpoBufferDims row = mmp_ppo_buffer_dims(cfg.obs_actor_dim, 0, cfg.act_dim);
	float *lessons = onDevice<float>(host.size()), *labels = onDevice<float>(size_t(worlds) * steps * row.act_row);
	check(cudaMemcpy(lessons, host.data(), host.size() * 4, cudaMemcpyHostToDevice), "the demonstrations");
	cfg.adaptive_lr = 0;
	cfg.learning_rate = rate;
	cfg.epochs = 2;
	mmp::Ppo ppo(cfg, seed, obs, rewards, dones, timeOuts, actions);
	MmpPpoCurriculum c = mmp_ppo_curriculum_default();
	c.imitation_mode = MMP_PPO_IMITATION_HUBER;
	c.labels = labels;
	c.labels_stride = row.act_row;
	c.lr_decay_iters = updates;
	ppo.set_curriculum(c);
	const std::vector<float> fresh = initialParams(ppo, hidden, std0, 0, seed);
	ppo.set_params(fresh);
	const Checkpoint blank = snapshot(ppo, hidden, 0);
	float loss[16] = {}, episodes[4] = {};
	for (int k = -1; k < updates; ++k)  // (the first only for the normalizer)
	{
		ppo.begin_iter(stream);
		for (int t = 0; t < steps; ++t)
		{
			lessonKernel<<<(worlds + 127) / 128, 128, 0, stream>>>(worlds, shape[0], lessons, uint32_t((k + 1) * steps + t + 1), obs, row.obs_row,
																   labels + size_t(t) * worlds * row.act_row, row.act_row);
			ppo.act(t, stream);
			ppo.process(t, stream);
		}
		ppo.returns(stream);
		ppo.update(stream);
		if (k < 0)
		{
			check(cudaStreamSynchronize(stream), "cloning");
			ppo.set_params(fresh);
			require(mmp_ppo_set_optim(ppo.handle(), blank.m.data(), blank.v.data(), blank.stepRate), "set_optim");
		}
		else if (k % 100 == 99 || k + 1 == updates)
		{
			require(mmp_ppo_read(ppo.handle(), loss, episodes), "read");
			std::printf("cloned %d steps of demonstrations, update %d: %.1f s, loss %.4f, lr %.1e\n", shape[0], k + 1, now() - t0, loss[1], loss[0]);
			std::fflush(stdout);
		}
	}
	const Checkpoint learned = snapshot(ppo, hidden, 0);
	student.set_params(learned.params);
	require(mmp_ppo_set_norm(student.handle(), learned.norm.data(), &learned.normCount), "set_norm");
	check(cudaFree(lessons), "cudaFree"), check(cudaFree(labels), "cudaFree");
	check(cudaMemset(obs, 0, size_t(worlds) * row.obs_row * 4), "cudaMemset");
}

int run(int argc, char** argv)
{
	Arguments arg(argc, argv);
	const int worlds = int(arg.number("worlds", 4096)), steps = int(arg.number("steps", 32));
	const int iterations = int(arg.number("iterations", 100)), every = int(arg.number("log_every", 10));
	const int saveEvery = int(arg.number("save_every", 500));
	const double until = arg.number("until", 2);  // (go on until this share of the nuts that began in the air is threaded)
	const uint32_t seed = uint32_t(arg.number("seed", 1));
	const std::string out = arg.text("out", "runs/last"), from = arg.text("checkpoint", ""), dump = arg.text("dump", ""),
					  ends = arg.text("ends", ""),    // (a file for how each world's first episode ended)
					  slots = arg.text("slots", "");  // (a file for each reset state's episodes and successes)
	const bool evaluate = arg.number("evaluate", 0) != 0, graph = arg.number("graph", 1) != 0;
	const bool stages = arg.number("stages", 0) != 0;
	std::vector<int> hidden = sizes(arg.text("hidden", "512,256,128,64"));

	EnvOptions eo;
	eo.bank = arg.text("bank", "data/reset_bank.bin");
	eo.bridge = arg.text("bridge", "");
	eo.shape = float(arg.number("shape", 0));
	eo.focus = int(arg.number("focus", 0));
	eo.giveUp = int(arg.number("give_up", 0));
	eo.wind = float(arg.number("wind", 0));
	eo.gamma = float(arg.number("gamma", 0.99));
	eo.seed = seed;
	eo.gravity = float(arg.number("gravity", evaluate ? 9.81 : -1));
	eo.uniform = arg.number("uniform", evaluate) != 0;
	eo.staggered = !evaluate;
	eo.firstOnly = evaluate;
	eo.episodeSteps = int(arg.number("episode", kEpisodeSteps));
	eo.curriculumRate = float(arg.number("curriculum_rate", 1));

	//	The physics: "thread", one GPU thread a world (thread_world.cuh), or "bullet", stock Bullet 4.
	const std::string engine = arg.text("engine", "thread");
	if (engine != "thread" && engine != "bullet")
		throw std::runtime_error("--engine is thread or bullet");
	const int newton = int(arg.number("newton", 20));
	//	Gauss-Seidel sweeps a substep up to the update `newton_from`, Newton's method after it; 0: Newton's all along
	Pace pace;
	pace.sweeps = int(arg.number("sweeps", 0));
	pace.substeps = int(arg.number("sweep_substeps", pace.substeps));
	pace.looks = int(arg.number("looks", pace.looks));
	pace.inertia = float(arg.number("nut_inertia", pace.inertia));
	const int newtonFrom = int(arg.number("newton_from", 1e9));
	Bullet4Options bo;
	bo.substeps = int(arg.number("substeps", bo.substeps));
	bo.compoundPairs = int(arg.number("compound_pairs", bo.compoundPairs));
	bo.contacts = int(arg.number("contacts", bo.contacts));

	MmpPpoConfig cfg = mmp_ppo_config_default();
	cfg.num_envs = worlds;
	cfg.num_steps_per_env = steps;
	//	(Padded with zeros to a multiple of 8, the networks' input rows: mmp_ppo's direct minibatches write rows of a
	//	multiple of 4 and read them as rows of a multiple of 8, so any other width scrambles the observations.)
	cfg.obs_actor_dim = (kObservation + 7) / 8 * 8;
	cfg.obs_critic_dim = 0;
	cfg.act_dim = kActions;
	cfg.epochs = int(arg.number("epochs", 5));
	cfg.minibatches = int(arg.number("minibatches", 4));
	cfg.bf16 = cfg.epi = int(arg.number("bf16", 1));
	cfg.obs_norm_mode = MMP_PPO_NORM_PER_ITER;
	cfg.std_mode = MMP_PPO_STD_HETEROSCEDASTIC_LOG;  // (patches/: rsl_rl's std_type "log", as the source's)
	cfg.learning_rate = float(arg.number("lr", 1e-4));
	cfg.adaptive_lr = int(arg.number("adaptive", 1));
	cfg.desired_kl = float(arg.number("kl", 0.01));
	cfg.entropy_coef = float(arg.number("entropy", 6e-3));
	cfg.value_loss_coef = 1;
	cfg.clipped_value = 1;
	cfg.clip_param = 0.2f;
	cfg.gamma = eo.gamma;
	cfg.lam = float(arg.number("lambda", 0.95));
	cfg.max_grad_norm = 1;
	cfg.std_min = float(arg.number("std_min", 1e-3));
	cfg.std_max = float(arg.number("std_max", 1e6));
	cfg.obs_clip = float(arg.number("obs_clip", 10));
	const std::string lessons = arg.text("clone", "");  // demonstrations to start from
	const int cloneUpdates = int(arg.number("clone_updates", 500)), criticFirst = int(arg.number("critic_warmup", 0));
	const float criticRate = float(arg.number("critic_lr", 0));  // the critic's own learning rate; 0: the actor's
	const float cloneRate = float(arg.number("clone_lr", 1e-3));
	const bool warmUp = arg.number("warm_up", from.empty()) != 0;
	const bool direct = arg.number("direct", cfg.bf16) != 0;
	const bool playNoise = arg.number("play_noise", 0) != 0;  // --evaluate with the training's random actions
	const float std0 = float(arg.number("std", 1));
	const float grip = float(arg.number("grip", 0));  // the gripper action's bias at first (< 0: closed)
	arg.finish();
	if (steps * kTicks % 2)
		throw std::runtime_error("an odd number of ticks an iteration");

	Checkpoint start;
	if (!from.empty())
	{
		start.read(from);
		hidden = start.hidden;
	}
	else if (evaluate)
		throw std::runtime_error("--evaluate needs a --checkpoint");
	cfg.num_actor_hidden = cfg.num_critic_hidden = int(hidden.size());
	for (size_t k = 0; k < hidden.size(); ++k)
		cfg.actor_hidden[k] = cfg.critic_hidden[k] = hidden[k];

	cudaStream_t stream = nullptr;
	check(cudaStreamCreate(&stream), "stream");
	const MmpPpoBufferDims row = mmp_ppo_buffer_dims(cfg.obs_actor_dim, 0, cfg.act_dim);
	float *obs = onDevice<float>(size_t(worlds) * row.obs_row), *actions = onDevice<float>(size_t(worlds) * row.act_row);
	float* rewards = onDevice<float>(worlds);
	uint8_t *dones = onDevice<uint8_t>(worlds), *timeOuts = onDevice<uint8_t>(worlds);

	const double t0 = now();
	Environment env(worlds, eo, stream);
	if (!ends.empty())
		env.keepEnds();
	env.buffers(actions, row.act_row, obs, row.obs_row, rewards, dones, timeOuts);
	std::unique_ptr<Bullet4World> bullet;
	std::unique_ptr<ThreadWorld> threads;
	if (engine == "bullet")
		bullet = std::make_unique<Bullet4World>(worlds, env.hostParams().data(), bo, stream);
	else
		threads = std::make_unique<ThreadWorld>(worlds, newton, stream);
	if (threads)
		threads->sweep(pace);
	mmp::Ppo ppo(cfg, seed, obs, rewards, dones, timeOuts, actions);
	if (direct && !evaluate)
	{
		MmpPpoCurriculum c = mmp_ppo_curriculum_default();
		c.ordered_minibatches = MMP_PPO_DIRECT;
		c.critic_warmup_iters = criticFirst;
		c.critic_lr = criticRate;
		ppo.set_curriculum(c);
	}
	int first = 0;
	if (from.empty())
	{
		ppo.set_params(initialParams(ppo, hidden, std0, grip, seed));
		if (!lessons.empty())
		{
			clone(lessons, cloneUpdates, cloneRate, cfg, hidden, ppo, std0, seed, obs, rewards, dones, timeOuts, actions, stream);
			std::filesystem::create_directories(out);
			snapshot(ppo, hidden, 0).write(out + "/000000.ckpt");
			if (iterations == 0)
				return 0;
		}
	}
	else
	{
		const Checkpoint mine = snapshot(ppo, hidden, 0);
		if (mine.layout != start.layout || mine.dims[0] != start.dims[0] || mine.params.size() != start.params.size())
			throw std::runtime_error("the checkpoint's networks are laid out differently");
		ppo.set_params(start.params);
		require(mmp_ppo_set_optim(ppo.handle(), start.m.data(), start.v.data(), start.stepRate), "set_optim");
		require(mmp_ppo_set_norm(ppo.handle(), start.norm.data(), &start.normCount), "set_norm");
		first = start.iteration;
	}
	if (evaluate)
		ppo.set_mode(!playNoise, false);

	const EnvArrays& a = env.arrays();
	env.resetAll();
	if (bullet)
		bullet->load(a.state, a.params, nullptr);
	check(cudaStreamSynchronize(stream), "reset");
	const float* learner = static_cast<const float*>(mmp_ppo_stats_ptr(ppo.handle()));

	double spent[4] = {};  // acting, physics, the task, learning (--stages 1: eager, waiting after each)
	auto lap = [&](int which, double& t)
	{
		if (!stages)
			return;
		check(cudaStreamSynchronize(stream), "stage");
		const double t1 = now();
		spent[which] += t1 - t;
		t = t1;
	};
	auto iteration = [&]
	{
		double t = now();
		ppo.begin_iter(stream);
		for (int k = 0; k < steps; ++k)
		{
			ppo.act(k, stream);
			lap(0, t);
			env.begin();
			if (threads)
			{
				threads->group();
				threads->advance(a.state, a.params, a.command, kTicks);
			}
			else
			{
				for (int tick = 0; tick < kTicks; ++tick)
					bullet->tick(a.command, a.params);
				bullet->store(a.state);
			}
			lap(1, t);
			env.end();
			if (bullet)
				bullet->load(a.state, a.params, a.reset);
			lap(2, t);
			ppo.process(k, stream);
			lap(0, t);
		}
		if (!evaluate)
		{
			ppo.returns(stream);
			ppo.update(stream);
		}
		env.log(learner);
		lap(3, t);
	};

	std::printf("%d worlds, %d steps, observation %d, networks", worlds, steps, kObservation);
	for (int h : hidden)
		std::printf(" %d", h);
	std::printf(", %s%s; set up in %.1f s\n", cfg.bf16 ? "BF16" : "TF32", direct ? ", direct minibatches" : "", now() - t0);
	Checkpoint fresh;
	if (warmUp && !evaluate)
		fresh = snapshot(ppo, hidden, first);
	iteration();
	check(cudaStreamSynchronize(stream), "the first iteration");
	if (warmUp && !evaluate)
	{
		//	The normalizer learns only after an iteration's updates, so the first one trains on raw observations, some of
		//	them in the hundreds. Keep what the normalizer has seen, take back what the networks have learned.
		ppo.set_params(fresh.params);
		require(mmp_ppo_set_optim(ppo.handle(), fresh.m.data(), fresh.v.data(), fresh.stepRate), "set_optim");
	}
	int count[4] = {};
	if (bullet)
		bullet->counts(count);
	size_t freeBytes = 0, allBytes = 0;
	cudaMemGetInfo(&freeBytes, &allBytes);
	if (threads)
	{
		const ThreadTotals c = threads->totals();
		std::printf("the first iteration's last step: %.2f Newton steps a substep (most %d, cut short %.3f%%), %.1f contacts (most %d)", c.steps,
					c.mostSteps, 100 * c.cut, c.contacts, c.mostContacts);
	}
	else
		std::printf("the first iteration's last tick: %d pairs, %d %d %d", count[0], count[1], count[2], count[3]);
	std::printf("; %.1f GB in use on the GPU\n", (allBytes - freeBytes) / 1e9);
	std::fflush(stdout);
	cudaGraphExec_t exec = nullptr;
	if (graph && !stages)
		exec = capture(stream, iteration);

	std::signal(SIGINT, [](int) { gStop = 1; });
	std::signal(SIGTERM, [](int) { gStop = 1; });
	std::filesystem::create_directories(out);
	std::ofstream csv;
	if (!evaluate)
	{
		std::ofstream(out + "/options.txt") << [&]
		{
			std::string s;
			for (const auto& d : arg.defaults)
				s += "--" + d.first + " " + (arg.given.count(d.first) ? arg.given[d.first] : d.second) + "\n";
			return s;
		}();
		csv.open(out + "/log.csv");
		csv << "seconds,iteration,ended,succeeded,timed_out,abnormal,out_of_bounds,blown_up,return,length,ended0,ended1,ended2,ended3,"
			   "succeeded0,succeeded1,succeeded2,succeeded3,bank,bank0,bank1,bank2,bank3,gravity,lr,surrogate,value,entropy,adam,std,std_sum,kl\n";
	}

	std::fill(spent, spent + 4, 0.);
	const int total = evaluate ? (eo.episodeSteps + steps - 1) / steps : iterations;  // (the first has been done)
	int seen = 0;
	double sums[kStats] = {}, sumsAll[kStats] = {};
	const double begun = now();
	double last = begun;
	int done = 0, saved = 0;
	for (bool stop = false; done < total && !stop;)
	{
		if (threads && pace.sweeps && first + done >= newtonFrom)
		{
			check(cudaStreamSynchronize(stream), "the change of solver");
			pace.sweeps = 0;
			threads->sweep(pace);
			if (exec)
			{
				check(cudaGraphExecDestroy(exec), "the change of solver");
				exec = capture(stream, iteration);
			}
			std::printf("update %d: Newton's method from here on\n", first + done);
		}
		if (exec)
			check(cudaGraphLaunch(exec, stream), "launch");
		else
			iteration();
		++done;
		stop = gStop;
		if (done % every && done != total && !stop)
			continue;
		int upTo = 0;
		const std::vector<float> rows = env.rows(upTo);
		const double t = now();
		std::fill(sums, sums + kStats, 0.);
		const float* r = nullptr;
		for (int k = std::max(seen, upTo - kLogRows); k < upTo; ++k)
		{
			r = rows.data() + size_t(k % kLogRows) * kLogRow;
			for (int j = 0; j < kStats; ++j)
				sums[j] += r[1 + j], sumsAll[j] += r[1 + j];
			if (csv.is_open())
			{
				csv << t - begun << ',' << first + int(r[0]);
				for (int j = 1; j < 1 + kStats + 2 + kFamilies + 8; ++j)
					csv << ',' << r[j];
				csv << '\n';
			}
		}
		csv.flush();
		const float *bank = r + 1 + kStats, *l = bank + 2 + kFamilies;
		const double ended = std::max(sums[kEnded], 1.);
		if (!evaluate)
			std::printf("%6d %7.1f s %8.0f steps/s | success %5.1f%% (%5.1f %5.1f %5.1f %5.1f) bank %.3f | g %.2f | return %7.3f len %5.1f | "
						"fast %.2f%% lost %.2f%% blown %.2f%% | lr %.1e std %.3f kl %.4f value %.4f\n",
						first + done, t - begun, double(worlds) * steps * (upTo - seen - (seen ? 0 : 1)) / (t - last),
						100 * sums[kSucceeded] / ended, 100 * sums[kSucceededOf] / std::max(sums[kEndedOf], 1.),
						100 * sums[kSucceededOf + 1] / std::max(sums[kEndedOf + 1], 1.),
						100 * sums[kSucceededOf + 2] / std::max(sums[kEndedOf + 2], 1.),
						100 * sums[kSucceededOf + 3] / std::max(sums[kEndedOf + 3], 1.), bank[0], bank[1 + kFamilies], sums[kReturn] / ended,
						sums[kLength] / ended, 100 * sums[kAbnormal] / ended, 100 * sums[kOutOfBounds] / ended,
						100 * sums[kBlownUp] / ended, l[0], l[5], l[7], l[2]);
		if (!evaluate && sums[kEndedOf] >= 1000 && sums[kSucceededOf] >= until * sums[kEndedOf])
			stop = true;
		std::fflush(stdout);
		seen = upTo;
		last = now();
		if (!evaluate && (done - saved >= saveEvery || done == total || stop))
		{
			saved = done;
			char name[64];
			std::snprintf(name, sizeof(name), "/%06d.ckpt", first + done);
			snapshot(ppo, hidden, first + done).write(out + name);
			last = now();
		}
	}
	if (stages)
		std::printf("a step: acting %.2f ms, physics %.2f ms, the task %.2f ms; learning %.1f ms an iteration\n",
					1e3 * spent[0] / done / steps, 1e3 * spent[1] / done / steps, 1e3 * spent[2] / done / steps, 1e3 * spent[3] / done);
	if (!ends.empty())
	{
		std::vector<int> what;
		std::vector<WorldState> states;
		env.ends(what, states);
		std::ofstream f(ends, std::ios::binary);
		const int head[2] = {worlds, int(sizeof(WorldState) / 4)};
		f.write(reinterpret_cast<const char*>(head), 8);
		f.write(reinterpret_cast<const char*>(what.data()), std::streamsize(what.size() * 4));
		f.write(reinterpret_cast<const char*>(states.data()), std::streamsize(states.size() * sizeof(WorldState)));
	}
	if (!slots.empty())
	{
		const std::vector<int> v = env.slotOutcomes();
		std::ofstream(slots, std::ios::binary).write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * 4));
	}
	if (evaluate && !dump.empty())
	{
		//	what the policy does with some observations, for tools/export_policy.py --check
		ppo.act(0, stream);
		check(cudaStreamSynchronize(stream), "the dump");
		std::vector<float> x(size_t(worlds) * row.obs_row), y(size_t(worlds) * row.act_row);
		check(cudaMemcpy(x.data(), obs, x.size() * 4, cudaMemcpyDeviceToHost), "the dump");
		check(cudaMemcpy(y.data(), actions, y.size() * 4, cudaMemcpyDeviceToHost), "the dump");
		const int head[3] = {worlds, int(row.obs_row), int(row.act_row)};
		std::ofstream f(dump, std::ios::binary);
		f.write(reinterpret_cast<const char*>(head), sizeof(head));
		f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(x.size() * 4));
		f.write(reinterpret_cast<const char*>(y.data()), std::streamsize(y.size() * 4));
	}
	if (evaluate)
	{
		const char* family[] = {"nut in the grasp, in the air", "assembled", "grasped at the start"};
		std::printf("%.0f episodes, one a world: success %.2f%%, timed out %.2f%%, fast joints %.2f%%, lost nuts %.2f%%, blown up %.2f%%\n",
					sumsAll[kEnded], 100 * sumsAll[kSucceeded] / sumsAll[kEnded], 100 * sumsAll[kTimedOut] / sumsAll[kEnded],
					100 * sumsAll[kAbnormal] / sumsAll[kEnded], 100 * sumsAll[kOutOfBounds] / sumsAll[kEnded],
					100 * sumsAll[kBlownUp] / sumsAll[kEnded]);
		for (int k = 0; k < 3; ++k)
			std::printf("  %-30s %6.2f%% of %.0f\n", family[k], 100 * sumsAll[kSucceededOf + k] / std::max(sumsAll[kEndedOf + k], 1.),
						sumsAll[kEndedOf + k]);
	}
	if (exec)
		cudaGraphExecDestroy(exec);
	return 0;
}
}  // namespace

int main(int argc, char** argv)
{
	try
	{
		return run(argc, argv);
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr, "train: %s\n", e.what());
		return 1;
	}
}
