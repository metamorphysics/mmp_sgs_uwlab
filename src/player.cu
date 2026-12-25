#include "player.h"
#include "env.h"
#include "net.cuh"
#include "thread_world.h"
#include <algorithm>
#include <stdexcept>

const char* const kStartNames[kStarts] = {"in the hand, away from the bolt", "on the bolt or just above it", "in the hand, above the bolt"};

namespace
{
void check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
		throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
struct Noise
{
	bool on = false;
	float least = 0.05f, most = 10;
	unsigned seed = 1;
};
//	The training's limits of its noise, from the options it left beside the checkpoint.
Noise noiseOf(const PlayOptions& o)
{
	Noise n;
	n.on = o.noise;
	n.seed = o.seed;
	const size_t slash = o.policy.find_last_of('/');
	std::ifstream f((slash == std::string::npos ? std::string() : o.policy.substr(0, slash + 1)) + "options.txt");
	for (std::string name, value; f >> name;)
	{
		std::getline(f, value);
		if (name == "--std_min")
			n.least = std::stof(value);
		if (name == "--std_max")
			n.most = std::stof(value);
	}
	return n;
}

__global__ void playKernel(int n, const WorldState* s, const float* net, const float* last, float* action, Noise noise, int step)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	float x[kNetWidth];
	const int half = runNet(net, s[w], last + w * kActions, x) / 2;
	Random random(noise.seed + 2654435761u * unsigned(step) + 40503u * unsigned(w));
	random.next();
	for (int i = 0; i < kActions; ++i)
	{
		float a = x[i];
		if (noise.on && half > kActions)
		{
			const float size = sqrtf(-2 * logf(1 - random.unit()));
			a += clampf(expf(x[half + i]), noise.least, noise.most) * size * cosf(6.28318530718f * random.unit());
		}
		action[w * kActions + i] = a;
	}
}

EnvOptions taskOf(const PlayOptions& o, bool evaluation)
{
	EnvOptions e;
	e.bank = o.bank;
	e.seed = o.seed;
	e.gravity = o.gravity;
	e.uniform = true;
	e.staggered = false;
	e.family = o.start;
	e.firstOnly = evaluation;
	return e;
}

//	The robots, their task, their physics, their policy.
struct Cell
{
	int n, steps = 0, device = 0;
	cudaStream_t stream = nullptr;
	Noise noise;
	std::unique_ptr<Environment> env;
	std::unique_ptr<ThreadWorld> world;
	float *net = nullptr, *actions = nullptr, *obs = nullptr, *rewards = nullptr;
	uint8_t *dones = nullptr, *timeOuts = nullptr;

	Cell(const PlayOptions& o, bool evaluation) : n(o.robots), noise(noiseOf(o))
	{
		if (n < 1)
			throw std::runtime_error("no robots");
		check(cudaGetDevice(&device), "the GPU");
		check(cudaStreamCreate(&stream), "a stream");
		net = onGpu(readNet(o.policy));
		check(cudaMalloc(&actions, size_t(n) * kActions * 4), "the actions");
		check(cudaMalloc(&obs, size_t(n) * kObservation * 4), "the observations");
		check(cudaMalloc(&rewards, size_t(n) * 4), "the rewards");
		check(cudaMalloc(&dones, n), "the episodes' ends");
		check(cudaMalloc(&timeOuts, n), "the episodes' ends");
		env = std::make_unique<Environment>(n, taskOf(o, evaluation), stream);
		env->buffers(actions, kActions, obs, kObservation, rewards, dones, timeOuts);
		world = std::make_unique<ThreadWorld>(n, 20, stream);
		env->resetAll();
	}
	~Cell()
	{
		use();
		cudaStreamSynchronize(stream);
		world.reset();
		env.reset();
		for (void* p : {(void*)net, (void*)actions, (void*)obs, (void*)rewards, (void*)dones, (void*)timeOuts})
			cudaFree(p);
		cudaStreamDestroy(stream);
	}
	Cell(const Cell&) = delete;
	void use() const { cudaSetDevice(device); }  // (a window may have another GPU for its pictures)
	void act()
	{
		const EnvArrays& a = env->arrays();
		playKernel<<<(n + 127) / 128, 128, 0, stream>>>(n, a.state, net, a.action, actions, noise, steps++);
		env->begin();
	}
	void advance(int ticks)
	{
		const EnvArrays& a = env->arrays();
		world->advance(a.state, a.params, a.command, ticks);
	}
	void wait() const { check(cudaStreamSynchronize(stream), "the robots"); }
	template <class T>
	void read(std::vector<T>& to, const T* from) const
	{
		check(cudaMemcpy(to.data(), from, to.size() * sizeof(T), cudaMemcpyDeviceToHost), "reading");
	}
};
}  // namespace

struct Evaluation::Table
{
	Cell cell;
	explicit Table(const PlayOptions& o) : cell(o, true) {}
};
Evaluation::Evaluation(const PlayOptions& options) : t(std::make_unique<Table>(options)) {}
Evaluation::~Evaluation() = default;
bool Evaluation::step()
{
	if (m_steps >= kEpisodeSteps)
		return false;
	Cell& c = t->cell;
	c.use();
	c.act();
	c.world->group();
	c.advance(kTicks);
	c.env->end();
	c.wait();
	return ++m_steps < kEpisodeSteps;
}
float Evaluation::done() const { return float(m_steps) / kEpisodeSteps; }
Score Evaluation::score()
{
	Cell& c = t->cell;
	c.use();
	c.wait();
	std::vector<float> v(kStats);
	c.read(v, static_cast<const float*>(c.env->arrays().stats));  // (all there are: nothing calls Environment::log)
	auto whole = [&](int k) { return int(v[k] + 0.5f); };
	Score s;
	s.episodes = whole(kEnded), s.succeeded = whole(kSucceeded), s.timedOut = whole(kTimedOut);
	s.fast = whole(kAbnormal), s.lost = whole(kOutOfBounds), s.blown = whole(kBlownUp);
	for (int k = 0; k < kStarts; ++k)
		s.episodesOf[k] = whole(kEndedOf + k), s.succeededOf[k] = whole(kSucceededOf + k);
	s.meanSeconds = kStepTime * v[kLength] / std::max(s.episodes, 1);
	return s;
}

namespace
{
struct Frame
{
	V3 p;
	Q4 q;
};
//	The robot's bodies from its joints.
void bodies(const float* q, Frame* f)
{
	f[0] = {v3(0, 0, 0), q4(0, 0, 0, 1)};
	for (int b = 1; b <= kJoints; ++b)
	{
		const Frame& up = f[scene::kParent[b]];
		f[b].p = up.p + rotate(up.q, v3(scene::kJointTranslation + 3 * b));
		f[b].q = normalized(up.q * q4(scene::kJointRotation + 4 * b) * aboutZ(scene::kJointAxisZ[b] * q[b - 1]));
	}
}
Frame frameOf(const WorldState& s, int thing)
{
	if (thing == kNutThing)
		return {v3(s.nutP), q4(s.nutQ)};
	if (thing == kBoltThing)
		return {v3(s.boltP), q4(s.boltQ)};
	if (thing == kBoardThing)
		return {v3(s.boardP), q4(s.boardQ)};
	Frame f[kJoints + 1];
	bodies(s.q, f);
	return f[thing];
}

//	A tick's push on a point of the arm (a link's; the gripper's bodies count as the last link): the joints' velocities
//	change by M^-1 J' times the impulse. M as in bullet4_world.cu: good enough for a hand that pulls.
void push(WorldState& s, int link, V3 at, V3 to, float newtons)
{
	Frame f[kJoints + 1];
	bodies(s.q, f);
	const int last = std::min(link, kArm);
	double M[kArm][kArm + 1] = {};
	V3 z[kArm], J[kArm];
	for (int i = 0; i < kArm; ++i)
	{
		const int b = i + 1;
		z[i] = zAxis(f[b].q);
		J[i] = b <= last ? cross(z[i], at - f[b].p) : v3(0, 0, 0);
		M[i][i] += scene::kArmature[i];
		const float m = scene::kMass[b] + (i == 5 ? 0.19f : 0.f);  // (with the fingers)
		const V3 c = f[b].p + rotate(f[b].q, v3(scene::kCom + 3 * b));
		const float spin = (scene::kInertia[6 * b] + scene::kInertia[6 * b + 1] + scene::kInertia[6 * b + 2]) / 3;
		for (int j = 0; j <= i; ++j)
			for (int k = 0; k <= i; ++k)
				M[j][k] += m * dot(cross(z[j], c - f[j + 1].p), cross(z[k], c - f[k + 1].p)) + spin * dot(z[j], z[k]);
	}
	V3 v = v3(0, 0, 0);
	for (int i = 0; i < kArm; ++i)
		v += s.qd[i] * J[i];
	//	a spring and a damper, implicit in the velocity as if 2 kg were at the point (it is more), and no stronger than asked
	constexpr float mass = 2, k = 3000, c = 150, h = kTick;
	V3 impulse = (h / (1 + h * c / mass + h * h * k / mass)) * (k * (to - at) - (c + h * k) * v);
	const float size = length(impulse);
	if (size > h * newtons)
		impulse = (h * newtons / size) * impulse;
	for (int i = 0; i < kArm; ++i)
		M[i][kArm] = dot(J[i], impulse);
	for (int i = 0; i < kArm; ++i)  // (symmetric and positive: no pivoting)
		for (int r = 0; r < kArm; ++r)
			if (r != i)
			{
				const double x = M[r][i] / M[i][i];
				for (int j = i; j <= kArm; ++j)
					M[r][j] -= x * M[i][j];
			}
	for (int i = 0; i < kArm; ++i)
		s.qd[i] = clampf(s.qd[i] + float(M[i][kArm] / M[i][i]), -scene::kSpeedLimit[i], scene::kSpeedLimit[i]);
}

//	The board with its bolt, a step towards where it is wanted. The nut goes with it if it is on the bolt or lies on the
//	board: to the physics the board stands still at every tick, so it carries nothing by friction.
void slide(WorldState& s, V3 by)
{
	constexpr float most = 0.001f;  // [m] a tick: 0.1 m/s
	by = v3(clampf(0.25f * by.x, -most, most), clampf(0.25f * by.y, -most, most), 0);
	by.x = clampf(s.boardP[0] + by.x, 0.25f, 0.60f) - s.boardP[0];  // (the start states': 0.30 to 0.55, -0.10 to 0.30)
	by.y = clampf(s.boardP[1] + by.y, -0.15f, 0.35f) - s.boardP[1];
	const V3 centre = v3(s.nutP) + rotate(q4(s.nutQ), v3(0, 0, 0.019155951216816902f));
	const V3 onBolt = unrotate(q4(s.boltQ), centre - v3(s.boltP)), onBoard = unrotate(q4(s.boardQ), centre - v3(s.boardP));
	Frame f[kJoints + 1];
	bodies(s.q, f);
	const V3 tips = f[kArm].p + rotate(f[kArm].q, v3(scene::kFingertipPosition));
	const bool threaded = onBolt.x * onBolt.x + onBolt.y * onBolt.y < 0.002f * 0.002f && onBolt.z < 0.0415f;
	const bool lies = fabsf(onBoard.x) < 0.2f && fabsf(onBoard.y) < 0.2f && onBoard.z < 0.05f && length(centre - tips) > 0.04f;
	put(s.boardP, v3(s.boardP) + by);
	put(s.boltP, v3(s.boltP) + by);
	if (threaded || lies)
		put(s.nutP, v3(s.nutP) + by);
}
}  // namespace

struct Player::Table
{
	Cell cell;
	std::vector<WorldState> state;
	std::vector<float> rewards;
	std::vector<uint8_t> dones, timeOuts, helped, skipped, begun, starts;  // starts: each start state's family
	std::vector<int> slot, age;                                            // the start states; ticks since the start
	int ticks = 0;
	int robot = -1, thing = 0;  // what somebody has hold of
	V3 local, target;
	float newtons = 0;

	explicit Table(const PlayOptions& o)
		: cell(o, false), state(o.robots), rewards(o.robots), dones(o.robots), timeOuts(o.robots), helped(o.robots), skipped(o.robots),
		  begun(o.robots, 1), slot(o.robots), age(o.robots)
	{
		const EnvArrays& a = cell.env->arrays();
		cell.wait();
		constexpr int row = 34;
		std::vector<float> bank(size_t(a.slots) * row);
		cell.read(bank, a.bank);
		for (int k = 0; k < a.slots; ++k)
			starts.push_back(uint8_t(bank[size_t(k) * row + row - 1]));
		cell.read(state, static_cast<const WorldState*>(a.state));
		cell.read(slot, static_cast<const int*>(a.slot));
	}
};
Player::Player(const PlayOptions& options) : t(std::make_unique<Table>(options)) {}
Player::~Player() = default;
int Player::robots() const { return t->cell.n; }
bool Player::begun(int robot) const { return t->begun[robot]; }
float Player::seconds(int robot) const { return kTick * t->age[robot]; }

void Player::tick()
{
	Cell& c = t->cell;
	c.use();
	const EnvArrays& a = c.env->arrays();
	m_ended.clear();
	if (t->ticks % kTicks == 0)
		c.act();
	if (t->robot >= 0)
		pull();
	c.advance(1);
	c.wait();
	c.read(t->state, static_cast<const WorldState*>(a.state));
	for (int w = 0; w < c.n; ++w)
		t->begun[w] = t->age[w]++ == 0;
	if (++t->ticks % kTicks)
		return;
	c.env->end();
	c.wait();
	c.read(t->dones, static_cast<const uint8_t*>(a.dones));
	c.read(t->timeOuts, static_cast<const uint8_t*>(a.timeOuts));
	c.read(t->rewards, static_cast<const float*>(a.rewards));
	for (int w = 0; w < c.n; ++w)
	{
		if (!t->dones[w])
			continue;
		const WorldState& s = t->state[w];
		const bool won = t->rewards[w] > 0.5f * kStepTime * 100;  // (what a success pays; everything else costs)
		const bool out = !(s.nutP[0] >= -0.2f && s.nutP[0] <= 1.f && fabsf(s.nutP[1]) <= 0.675f && s.nutP[2] >= -0.1f && s.nutP[2] <= 1.f);
		if (!t->skipped[w])
			m_ended.push_back({w, t->starts[t->slot[w]], won, t->helped[w] != 0,
							   won ? "threaded" : t->timeOuts[w] ? "out of time" : out ? "nut lost" : "arm too fast", kTick * t->age[w]});
		t->age[w] = 0;
		t->helped[w] = t->skipped[w] = 0;
		if (t->robot == w)
			letGo();
	}
	c.read(t->slot, static_cast<const int*>(a.slot));
}

void Player::place(int robot, Placed* things) const
{
	const WorldState& s = t->state[robot];
	Frame f[kThings];
	bodies(s.q, f);
	for (int k = kNutThing; k < kThings; ++k)
		f[k] = frameOf(s, k);
	for (int k = 0; k < kThings; ++k)
	{
		put(things[k].p, f[k].p);
		things[k].q[0] = f[k].q.x, things[k].q[1] = f[k].q.y, things[k].q[2] = f[k].q.z, things[k].q[3] = f[k].q.w;
	}
}

void Player::restart(int robot)
{
	//	(the task's own way: past its last step an episode ends, and the next one's start is drawn)
	Cell& c = t->cell;
	c.use();
	c.wait();
	const int late = kEpisodeSteps;
	check(cudaMemcpy(c.env->arrays().age + robot, &late, sizeof(late), cudaMemcpyHostToDevice), "a new episode");
	t->skipped[robot] = 1;
}
void Player::setNoise(bool on) { t->cell.noise.on = on; }
void Player::setGravity(float gravity)
{
	Cell& c = t->cell;
	c.use();
	c.wait();
	std::vector<WorldParams> p(c.n);
	WorldParams* there = c.env->arrays().params;
	c.read(p, static_cast<const WorldParams*>(there));
	for (WorldParams& w : p)
		w.gravity = gravity;
	check(cudaMemcpy(there, p.data(), p.size() * sizeof(p[0]), cudaMemcpyHostToDevice), "the gravity");
	c.env->setGravity(gravity);
}

bool Player::grab(int robot, int thing, const float* at, float newtons)
{
	if (!t->age[robot] && t->ticks)
		return false;
	const Frame f = frameOf(t->state[robot], thing);
	t->robot = robot, t->thing = thing, t->newtons = newtons;
	t->local = unrotate(f.q, v3(at) - f.p);
	t->target = v3(at);
	return true;
}
void Player::moveTo(const float* to) { t->target = v3(to); }
void Player::letGo() { t->robot = -1; }
bool Player::holding(float* at) const
{
	if (t->robot < 0)
		return false;
	const Frame f = frameOf(t->state[t->robot], t->thing);
	put(at, f.p + rotate(f.q, t->local));
	return true;
}
void Player::pull()
{
	WorldState* there = t->cell.env->arrays().state + t->robot;
	t->cell.wait();
	WorldState s;  // (not Table::state: that is still the last episode's if one has just ended)
	check(cudaMemcpy(&s, there, sizeof(s), cudaMemcpyDeviceToHost), "reading");
	const Frame f = frameOf(s, t->thing);
	const V3 at = f.p + rotate(f.q, t->local);
	if (t->thing == kNutThing)
	{
		constexpr float mass = 0.03f, k = 300, c = 6, h = kTick;
		const V3 v = v3(s.nutV);
		V3 impulse = (h / (1 + h * c / mass + h * h * k / mass)) * (k * (t->target - at) - (c + h * k) * v);
		const float size = length(impulse);
		if (size > h * t->newtons)
			impulse = (h * t->newtons / size) * impulse;
		put(s.nutV, v + (1 / mass) * impulse);
		put(s.nutW, 0.8f * v3(s.nutW));
	}
	else if (t->thing > kNutThing)
		slide(s, t->target - at);
	else
		push(s, t->thing, at, t->target, t->newtons);
	t->helped[t->robot] = 1;
	check(cudaMemcpy(there, &s, sizeof(s), cudaMemcpyHostToDevice), "writing");
}
