// The task around the physics: commands from actions, rewards, terminations, resets from the bank with the source's
// success-guided sampling, the gravity curriculum, the observation. All on the device; every call only enqueues.
#pragma once
#include "task.cuh"
#include <string>
#include <vector>

struct EnvOptions
{
	std::string bank = "data/reset_bank.bin";
	std::string bridge;           // more reset states, for training only (build/bridge): a family of their own
	uint32_t seed = 1;
	float gravity = -1;           // < 0: the source's curriculum; else fixed [m/s^2]
	bool uniform = false;         // reset states drawn evenly instead of by success
	//	> 0: reset states drawn by (4 s (1 - s)) ^ 1.5, s a state's success rate over its last so many (<= 128) episodes,
	//	but no less than 0.03: most of the training where the policy is learning, soon after it has moved on. 0: the
	//	source's way, flatter and over a hundred episodes.
	int focus = 0;
	bool staggered = true;        // the first episodes start at random ages
	float curriculumRate = 1;     // levels a reset (of 10)
	int episodeSteps = kEpisodeSteps;  // (longer ones let a slow policy succeed from farther away)
	//	> 0: the training's rewards also pay for progress, and charge as much for its loss: gamma f(after) - f(before)
	//	with f = -shape * remaining() (task.cuh), 0 where an episode ends. That changes no policy's rank (Ng 1999), only
	//	how soon a reward is felt. The returns in the log are without it.
	float shape = 0, gamma = 0.99f;
	//	Training only, > 0: an episode also ends, as a failure without its price, when the nut has been off the bolt and
	//	out of the hand for so many steps. The source plays such episodes to their end, with little to learn from.
	int giveUp = 0;
	float wind = 0;  // give an episode up when the last wrist joint is this far from 0 [rad]; 0: never
	int family = -1;              // >= 0: only the source's reset states of this family
	bool firstOnly = false;       // count only each world's first episode (evaluation: no bias towards short ones)
};

constexpr int kFamilies = 4;  // of reset states: the source's three, the bridge's
//	Sums since the last iteration's log row.
enum Stat
{
	kEnded, kSucceeded, kTimedOut, kAbnormal, kOutOfBounds, kBlownUp, kReturn, kLength,
	kEndedOf,                              // kFamilies: by the reset state's family
	kSucceededOf = kEndedOf + kFamilies,   // kFamilies
	kStats = kSucceededOf + kFamilies
};
//	A log row: iteration, the stats, the bank's success rates (mean, by family), gravity, the learner's numbers.
constexpr int kLearnerStats = 16, kLogRow = 1 + kStats + 1 + kFamilies + 1 + kLearnerStats, kLogRows = 1024;

struct EnvArrays
{
	int n;
	WorldState* state;
	WorldParams* params;
	Command* command;
	float* action;    // kActions a world: the last
	float* previous;  // and the one before
	float* returns;
	float* remaining;  // remaining() of the state now
	int* age;
	int* slot;
	int* away;        // steps the nut has been out of the hand
	int* episodeSteps;  // one for all; Environment::setEpisode
	int* episodes;    // finished so far
	int* endSlot;     // how each world's first episode ended, if asked for: reset state, age, success; state
	WorldState* endState;
	int* reset;       // 1: the world has just been reset
	uint32_t* random;
	float* level;     // the gravity curriculum's, 0..10
	//	the bank: slots x 34 floats; each slot's last hundred outcomes as bits, and how many there have been
	int slots;
	const float* bank;
	uint32_t* history;  // 4 a slot
	int* outcomes;
	int window, focus, group;  // (slots a group)
	float* groupRate;          // (each group's mean rate, for the demonstrated states)
	float* shared;      // the source's bank's mean success rate, that by family, the curriculum's mean level
	float* sums;        // the same being added up
	float* stats;
	float* log;
	int* iteration;
	//	the learner's
	const float* actions;
	float *obs, *rewards;
	uint8_t *dones, *timeOuts;
	int actionRow, obsRow;
};

class Environment
{
public:
	Environment(int worlds, const EnvOptions& options, cudaStream_t stream);
	~Environment();
	Environment(const Environment&) = delete;

	void buffers(const float* actions, int actionRow, float* obs, int obsRow, float* rewards, uint8_t* dones, uint8_t* timeOuts);
	void resetAll();   // new states for all; the physics loads them
	void begin();      // actions -> commands
	void end();        // after the ticks: rewards, terminations, resets, observations
	void log(const float* learner);  // an iteration's row, and the sums from zero
	std::vector<float> rows(int& count);   // reads the log (waits): count iterations so far; the last kLogRows are kept
	const std::vector<WorldParams>& hostParams() const { return m_params; }
	//	The gravity of episodes that begin from now on.
	void setGravity(float gravity) { o.gravity = gravity; }
	//	The episodes' length from the stream's next step on.
	void setEpisode(int steps);
	//	Of each bank slot: how many episodes have ended, and how many of its last hundred succeeded (waits).
	std::vector<int> slotOutcomes();
	//	Of each world's first episode: the reset state, the age and the success (3 ints), and the state at its end (waits;
	//	keepEnds() first).
	void keepEnds();
	void ends(std::vector<int>& what, std::vector<WorldState>& states);
	const EnvArrays& arrays() const { return a; }

private:
	EnvArrays a = {};
	EnvOptions o;
	cudaStream_t stream;
	int m_families[kFamilies] = {};
	std::vector<WorldParams> m_params;
	std::vector<void*> m_owned;
	template <class T>
	T* make(size_t count);
	void sharedRates();
};
