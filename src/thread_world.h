// The scene on one GPU thread a world (thread_world.cuh): many controller ticks in one kernel launch, in place on the
// task's states. Nothing is kept between launches, so a reset is a write to the state.
#pragma once
#include "task.cuh"
#include <vector>

constexpr int kSubsteps = 8, kRefresh = 4;  // substeps a tick, and between two looks at the geometry (as the source's)

//	How the Gauss-Seidel sweeps go through a tick.
struct Pace
{
	int sweeps = 0;    // a substep
	int substeps = 8;  // a tick
	int looks = 2;     // at the geometry, a tick
	//	That many times the nut's inertia, but its own weight: sweeps pass forces through a light body between heavy ones
	//	badly, and the nut is a thousandth of the arm that turns it on a bolt that does not move.
	float inertia = 40;
	float h = 0;       // a substep's time
};

struct ThreadTotals
{
	double steps, cut, contacts;    // a substep's Newton steps, the share that ran out of them, contacts a look
	int mostSteps, mostContacts;
};

class ThreadWorld
{
public:
	//	most: Newton steps at most in a substep.
	ThreadWorld(int worlds, int most, cudaStream_t stream);
	~ThreadWorld();
	ThreadWorld(const ThreadWorld&) = delete;
	//	Puts worlds of like cost into the same warps for the next launches, by what the last one took. Changes no result.
	void group();
	//	Gauss-Seidel sweeps from now on; none: Newton's method. (A CUDA graph keeps what it was captured with.)
	void sweep(const Pace& pace);
	void advance(WorldState* states, const WorldParams* params, const Command* commands, int ticks);
	//	How many clock cycles each world's warp ran in the last launch (waits).
	std::vector<int> cycles();
	ThreadTotals totals();  // of the last launch (waits)

private:
	int m_worlds, m_most, m_ticks = 0;
	cudaStream_t m_stream;
	Pace m_pace = {};
	void* m_counts;
	void* m_kept = nullptr;  // the sweeps' last impulses
	int* m_order = nullptr;  // which world each GPU thread takes; then room for the sort
	unsigned* m_bins = nullptr;
};
