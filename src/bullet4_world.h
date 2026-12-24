// The scene in Bullet 4, stock, in the way of its nist_nutbolt example: convex pieces, the PGS
// manifold model with that example's settings, the arm as an articulation. Many worlds side by side in one place: a
// world's bodies are only ever paired with each other.
#pragma once
#include "task.cuh"
#include <memory>

struct Bullet4Options
{
	int substeps = 8;
	float contactHertz = 120.f, linearSlop = 0.0002f, restOffset = 0.00004f, speculative = 0.001f;
	float jointHertz = 120.f;
	int reducedManifolds = 8;
	int compoundPairs = 1500, contacts = 700;  // capacities, a world
};

class Bullet4World
{
public:
	//	params: on the host, for what the engine keeps per body (masses).
	Bullet4World(int worlds, const WorldParams* params, const Bullet4Options& options, cudaStream_t stream);
	~Bullet4World();
	//	Device arrays, a row a world. load: the worlds with flags[world] != 0 (null: all) take their state from
	//	`states`, forgetting their contacts. params: their frictions, gravity.
	void load(const WorldState* states, const WorldParams* params, const int* flags);
	//	One controller tick: torques from the commands, then a step of kTick.
	void tick(const Command* commands, const WorldParams* params);
	void store(WorldState* states);
	//	The counts of the last tick: pairs, compound pairs, contacts (waits).
	void counts(int out[4]);

private:
	struct Impl;
	std::unique_ptr<Impl> m;
};
