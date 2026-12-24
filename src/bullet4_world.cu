#include "bullet4/parallel/async_counts_cuda.h"
#include "bullet4/parallel/cuda_array.h"

#include "bullet4_world.h"

#include "../generated/pieces.h"
#include "bullet4/broadphase/gpu_sap_broadphase_cuda.h"
#include "bullet4/collision/narrow_phase/config.h"
#include "bullet4/rigidbody/gpu_articulations_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_cuda.h"
#include "bullet4/rigidbody/gpu_narrow_phase_internal_data_cuda.h"
#include "bullet4/rigidbody/gpu_pgs_contact_solver_cuda.h"
#include "bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.h"
#include "bullet4/shared/body_properties.h"
#include "bullet4/shared/collidable.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
		throw std::runtime_error(std::string("Bullet4World: ") + what + ": " + cudaGetErrorString(e));
}

//	A world's bodies: the robot's links that can touch something (robot bodies 4..12: the wrist, the gripper), the nut,
//	the bolt, the board, the table.
constexpr int kLinks = 9, kFirstLink = 4, kNut = kLinks, kBolt = kNut + 1, kBoard = kNut + 2, kTable = kNut + 3;
constexpr int kBodies = kNut + 4;
struct Candidate
{
	int a, b;
};
//	Its pairs: the nut with all but the wrists, every link with the fixed parts, the fingertips with each other.
constexpr int kCandidates = 3 + 7 + 3 * kLinks + 1;
__constant__ int2 gCandidates[kCandidates];

struct BodyRow  // b4_RigidBodyData
{
	float4 p;
	float4 q;
	float4 v;
	float4 w;
	int shape;
	float invMass, restitution, friction;
};
static_assert(sizeof(BodyRow) == sizeof(b4_RigidBodyData), "a body's layout");

__global__ void loadKernel(int n, const WorldState* states, const WorldParams* params, const int* flags, float* q,
						   float* qd, float* control, BodyRow* bodies, b4_BodyProperties* props, int* bodyFlags)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	const bool on = !flags || flags[w];
	for (int k = 0; k < kBodies; ++k)
		bodyFlags[w * kBodies + k] = on;
	if (!on)
		return;
	const WorldState& s = states[w];
	const WorldParams& p = params[w];
	for (int j = 0; j < kJoints; ++j)
	{
		q[w * kJoints + j] = s.q[j];
		qd[w * kJoints + j] = s.qd[j];
		for (int c = 0; c < 4; ++c)
			control[4 * (w * kJoints + j) + c] = 0;
	}
	BodyRow* b = bodies + w * kBodies;
	const Q4 nut = q4(s.nutQ), board = q4(s.boardQ), bolt = q4(s.boltQ);
	const V3 com = v3(s.nutP) + rotate(nut, v3(dscene::kNutCom));
	b[kNut].p = make_float4(com.x, com.y, com.z, 0);
	b[kNut].q = nut;
	b[kNut].v = make_float4(s.nutV[0], s.nutV[1], s.nutV[2], 0);
	b[kNut].w = make_float4(s.nutW[0], s.nutW[1], s.nutW[2], 0);
	b[kBolt].p = make_float4(s.boltP[0], s.boltP[1], s.boltP[2], 0);
	b[kBolt].q = bolt;
	b[kBoard].p = make_float4(s.boardP[0], s.boardP[1], s.boardP[2], 0);
	b[kBoard].q = board;
	//	The source takes the larger of a pair's frictions, the engine their product: the nut 1, what it touches the
	//	larger of the two (and the fingertips their 2).
	b[kNut].friction = 1;
	b[kBolt].friction = fmaxf(p.muNut, p.muBolt);
	b[kBoard].friction = fmaxf(p.muNut, p.muBoard);
	b[kTable].friction = fmaxf(p.muNut, p.muTable);
	props[w * kBodies + kNut].m_gravityFactor = p.gravity / 9.81f;
}

__global__ void storeKernel(int n, WorldState* states, const float* q, const float* qd, const BodyRow* bodies)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	WorldState& s = states[w];
	for (int j = 0; j < kJoints; ++j)
	{
		s.q[j] = q[w * kJoints + j];
		s.qd[j] = qd[w * kJoints + j];
	}
	const BodyRow& b = bodies[w * kBodies + kNut];
	const V3 p = v3(b.p.x, b.p.y, b.p.z) - rotate(b.q, v3(dscene::kNutCom));
	put(s.nutP, p);
	s.nutQ[0] = b.q.x, s.nutQ[1] = b.q.y, s.nutQ[2] = b.q.z, s.nutQ[3] = b.q.w;
	put(s.nutV, v3(b.v.x, b.v.y, b.v.z));
	put(s.nutW, v3(b.w.x, b.w.y, b.w.z));
}

//	The arm's joint space inertia for the friction below (the links' and the gripper's as points and boxes at their
//	centres, plus the armature).
__device__ void armInertia(const float* q, const float* armature, float M[kArm][kArm])
{
	V3 p[kArm], z[kArm];
	V3 at = v3(0, 0, 0);
	Q4 r = q4(0, 0, 0, 1);
	for (int i = 0; i < kArm; ++i)
		for (int j = 0; j < kArm; ++j)
			M[i][j] = i == j ? armature[i] : 0;
	for (int i = 0; i < kArm; ++i)
	{
		at += rotate(r, v3(dscene::kJointTranslation + 3 * (i + 1)));
		r = r * q4(dscene::kJointRotation + 4 * (i + 1));
		p[i] = at;
		z[i] = zAxis(r);
		r = r * aboutZ(q[i]);
		const float m = dscene::kMass[i + 1] + (i == 5 ? 0.19f : 0.f);  // (with the fingers)
		const V3 c = at + rotate(r, v3(dscene::kCom + 3 * (i + 1)));
		const float spin = (dscene::kInertia[6 * (i + 1)] + dscene::kInertia[6 * (i + 1) + 1] + dscene::kInertia[6 * (i + 1) + 2]) / 3;
		for (int a = 0; a <= i; ++a)
			for (int b = 0; b <= a; ++b)
			{
				const float x = m * dot(cross(z[a], c - p[a]), cross(z[b], c - p[b])) + spin * dot(z[a], z[b]);
				M[a][b] += x;
				if (a != b)
					M[b][a] += x;
			}
	}
}

//	The controller's torques, and the joints' dry friction, which the engine has not: the tick's velocities with
//	friction as a constraint (a few Gauss-Seidel sweeps); a joint it stops is held by damping, a sliding one gets its
//	torque.
__global__ void controlKernel(int n, const Command* commands, const WorldParams* params, const float* q, float* qd,
							  float* control)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	const WorldParams& p = params[w];
	const float* wq = q + w * kJoints;
	float* wqd = qd + w * kJoints;
	for (int j = 0; j < 7; ++j)
		wqd[j] = clampf(wqd[j], -dscene::kSpeedLimit[j], dscene::kSpeedLimit[j]);
	float tau[kArm], M[kArm][kArm], v[kArm], f[kArm], b[kArm];
	armTorques(wq, wqd, commands[w], p, tau);
	armInertia(wq, p.armature, M);
	for (int i = 0; i < kArm; ++i)
	{
		b[i] = kTick * tau[i];
		for (int j = 0; j < kArm; ++j)
			b[i] += M[i][j] * wqd[j];
		M[i][i] += kTick * p.viscous[i];
		v[i] = wqd[i];
		f[i] = 0;
	}
	for (int sweep = 0; sweep < 12; ++sweep)
		for (int i = 0; i < kArm; ++i)
		{
			float r = b[i];
			for (int j = 0; j < kArm; ++j)
				if (j != i)
					r -= M[i][j] * v[j];
			f[i] = clampf(-r, -kTick * p.loss[i], kTick * p.loss[i]);
			v[i] = (r + f[i]) / M[i][i];
		}
	float* c = control + 4 * w * kJoints;
	for (int i = 0; i < kArm; ++i)
	{
		const bool held = fabsf(f[i]) < kTick * p.loss[i];
		c[4 * i] = 0;
		c[4 * i + 1] = 0;
		c[4 * i + 2] = p.viscous[i] + (held ? 30.f * M[i][i] / kTick : 0.f);
		c[4 * i + 3] = held ? 0 : tau[i] + f[i] / kTick;
	}
	c[4 * 6] = commands[w].grip;
	c[4 * 6 + 1] = p.gripKp;
	c[4 * 6 + 2] = p.gripKd;
}

//	The candidate pairs whose boxes overlap, packed, with their count on the device.
__global__ void pairKernel(int n, const float4* boxes, int4* pairs, int* count, int capacity)
{
	const int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (w >= n)
		return;
	const int base = w * kBodies;
	int found = 0;
	int2 hits[kCandidates];
	for (int k = 0; k < kCandidates; ++k)
	{
		const int a = base + gCandidates[k].x, b = base + gCandidates[k].y;
		const float4 lo0 = boxes[2 * a], hi0 = boxes[2 * a + 1], lo1 = boxes[2 * b], hi1 = boxes[2 * b + 1];
		if (lo0.x <= hi1.x && lo1.x <= hi0.x && lo0.y <= hi1.y && lo1.y <= hi0.y && lo0.z <= hi1.z && lo1.z <= hi0.z)
			hits[found++] = make_int2(a, b);
	}
	const int at = atomicAdd(count, found);
	for (int k = 0; k < found && at + k < capacity; ++k)
		pairs[at + k] = make_int4(hits[k].x, hits[k].y, 0, 0);
}
__global__ void clampKernel(int* count, int capacity) { *count = min(*count, capacity); }
}  // namespace

struct Bullet4World::Impl
{
	int n;
	cudaStream_t stream;
	Bullet4Options o;
	b4_Config config;
	std::unique_ptr<b4_GpuSapBroadphaseCUDA> broad;
	std::unique_ptr<b4_GpuNarrowPhaseCUDA> narrow;
	std::unique_ptr<b4_GpuRigidBodyPipelineCUDA> pipeline;
	b4_GpuArticulationsCUDA* robots = nullptr;
	int group = -1;
	int4* pairs = nullptr;
	int* pairCount = nullptr;
	int* bodyFlags = nullptr;
	b4_BodyProperties* props = nullptr;
	int pairCapacity = 0;

	int hulls(const float* points, const int* start, const std::vector<int>& which, V3 shift)
	{
		const float scale[4] = {1, 1, 1, 1};
		std::vector<int> ids;
		for (int k : which)
		{
			std::vector<float> v;
			for (int i = start[k]; i < start[k + 1]; ++i)
				v.insert(v.end(), {points[3 * i] - shift.x, points[3 * i + 1] - shift.y, points[3 * i + 2] - shift.z, 0.f});
			const int id = narrow->registerConvexHullShape(v.data(), 4 * sizeof(float), int(v.size() / 4), scale);
			if (id < 0)
				throw std::runtime_error("Bullet4World: a hull was refused");
			ids.push_back(id);
		}
		if (ids.size() == 1)
			return ids[0];
		b4_AlignedObjectArray<b4_GpuChildShape> children;
		for (int id : ids)
		{
			b4_GpuChildShape c;
			std::memset(&c, 0, sizeof(c));
			c.m_childOrientation[3] = 1.f;
			c.m_shapeIndex = id;
			children.push_back(c);
		}
		return narrow->registerCompoundShape(&children);
	}
	static std::vector<int> all(int count)
	{
		std::vector<int> v(count);
		for (int i = 0; i < count; ++i)
			v[i] = i;
		return v;
	}
	int add(float mass, int shape, float friction)
	{
		const float p[4] = {0, 0, 0, 0}, q[4] = {0, 0, 0, 1};
		const int id = pipeline->registerPhysicsInstance(mass, p, q, shape, 0, false);
		if (id < 0)
			throw std::runtime_error("Bullet4World: a body was refused");
		narrow->getInternalData()->m_bodyBufferCPU->at(id).m_frictionCoeff = friction;
		return id;
	}

	b4_GpuArticulationsCUDA::RobotModel robotModel() const
	{
		using namespace scene;
		b4_GpuArticulationsCUDA::RobotModel m;
		m.floating = false;
		m.gravityScale = 0;
		m.speedStop = true;
		for (int b = 0; b < 13; ++b)
		{
			m.parent.push_back(kParent[b]);
			m.joint.push_back(b ? b4_cuda::robot::kJointRevolute : b4_cuda::robot::kJointBase);
			for (int k = 0; k < 4; ++k)
				m.rotation.push_back(kJointRotation[4 * b + k]);
			for (int k = 0; k < 3; ++k)
			{
				m.translation.push_back(kJointTranslation[3 * b + k]);
				m.axis.push_back(k == 2 ? (b ? kJointAxisZ[b] : 1.f) : 0.f);
				m.com.push_back(kCom[3 * b + k]);
			}
			m.armature.push_back(b ? kArmature[b - 1] : 0.f);
			m.effortLimit.push_back(b == 7 ? 60.f : -1.f);
			const bool limited = (b > 0 && b <= 7) || b == 12;  // (the arm, the finger joint and its mirror)
			m.lowerLimit.push_back(limited ? kLower[b - 1] : 1.f);
			m.upperLimit.push_back(limited ? kUpper[b - 1] : -1.f);
			m.topSpeed.push_back(b == 7 ? kSpeedLimit[b - 1] : 0.f);
			m.coupled.push_back(kCoupled[b]);
			m.couplingStiffness.push_back(0);
			m.couplingDamping.push_back(0);
			m.couplingMultiplier.push_back(kCouplingMultiplier[b]);
			m.couplingOffset.push_back(0);
			m.couplingConstraint.push_back(kCoupled[b] ? 1 : 0);
			m.mass.push_back(kMass[b]);
			for (int k = 0; k < 6; ++k)
				m.inertia.push_back(kInertia[6 * b + k]);
			m.linkBody.push_back(b);
			for (int k = 0; k < 4; ++k)
				m.linkRotation.push_back(k == 3 ? 1.f : 0.f);
			for (int k = 0; k < 3; ++k)
				m.linkTranslation.push_back(0);
		}
		return m;
	}

	Impl(int worlds, const WorldParams* params, const Bullet4Options& options, cudaStream_t s) : n(worlds), stream(s), o(options)
	{
		config.m_maxConvexBodies = n * kBodies + 16;
		config.m_maxConvexShapes = 1024;
		config.m_maxBroadphasePairs = pairCapacity = 16 * n;
		config.m_maxContactCapacity = o.contacts * n;
		config.m_compoundPairCapacity = o.compoundPairs * n;
		config.m_maxTriConvexPairCapacity = 16;
		config.m_maxFacesPerShape = 256;
		config.m_maxConvexVertices = 1 << 16;
		config.m_maxConvexIndices = 1 << 18;
		config.m_maxConvexUniqueEdges = 1 << 16;
		config.m_maxCompoundChildShapes = 2048;
		broad = std::make_unique<b4_GpuSapBroadphaseCUDA>(stream);
		narrow = std::make_unique<b4_GpuNarrowPhaseCUDA>(config, stream);
		pipeline = std::make_unique<b4_GpuRigidBodyPipelineCUDA>(narrow.get(), broad.get(), config, stream);
		robots = pipeline->getArticulations();
		const float gravity[3] = {0, 0, -9.81f};
		pipeline->setGravity(gravity);
		pipeline->setCenterOfMassOffsets(false);
		pipeline->setAngularDamping(1.f);

		//	the shapes: shared by all worlds
		const V3 com = v3(scene::kNutCom);
		int linkShapes[kLinks];
		float linkFriction[kLinks];
		for (int l = 0; l < kLinks; ++l)
		{
			std::vector<int> which;
			for (int k = 0; k < pieces::kRobotPieces; ++k)
				if (pieces::kRobotPieceBody[k] == kFirstLink + l)
				{
					which.push_back(k);
					linkFriction[l] = pieces::kRobotPieceFriction[k];
				}
			linkShapes[l] = hulls(pieces::kRobotPoints, pieces::kRobotStart, which, v3(0, 0, 0));
		}
		const int nut = hulls(pieces::kNutPoints, pieces::kNutStart, all(pieces::kNutPieces), com);
		const int bolt = hulls(pieces::kBoltPoints, pieces::kBoltStart, all(pieces::kBoltPieces), v3(0, 0, 0));
		const int board = hulls(pieces::kBoardPoints, pieces::kBoardStart, all(pieces::kBoardPieces), v3(0, 0, 0));
		const int table = hulls(pieces::kTablePoints, pieces::kTableStart, all(pieces::kTablePieces), v3(0, 0, 0));
		narrow->setCollidableFlags(nut, narrow->getCollidableFlags(nut) | B4_COLLIDABLE_NO_CONTACT_RECYCLING);

		std::vector<int> linkBodies, groups;
		std::vector<float> origins(3 * n, 0.f);
		for (int w = 0; w < n; ++w)
		{
			for (int b = 0; b < kFirstLink; ++b)
				linkBodies.push_back(-1);
			for (int l = 0; l < kLinks; ++l)
				linkBodies.push_back(add(1.f, linkShapes[l], linkFriction[l]));
			const int id = add(params[w].nutMass, nut, 1.f);
			auto& inertia = narrow->getInternalData()->m_inertiaBufferCPU->at(id);
			const float* i = scene::kNutInertiaPerMass;
			const float m = params[w].nutMass;
			inertia.m_initInvInertia.setValue(1 / (m * i[0]), 0, 0, 0, 1 / (m * i[1]), 0, 0, 0, 1 / (m * i[2]));
			pipeline->setBodyGravityFactor(id, 0.f);
			add(0, bolt, 1.f);
			add(0, board, 1.f);
			add(0, table, 1.f);
			for (int b = 0; b < kBodies; ++b)
				groups.push_back(b <= kNut ? w : -1);
		}
		narrow->writeAllBodiesToGpu();
		broad->writeAabbsToGpu();
		const int model = robots->addRobotModel(robotModel());
		group = robots->addRobotGroup(model, n, b4_Span<const int>(linkBodies.data(), linkBodies.size()), {},
									  b4_Span<const float>(origins.data(), origins.size()));
		if (group < 0)
			throw std::runtime_error("Bullet4World: the robots were refused");
		robots->setSelfCollision(true);
		std::vector<int> world;
		for (int b = 0; b < n * kBodies; ++b)
			world.push_back(b / kBodies);
		robots->setBodyWorlds(world.data(), int(world.size()));

		//	the settings: nist_nutbolt's
		narrow->setSpeculativeDistances(o.speculative, narrow->getSphereSpeculativeDistance());
		auto settings = pipeline->getPgsContactSolver()->getOptions();
		settings.substeps = o.substeps;
		settings.contactHertz = o.contactHertz;
		settings.linearSlop = o.linearSlop;
		settings.restOffset = o.restOffset;
		settings.staticContactErp = 0;
		settings.twistFriction = 0.1f;
		settings.contactRecycling = true;
		settings.maxManifoldsPerPair = o.reducedManifolds;
		settings.reductionCells = 8;
		settings.jointHertz = o.jointHertz;
		settings.jointDampingRatio = 2;
		pipeline->getPgsContactSolver()->setOptions(settings);
		pipeline->syncArticulations();
		pipeline->setSolverGroups(groups.data(), int(groups.size()));

		int stride = 0;
		float* scale = robots->getRobotArray(group, b4_GpuArticulationsCUDA::ROBOT_MASS_SCALE, &stride);
		std::vector<float> scales(size_t(n) * stride, 1.f);
		for (int w = 0; w < n; ++w)
			for (int b = 0; b < 13; ++b)
				scales[size_t(w) * stride + b] = params[w].massScale[b];
		check(cudaMemcpy(scale, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice), "mass scales");

		std::vector<int2> c;
		for (int b : {kBolt, kBoard, kTable})
			c.push_back(make_int2(kNut, b));
		for (int l = 2; l < kLinks; ++l)  // (robot bodies 6..12)
			c.push_back(make_int2(l, kNut));
		for (int l = 0; l < kLinks; ++l)
			for (int b : {kBolt, kBoard, kTable})
				c.push_back(make_int2(l, b));
		c.push_back(make_int2(9 - kFirstLink, 11 - kFirstLink));
		if (int(c.size()) != kCandidates)
			throw std::runtime_error("Bullet4World: candidates");
		check(cudaMemcpyToSymbol(gCandidates, c.data(), sizeof(int2) * c.size()), "candidates");
		check(cudaMalloc(&pairs, sizeof(int4) * pairCapacity), "pairs");
		check(cudaMalloc(&pairCount, sizeof(int)), "pair count");
		check(cudaMalloc(&bodyFlags, sizeof(int) * n * kBodies), "body flags");
		pipeline->prepareStages();
		props = const_cast<b4_BodyProperties*>(pipeline->getPgsContactSolver()->getBodyPropertiesGpu());
		if (!props)
			throw std::runtime_error("Bullet4World: no body properties on the device");
		check(cudaStreamSynchronize(stream), "sync");
	}
	~Impl()
	{
		cudaStreamSynchronize(stream);
		cudaFree(pairs);
		cudaFree(pairCount);
		cudaFree(bodyFlags);
	}
	float* array(int which) const { return robots->getRobotArray(group, which); }
	int blocks() const { return (n + 127) / 128; }
	BodyRow* bodies() const { return reinterpret_cast<BodyRow*>(narrow->getBodiesGpu()); }
};

Bullet4World::Bullet4World(int worlds, const WorldParams* params, const Bullet4Options& options, cudaStream_t stream)
	: m(new Impl(worlds, params, options, stream))
{
}
Bullet4World::~Bullet4World() = default;

void Bullet4World::load(const WorldState* states, const WorldParams* params, const int* flags)
{
	using Art = b4_GpuArticulationsCUDA;
	loadKernel<<<m->blocks(), 128, 0, m->stream>>>(m->n, states, params, flags, m->array(Art::ROBOT_Q),
												   m->array(Art::ROBOT_QD), m->array(Art::ROBOT_CONTROL), m->bodies(),
												   m->props, m->bodyFlags);
	b4_cuda::robot::step(m->robots->getTables().robot,
						 b4_cuda::robot::KINEMATICS | b4_cuda::robot::AXES | b4_cuda::robot::LINKS, kTick / m->o.substeps,
						 make_float3(0, 0, 0), 0, m->stream);
	m->robots->syncProxies(m->narrow->getBodiesGpu(), m->stream);
	m->pipeline->getPgsContactSolver()->clearBodyWarm(m->bodyFlags, m->n * kBodies);
}

void Bullet4World::tick(const Command* commands, const WorldParams* params)
{
	using Art = b4_GpuArticulationsCUDA;
	controlKernel<<<m->blocks(), 128, 0, m->stream>>>(m->n, commands, params, m->array(Art::ROBOT_Q),
													  m->array(Art::ROBOT_QD), m->array(Art::ROBOT_CONTROL));
	m->pipeline->computeAabbs();
	check(cudaMemsetAsync(m->pairCount, 0, sizeof(int), m->stream), "memset");
	pairKernel<<<m->blocks(), 128, 0, m->stream>>>(m->n, reinterpret_cast<const float4*>(m->pipeline->getWorldSpaceAabbsGpu()),
										  m->pairs, m->pairCount, m->pairCapacity);
	clampKernel<<<1, 1, 0, m->stream>>>(m->pairCount, m->pairCapacity);
	m->narrow->setDeviceOnlyCounts(true);
	const int capacity = m->pipeline->computeContacts(reinterpret_cast<b4_Int4*>(m->pairs), m->pairCapacity, m->pairCount);
	m->narrow->setDeviceOnlyCounts(false);
	m->pipeline->solveAndIntegrate(capacity, m->pipeline->getContactsGpu(), kTick, m->narrow->getNumContactsGpuPtr());
}

void Bullet4World::store(WorldState* states)
{
	using Art = b4_GpuArticulationsCUDA;
	storeKernel<<<m->blocks(), 128, 0, m->stream>>>(m->n, states, m->array(Art::ROBOT_Q), m->array(Art::ROBOT_QD), m->bodies());
}

void Bullet4World::counts(int out[4])
{
	const int *pairs, *kept, *count;
	const float* normals;
	int capacity = 0;
	m->narrow->getCompoundPairsGpu(&pairs, &normals, &kept, &count, &capacity);
	check(cudaStreamSynchronize(m->stream), "sync");
	check(cudaMemcpy(out, m->pairCount, sizeof(int), cudaMemcpyDeviceToHost), "read");
	check(cudaMemcpy(out + 1, count, sizeof(int), cudaMemcpyDeviceToHost), "read");
	check(cudaMemcpy(out + 2, m->narrow->getNumContactsGpuPtr(), sizeof(int), cudaMemcpyDeviceToHost), "read");
	const int* prepared = m->pipeline->getPgsContactSolver()->getPreparedNumContactsGpu();
	out[3] = -1;
	if (prepared)
		check(cudaMemcpy(out + 3, prepared, sizeof(int), cudaMemcpyDeviceToHost), "read");
}
