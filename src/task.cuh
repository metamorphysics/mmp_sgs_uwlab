// The task, world by world: what a world's state is, the arm's controller, the nut's place against its goal, the
// observation. Everything here is the source environment's (docs/task_spec.md), for the host and the device.
#pragma once
#include "math.cuh"
#include "scene.cuh"

constexpr int kArm = 6, kJoints = 12, kActions = 7, kProprio = 25;
constexpr int kTicks = 10;           // controller ticks (10 ms each) a policy step
constexpr float kTick = 0.01f;       // [s]
constexpr int kEpisodeSteps = 160;
constexpr float kStepTime = kTicks * kTick;

//	Where everything is. The nut's pose is its root frame's, its velocity its centre of mass's.
struct WorldState
{
	float q[kJoints], qd[kJoints];
	float nutP[3], nutQ[4], nutV[3], nutW[3];
	float boardP[3], boardQ[4], boltP[3], boltQ[4];
};

//	What differs from world to world: sampled at the start (masses, frictions) or at every reset (the rest).
struct WorldParams
{
	float armature[kArm], loss[kArm], viscous[kArm];
	float kp[2], kd[2];  // the arm controller's gains: positions, rotations
	float gripKp, gripKd;
	float gravity;       // [m/s^2] of the nut, down (the robot's is compensated)
	float massScale[13];
	float nutMass, muNut, muBolt, muBoard, muTable;
};

//	What the policy asked for, held for its ten ticks.
struct Command
{
	float p[3], q[4];  // the wrist's target pose
	float grip;        // the finger joint's target
};

#ifdef __CUDACC__
//	The arm's joints and the wrist, from its joint positions.
struct ArmPose
{
	V3 p[kArm], z[kArm];  // each joint's anchor and axis
	Q4 q;                 // the wrist's rotation (its position: p[5])
};
__device__ __forceinline__ ArmPose armPose(const float* q)
{
	ArmPose a;
	V3 p = v3(0, 0, 0);
	Q4 r = q4(0, 0, 0, 1);
	for (int i = 0; i < kArm; ++i)
	{
		p += rotate(r, v3(dscene::kJointTranslation + 3 * (i + 1)));
		r = r * q4(dscene::kJointRotation + 4 * (i + 1));
		a.p[i] = p;
		a.z[i] = zAxis(r);
		r = r * aboutZ(q[i]);
	}
	a.q = normalized(r);
	return a;
}

//	The pose of the policy's point cloud frame, between the fingertips.
__device__ __forceinline__ void fingertips(const ArmPose& a, V3& p, Q4& q)
{
	p = a.p[5] + rotate(a.q, v3(dscene::kFingertipPosition));
	q = a.q * q4(dscene::kFingertipRotation);
}

__device__ __forceinline__ Command command(const float* q, const float* action)
{
	const ArmPose a = armPose(q);
	Command c;
	put(c.p, a.p[5] + 0.02f * v3(action));
	const Q4 r = fromRotationVector(v3(0.02f * action[3], 0.02f * action[4], 0.2f * action[5])) * a.q;
	c.q[0] = r.x, c.q[1] = r.y, c.q[2] = r.z, c.q[3] = r.w;
	c.grip = action[6] < 0 ? 0.785398f : 0.f;
	return c;
}

//	The arm's torques for a tick: a spring and damper on the wrist's pose through the Jacobian's transpose, clamped.
__device__ __forceinline__ void armTorques(const float* q, const float* qd, const Command& c, const WorldParams& w,
										   float* tau)
{
	const ArmPose a = armPose(q);
	V3 v = v3(0, 0, 0), om = v3(0, 0, 0);
	for (int i = 0; i < kArm; ++i)
	{
		v += qd[i] * cross(a.z[i], a.p[5] - a.p[i]);
		om += qd[i] * a.z[i];
	}
	const V3 f = w.kp[0] * (v3(c.p) - a.p[5]) - w.kd[0] * v;
	const V3 t = w.kp[1] * rotationVector(q4(c.q) * conj(a.q)) - w.kd[1] * om;
	for (int i = 0; i < kArm; ++i)
	{
		const float limit = i < 3 ? 150.f : 28.f;
		tau[i] = clampf(dot(a.z[i], t + cross(a.p[5] - a.p[i], f)), -limit, limit);
	}
}

//	The nut against its goal on the bolt, up to its symmetry (as it is, or turned over).
struct Progress
{
	float angle, xy, z;
	bool success;
};
__device__ __forceinline__ Progress progress(const WorldState& s)
{
	const Q4 bolt = q4(s.boltQ), nut = q4(s.nutQ);
	const V3 centre = v3(0, 0, 0.019155951216816902f), goal = v3(0, 0, 0.012f);
	const V3 delta = unrotate(bolt, v3(s.nutP) + rotate(nut, centre) - v3(s.boltP)) - goal - centre;
	const Q4 rel = conj(bolt) * nut;
	//	(turned over: yaw 241.46 deg after half a turn about y)
	constexpr float half = 0.5f * 241.4635507296404f * 3.14159265358979f / 180.f;
	const Q4 flip = q4(0, 0, sinf(half), cosf(half)) * q4(0, 1, 0, 0);
	const Q4 other = rel * conj(flip);
	const float a = 2 * atan2f(length(v3(rel.x, rel.y, rel.z)), fabsf(rel.w));
	const float b = 2 * atan2f(length(v3(other.x, other.y, other.z)), fabsf(other.w));
	Progress p;
	p.angle = fminf(a, b);
	p.xy = sqrtf(delta.x * delta.x + delta.y * delta.y);
	p.z = delta.z;
	p.success = p.angle < 0.025f && p.xy < 0.0025f && p.z < 0.001f && p.z > -0.001f;
	return p;
}

//	How far the nut is from its goal, for shaping the training's reward (EnvOptions::shape); 0 at the goal. On the thread
//	it is the height left, 3 for 10 mm (five turns); else 3 and 1 for every 10 mm to the bolt's end and every 30 degrees
//	of tilt.
__device__ __forceinline__ float remaining(const WorldState& s)
{
	const Q4 bolt = q4(s.boltQ), nut = q4(s.nutQ);
	const V3 centre = v3(0, 0, 0.019155951216816902f);
	const V3 r = 1e3f * unrotate(bolt, v3(s.nutP) + rotate(nut, centre) - v3(s.boltP));
	const float height = r.z - 19.156f, side = sqrtf(r.x * r.x + r.y * r.y);
	const float cosine = fminf(fabsf(dot(zAxis(bolt), zAxis(nut))), 1.f);
	if (side < 2 && height < 22.3f && cosine > 0.95f)
		return 0.3f * fminf(fabsf(height - 12), 10.3f);
	const float up = fabsf(height - 22.3f);
	return 3.1f + 0.1f * fminf(sqrtf(side * side + up * up), 60.f) + 1.9f * acosf(cosine);
}

//	The nut is off the bolt and out of the hand: the training can give the episode up (EnvOptions::giveUp).
__device__ __forceinline__ bool dropped(const WorldState& s)
{
	const V3 at = v3(s.nutP) + rotate(q4(s.nutQ), v3(0, 0, 0.019155951216816902f));
	const V3 r = unrotate(q4(s.boltQ), at - v3(s.boltP));
	V3 p;
	Q4 q;
	fingertips(armPose(s.q), p, q);
	const V3 d = at - p;
	return r.x * r.x + r.y * r.y > 0.003f * 0.003f && dot(d, d) > 0.06f * 0.06f;
}

//	The policy's input. First the source's 25 proprioceptive numbers: the last action, the joints, the wrist's pose
//	(position, rotation vector). Then the frames of the nut and of the bolt in the fingertips' frame, 12 numbers each
//	(a rotation's columns, a position): the source's point clouds of them are these times fixed points, so a linear
//	layer on one is a linear layer on the other (tools/export_policy.py). Then the nut in the bolt's frame, from the
//	same two frames: position, axis and turn. Then again what decides a grasp and a thread's start, at the scale where it
//	does: the normalizer divides a position by its spread over the table, and a millimetre is nothing of that. The nut's
//	centre in the fingertips' frame and over the thread's entry, each through x / (s + |x|) for a small and a large s; and
//	how the fingers' closing direction lies to the hexagon's sides, a function of six times the angle.
constexpr int kFrames = 24, kRelative = 8, kFine = 14, kObservation = kProprio + kFrames + kRelative + kFine;
__device__ __forceinline__ void soft(float* o, V3 x, float s)
{
	o[0] = x.x / (s + fabsf(x.x)), o[1] = x.y / (s + fabsf(x.y)), o[2] = x.z / (s + fabsf(x.z));
}
__device__ __forceinline__ void frameIn(Q4 q, V3 p, Q4 body, V3 at, float* out)
{
	const Q4 r = conj(q) * body;
	put(out, xAxis(r));
	put(out + 3, yAxis(r));
	put(out + 6, zAxis(r));
	put(out + 9, unrotate(q, at - p));
}
__device__ __forceinline__ void observe(const WorldState& s, const float* lastAction, float* o)
{
	for (int i = 0; i < kActions; ++i)
		o[i] = lastAction[i];
	for (int i = 0; i < kJoints; ++i)
		o[kActions + i] = s.q[i];
	const ArmPose a = armPose(s.q);
	put(o + 19, a.p[5]);
	put(o + 22, rotationVector(a.q));
	V3 p;
	Q4 q;
	fingertips(a, p, q);
	frameIn(q, p, q4(s.nutQ), v3(s.nutP), o + kProprio);
	frameIn(q, p, q4(s.boltQ), v3(s.boltP), o + kProprio + 12);
	const Q4 bolt = q4(s.boltQ), rel = conj(bolt) * q4(s.nutQ);
	const V3 at = unrotate(bolt, v3(s.nutP) - v3(s.boltP)), axis = zAxis(rel), turn = xAxis(rel);
	float* r = o + kProprio + kFrames;
	put(r, 100.f * at);
	put(r + 3, axis);
	r[6] = turn.x;
	r[7] = turn.y;
	const V3 middle = v3(0, 0, 0.019155951216816902f);
	const V3 centre = v3(s.nutP) + rotate(q4(s.nutQ), middle);
	const V3 inHand = unrotate(q, centre - p), overThread = unrotate(bolt, centre - v3(s.boltP)) - middle - v3(0, 0, 0.0223f);
	soft(r + 8, inHand, 0.004f);
	soft(r + 11, inHand, 0.04f);
	soft(r + 14, overThread, 0.002f);
	soft(r + 17, overThread, 0.03f);
	const float *nutX = o + kProprio, *nutY = nutX + 3, *nutZ = nutX + 6;
	const float a1 = nutX[1], b1 = nutY[1], size = sqrtf(a1 * a1 + b1 * b1), k = 1 / fmaxf(size, 1e-3f);
	const float c1 = k * a1, s1 = k * b1, c2 = c1 * c1 - s1 * s1, s2 = 2 * c1 * s1;
	r[20] = size * (4 * c2 * c2 * c2 - 3 * c2);
	r[21] = nutZ[0] * (3 * s2 - 4 * s2 * s2 * s2);
}
#endif
