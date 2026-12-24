// The scene for one GPU thread: the arm, the gripper and the nut as 6 + 1 + 6 degrees of freedom, with MuJoCo's
// equations as the source environment solves them (soft contacts, pyramidal friction, joint friction rows, the primal
// Newton solver, implicitfast integration), and contacts from formulas instead of meshes:
//   - the nut's thread on the bolt's: points of the nut's flanks and end faces in the bolt's signed distance (a 60 degree
//     V thread with a chamfered end; the nut's mesh is one squeezed by 2.6 % in y), and the bolt's end in the nut's;
//   - the nut in the fingers: a hexagonal prism against the fingertips' boxes, faces clipped as usual;
//   - the nut and the fingertips on the board and the table: corners on planes; the fingertips on the bolt.
// The gripper's linkage is rigid here (soft loop constraints in the source): one degree of freedom, both fingers.
// The dimensions were measured on the source's meshes, the constants read from its running solver
// (reference/record_contacts.py).
#pragma once
#include "thread_world.h"

constexpr float kH = kTick / kSubsteps;
constexpr int kMaxContacts = 28, kNutPointsMost = 512, kBoltPointsMost = 96;

//	The gripper, from its joints (thread_world.cu computes it on the host): a point of it is a + b cos g + c sin g in the
//	wrist's frame, g the finger joint's angle.
struct Gripper
{
	V3 a[2], b[2], c[2];     // the fingertips' frames: left, right
	Q4 q[2];                 // their rotations, which do not change
	V3 la[6], lb[6], lc[6];  // the links' centres of mass
	float mass[6], inertia[6];  // inertia: their sum at g = 0.6, about the centres of mass (xx yy zz xy xz yz)
	float jointInertia;      // the finger joint's, with all it moves
	float gapA, gapB, gapC;  // the distance between the pads, as above
	int nutPoints, boltPoints;
};

#ifdef __CUDACC__
namespace nutthread
{
//	The thread [m]: pitch; the bolt's root, crest, end and the chamfer's radius there; the nut's tip, squeeze in y, ends.
constexpr float P = 0.002f, kBoltRoot = 0.005902f, kBoltCrest = 0.0073576f, kBoltEnd = 0.035f, kChamfer = 0.00595f;
constexpr float kNutTip = 0.006402f, kSqueeze = 0.9744f, kNutLow = 0.012656f, kNutHigh = 0.025656f, kNutPhase = -0.011f;
constexpr float kFlank = 0.5779f;   // tan 30: the groove's half width [m] a metre of radius
constexpr float kFacets = 27e-6f;   // the meshes' flat facets eat this much of the gap between the flanks
//	The nut's outside, and the left fingertip's box in its frame (the right one's is its mirror image in y).
constexpr float kNutMid = 0.5f * (kNutLow + kNutHigh), kNutHalf = 0.5f * (kNutHigh - kNutLow);
constexpr float kCornerX = 0.012f, kCornerY = 0.006741f, kTopY = 0.0135f, kSideX = 0.49077f, kSideY = 0.87130f, kSide = 0.011763f;
constexpr float kTipX = 0.0255f, kTipY = -0.00166f;
constexpr float kBoardTop = 0.02701f, kBoardHalf = 0.192f;
constexpr float kTableTop = -0.013f, kTableLeft = -0.14326f, kTableRight = 0.94326f, kTableHalfY = 0.68242f;
constexpr float kMargin = 0.004f;  // contacts nearer than this are followed from substep to substep (the source's gap)
constexpr float kTolerance = 4e-5f;  // a Newton step that promises less is the last (MuJoCo's 1e-6 in its units)
constexpr float kFingerWeight = 0.48f;  // MuJoCo's body_invweight0 of a fingertip

__constant__ float4 gNutPoints[kNutPointsMost], gBoltPoints[kBoltPointsMost];  // (thread_world.cu fills them)

__device__ __forceinline__ float fastAtan2(float y, float x)  // within 1e-4
{
	const float ax = fabsf(x), ay = fabsf(y), a = fminf(ax, ay) / fmaxf(fmaxf(ax, ay), 1e-12f), s = a * a;
	float r = ((-0.0464964749f * s + 0.15931422f) * s - 0.327622764f) * s * a + a;
	if (ay > ax)
		r = 1.57079637f - r;
	if (x < 0)
		r = 3.14159274f - r;
	return copysignf(r, y);
}
__device__ __forceinline__ V3 unit(V3 v) { return v * (1.f / sqrtf(dot(v, v))); }
__device__ __forceinline__ constexpr int at(int i, int j) { return i * (i + 1) / 2 + j; }  // of a packed lower triangle

//	A = L L' in place, packed; the diagonal holds the reciprocals.
template <int N>
__device__ __forceinline__ void factor(float* A)
{
#pragma unroll
	for (int j = 0; j < N; ++j)
	{
		float d = A[at(j, j)];
#pragma unroll
		for (int k = 0; k < j; ++k)
			d -= A[at(j, k)] * A[at(j, k)];
		const float r = rsqrtf(fmaxf(d, 1e-20f));
		A[at(j, j)] = r;
#pragma unroll
		for (int i = j + 1; i < N; ++i)
		{
			float s = A[at(i, j)];
#pragma unroll
			for (int k = 0; k < j; ++k)
				s -= A[at(i, k)] * A[at(j, k)];
			A[at(i, j)] = s * r;
		}
	}
}
template <int N>
__device__ __forceinline__ void forward(const float* L, float* x)
{
#pragma unroll
	for (int i = 0; i < N; ++i)
	{
		float s = x[i];
#pragma unroll
		for (int k = 0; k < i; ++k)
			s -= L[at(i, k)] * x[k];
		x[i] = s * L[at(i, i)];
	}
}
template <int N>
__device__ __forceinline__ void backward(const float* L, float* x)
{
#pragma unroll
	for (int i = N - 1; i >= 0; --i)
	{
		float s = x[i];
#pragma unroll
		for (int k = i + 1; k < N; ++k)
			s -= L[at(k, i)] * x[k];
		x[i] = s * L[at(i, i)];
	}
}
template <int N>
__device__ __forceinline__ void times(const float* A, const float* x, float* y)
{
#pragma unroll
	for (int i = 0; i < N; ++i)
	{
		float s = 0;
#pragma unroll
		for (int j = 0; j < N; ++j)
			s += A[i >= j ? at(i, j) : at(j, i)] * x[j];
		y[i] = s;
	}
}

struct Sym3  // xx yy zz xy xz yz
{
	float xx, yy, zz, xy, xz, yz;
};
__device__ __forceinline__ V3 operator*(const Sym3& a, V3 v)
{
	return v3(a.xx * v.x + a.xy * v.y + a.xz * v.z, a.xy * v.x + a.yy * v.y + a.yz * v.z, a.xz * v.x + a.yz * v.y + a.zz * v.z);
}
__device__ __forceinline__ void addOuter(Sym3& a, float s, V3 v)
{
	a.xx += s * v.x * v.x, a.yy += s * v.y * v.y, a.zz += s * v.z * v.z;
	a.xy += s * v.x * v.y, a.xz += s * v.x * v.z, a.yz += s * v.y * v.z;
}
//	A point mass's inertia about the origin.
__device__ __forceinline__ void addPoint(Sym3& a, float m, V3 r)
{
	const float d = m * dot(r, r);
	addOuter(a, -m, r);
	a.xx += d, a.yy += d, a.zz += d;
}

//	What a contact is between: the nut and fingertip 0 or 1; the nut and the bolt or the board, or the table; fingertip
//	0 or 1 and the bolt or the board, or the table. (The table's are softer.) Contacts are in this order, but for the last.
enum Kind
{
	kNutFinger = 0,
	kNutHard = 2,
	kNutTable = 3,
	kFingerHard = 4,
	kFingerTable = 6
};
constexpr int kFirstSweeps = 16;  // in a world's first substep, which knows no impulses
constexpr float kAway = 1e9f;  // the residual of a contact that does not touch
//	A contact along n, which points towards the nut, or towards the fingertip if the nut has no part in it.
struct alignas(16) Contact
{
	V3 n;
	float d;   // the distance
	V3 t;      // a tangent; the other: n x t
	float mu;
	V3 r;      // the point from the nut's centre of mass
	float D;   // the rows' stiffness
	V3 y;      // the rows' residuals along n, mu t, mu n x t
	int kind;
	union
	{
		V3 dy;       // their change along a Newton step
		float p[4];  // the sweeps' impulses along n + mu t, n - mu t, n + mu u, n - mu u
	};
	float A[6], none[2];  // (for the sweeps: velocity along n, mu t, mu u per impulse along them)
};
struct OldContact  // what the sweeps keep of a contact when the geometry is looked at anew
{
	V3 r;
	int kind;
	float p[4];
};

//	What the sweeps keep of a world between launches, and where the world was then: if it is not there any more, it has
//	been reset, and there is nothing to start from.
struct Kept
{
	float q[7], nut[3], joint[kArm];
	int olds;
	OldContact old[kMaxContacts];
};

struct World
{
	//	the state
	float q[7], qd[7];
	V3 nutC, nutV, nutW;
	Q4 nutQ;
	V3 boardP, boltP;
	Q4 boardQ, boltQ;
	//	from the last look: the arm's axes through the wrist, its inertia, the wrist
	V3 z[kArm], zv[kArm];     // a joint's angular and the wrist's linear velocity per joint speed
	V3 wrist;
	Q4 wristQ;
	float M[21], Mh[21];      // the mass matrix; the factors of it with the step's damping
	float bias[kArm];
	V3 slide[2];              // a fingertip's velocity per finger joint speed
	V3 tip[2];
	Q4 tipQ[2];
	Sym3 nutI;
	Contact c[kMaxContacts];
	int contacts, onFinger, onNut;  // how many; the first so many are on nut and finger; on the nut
	float gap, gapRate;       // between the empty fingers
	int finger;               // the one nutFinger looks at
	int olds;
	OldContact old[kMaxContacts];
};

//	The wrist's link with the gripper on it: mass, centre and inertia about it, in the wrist's frame.
struct Hand
{
	float m;
	V3 c;
	Sym3 I;
};
__device__ __forceinline__ Hand hand(const Gripper& G, const float* scale, float g)
{
	const float C = cosf(g), S = sinf(g);
	Hand h;
	h.m = dscene::kMass[6] * scale[6];
	const V3 own = v3(dscene::kCom + 18);
	V3 first = h.m * own;
	const float* i = dscene::kInertia + 36;
	const float s6 = scale[6];
	h.I = {s6 * i[0] + G.inertia[0], s6 * i[1] + G.inertia[1], s6 * i[2] + G.inertia[2],
		   s6 * i[3] + G.inertia[3], s6 * i[4] + G.inertia[4], s6 * i[5] + G.inertia[5]};
	addPoint(h.I, h.m, own);
	for (int k = 0; k < 6; ++k)
	{
		const float m = G.mass[k] * scale[7 + k];
		const V3 p = G.la[k] + C * G.lb[k] + S * G.lc[k];
		h.m += m;
		first += m * p;
		addPoint(h.I, m, p);
	}
	h.c = first * (1 / h.m);
	addPoint(h.I, -h.m, h.c);
	return h;
}

//	The arm's kinematics, mass matrix (composite bodies, about the wrist) and velocity forces (Newton-Euler).
__device__ __noinline__ void armDynamics(const float* q, const float* qd, const float* armature, const float* scale, const Hand& h,
										 V3* z, V3* zv, V3& wrist, Q4& wristQ, float* M, float* bias)
{
	V3 p[kArm], c[kArm];
	Sym3 I[kArm];
	float m[kArm];
	V3 at0 = v3(0, 0, 0);
	Q4 r = q4(0, 0, 0, 1);
#pragma unroll
	for (int i = 0; i < kArm; ++i)
	{
		at0 += rotate(r, v3(dscene::kJointTranslation + 3 * (i + 1)));
		r = r * q4(dscene::kJointRotation + 4 * (i + 1));
		p[i] = at0;
		z[i] = zAxis(r);
		r = r * aboutZ(q[i]);
		const V3 X = xAxis(r), Y = yAxis(r), Z = z[i];
		if (i < kArm - 1)
		{
			const float* d = dscene::kInertia + 6 * (i + 1);
			const float s = scale[i + 1];
			m[i] = s * dscene::kMass[i + 1];
			const float* k = dscene::kCom + 3 * (i + 1);
			c[i] = at0 + k[0] * X + k[1] * Y + k[2] * Z;
			I[i] = {0, 0, 0, 0, 0, 0};
			addOuter(I[i], s * d[0], X), addOuter(I[i], s * d[1], Y), addOuter(I[i], s * d[2], Z);
		}
		else
		{
			m[i] = h.m;
			c[i] = at0 + h.c.x * X + h.c.y * Y + h.c.z * Z;
			//	R I R': the columns of R I, then outer products with R's
			const V3 a = h.I.xx * X + h.I.xy * Y + h.I.xz * Z, b = h.I.xy * X + h.I.yy * Y + h.I.yz * Z,
					 e = h.I.xz * X + h.I.yz * Y + h.I.zz * Z;
			I[i] = {a.x * X.x + b.x * Y.x + e.x * Z.x, a.y * X.y + b.y * Y.y + e.y * Z.y, a.z * X.z + b.z * Y.z + e.z * Z.z,
					a.x * X.y + b.x * Y.y + e.x * Z.y, a.x * X.z + b.x * Y.z + e.x * Z.z, a.y * X.z + b.y * Y.z + e.y * Z.z};
		}
	}
	wrist = p[kArm - 1];
	wristQ = normalized(r);
	V3 F[kArm], N[kArm];
	{
		V3 w = v3(0, 0, 0), al = v3(0, 0, 0), ac = v3(0, 0, 0), last = p[0];
#pragma unroll
		for (int i = 0; i < kArm; ++i)
		{
			const V3 d = p[i] - last;
			ac += cross(al, d) + cross(w, cross(w, d));
			last = p[i];
			al += qd[i] * cross(w, z[i]);
			w += qd[i] * z[i];
			const V3 rc = c[i] - p[i];
			F[i] = m[i] * (ac + cross(al, rc) + cross(w, cross(w, rc)));
			N[i] = I[i] * al + cross(w, I[i] * w);
		}
	}
	float cm = 0;
	V3 ch = v3(0, 0, 0), f = v3(0, 0, 0), n = v3(0, 0, 0);
	Sym3 cI = {0, 0, 0, 0, 0, 0};
#pragma unroll
	for (int i = 0; i < kArm; ++i)
		zv[i] = cross(z[i], wrist - p[i]);
#pragma unroll
	for (int i = kArm - 1; i >= 0; --i)
	{
		const V3 r0 = c[i] - wrist;
		cm += m[i];
		ch += m[i] * r0;
		cI.xx += I[i].xx, cI.yy += I[i].yy, cI.zz += I[i].zz, cI.xy += I[i].xy, cI.xz += I[i].xz, cI.yz += I[i].yz;
		addPoint(cI, m[i], r0);
		const V3 mom = cm * zv[i] + cross(z[i], ch), L = cI * z[i] + cross(ch, zv[i]);
#pragma unroll
		for (int j = 0; j <= i; ++j)
			M[at(i, j)] = dot(z[j], L) + dot(zv[j], mom);
		M[at(i, i)] += armature[i];
		f += F[i];
		n += N[i] + cross(r0, F[i]);
		bias[i] = dot(z[i], n) + dot(zv[i], f);
	}
}

//	solref (0.005, 1), solimp 0.99: the nut, the bolt, the board, the fingers. With the table: the mean with its own.
constexpr float kImp = 0.99f, kStiff = kImp / (kImp * kImp * 0.005f * 0.005f), kDamp = 2 / (kImp * 0.005f);
constexpr float kImpT = 0.95f, kStiffT = kImpT / (0.97f * 0.97f * 0.0038f * 0.0038f), kDampT = 2 / (0.97f * 0.0038f);
__device__ __forceinline__ void add(World& w, V3 n, V3 point, float d, float mu, float weight, int nut, int finger, bool table = false)
{
	if (w.contacts >= kMaxContacts)
		return;
	const float imp = table ? kImpT : kImp;
	Contact& c = w.c[w.contacts++];
	c.n = n;
	//	(MuJoCo's frame: the pyramid's edges lie along its tangents)
	V3 y = fabsf(n.y) < 0.5f ? v3(0, 1, 0) : v3(0, 0, 1);
	c.t = unit(y - dot(n, y) * n);
	c.r = point - w.nutC;
	c.d = d;
	c.mu = mu;
	c.D = imp / (1 - imp) * 10.f / (2 * mu * mu * (1 + mu * mu) * weight);
	c.kind = nut ? (finger ? kNutFinger + finger - 1 : table ? kNutTable : kNutHard) : (table ? kFingerTable : kFingerHard) + finger - 1;
}

//	The deepest point of each sector around the bolt, for either flank. Five sectors at least: with four, the deepest
//	points can all lie next to one diameter, where the sectors meet; nothing then keeps the nut from tilting about it, and
//	between two looks the gripper tilts it across a thread, where it wedges (15 % of the episodes; the source's: 1 to 2 %).
constexpr int kSectors = 6;
__device__ __forceinline__ int sector(float turned)  // -0.5..0.5
{
	return min(kSectors - 1, max(0, int((turned + 0.5f) * kSectors)));
}
__device__ __noinline__ void threadContacts(World& w, const Gripper& G, float mu, float weight)
{
	const V3 root = w.nutC - rotate(w.nutQ, v3(dscene::kNutCom));
	const V3 o = unrotate(w.boltQ, root - w.boltP);
	const Q4 rel = conj(w.boltQ) * w.nutQ;
	const V3 X = xAxis(rel), Y = yAxis(rel), Z = zAxis(rel);
	const V3 mid = o + kNutMid * Z;
	if (mid.z > kBoltEnd + 0.0185f || mid.x * mid.x + mid.y * mid.y > 0.0255f * 0.0255f)
		return;
	const V3 bx = xAxis(w.boltQ), by = yAxis(w.boltQ), bz = zAxis(w.boltQ);
	constexpr float C30 = 0.8660254f, turn = 0.15915494f;
	float best[2 * kSectors];
	int which[2 * kSectors];
#pragma unroll
	for (int k = 0; k < 2 * kSectors; ++k)
		best[k] = kMargin, which[k] = -1;
	for (int k = 0; k < G.nutPoints; ++k)
	{
		const float4 s = gNutPoints[k];
		const V3 p = o + s.x * X + s.y * Y + s.z * Z;
		const float r2 = p.x * p.x + p.y * p.y;
		if (p.z > kBoltEnd + kMargin || r2 > (kBoltCrest + kMargin) * (kBoltCrest + kMargin))
			continue;
		const float r = sqrtf(r2);
		const float turned = turn * fastAtan2(p.y, p.x);
		float u = p.z * (1 / P) - turned;
		u -= rintf(u);
		float d = (kFlank * (r - kBoltRoot) - P * fabsf(u)) * C30 - kFacets;
		d = fmaxf(fmaxf(d, r - kBoltCrest), fmaxf(p.z - kBoltEnd, (r - kChamfer - (kBoltEnd - p.z)) * 0.70710678f));
		const int bin = (u > 0) + 2 * sector(turned);
		if (d < best[bin])
			best[bin] = d, which[bin] = k;
	}
	for (int b = 0; b < 2 * kSectors; ++b)
	{
		if (which[b] < 0)
			continue;
		const float4 s = gNutPoints[which[b]];
		const V3 p = o + s.x * X + s.y * Y + s.z * Z;
		const float r = sqrtf(p.x * p.x + p.y * p.y), ir = 1 / r, d = best[b];
		V3 n;
		if (d == p.z - kBoltEnd)
			n = v3(0, 0, 1);
		else if (d == r - kBoltCrest)
			n = v3(p.x * ir, p.y * ir, 0);
		else if (d == (r - kChamfer - (kBoltEnd - p.z)) * 0.70710678f)
			n = v3(0.70710678f * p.x * ir, 0.70710678f * p.y * ir, 0.70710678f);
		else
		{
			const float side = b & 1 ? -1.f : 1.f, lead = side * P * turn * ir;
			n = unit(v3(kFlank * p.x * ir + lead * p.y * ir, kFlank * p.y * ir - lead * p.x * ir, side));
		}
		const V3 e = p - 0.5f * d * n;
		add(w, n.x * bx + n.y * by + n.z * bz, w.boltP + e.x * bx + e.y * by + e.z * bz, d, mu, weight, 1, 0);
	}
	//	the bolt's end in the nut: only where the nut is near it
	if (mid.z < kBoltEnd - 0.0095f - (Z.z * Z.z < 0.99f ? 0.004f : 0.f))
		return;
	const V3 nx = xAxis(w.nutQ), ny = yAxis(w.nutQ), nz = zAxis(w.nutQ);
#pragma unroll
	for (int k = 0; k < kSectors; ++k)
		best[k] = kMargin, which[k] = -1;
	auto inNut = [&](V3 e, V3& out)  // the nut's signed distance, its outward normal in its frame
	{
		const float x = e.x, y = e.y * (1 / kSqueeze), r = sqrtf(x * x + y * y) + 1e-9f, ir = 1 / r;
		float u = e.z * (1 / P) - turn * fastAtan2(y, x) - kNutPhase;
		u -= rintf(u);
		float d = (P * fabsf(u) - kFlank * (r - kNutTip)) * C30 - kFacets;
		const float side = u > 0 ? 1.f : -1.f, lead = side * P * turn * ir;
		out = v3(-kFlank * x * ir + lead * y * ir, -kFlank * y * ir - lead * x * ir, side);
		const float a = kSideX * fabsf(e.x) + kSideY * fabsf(e.y) - kSide, b = fabsf(e.x) - kCornerX;
		if (a > d)
			d = a, out = v3(copysignf(kSideX, e.x), copysignf(kSideY, e.y), 0);
		if (b > d)
			d = b, out = v3(copysignf(1.f, e.x), 0, 0);
		const float h = fabsf(e.z - kNutMid) - kNutHalf;
		if (h > d)
			d = h, out = v3(0, 0, e.z > kNutMid ? 1.f : -1.f);
		return d;
	};
	for (int k = 0; k < G.boltPoints; ++k)
	{
		const float4 s = gBoltPoints[k];
		const V3 e = v3(s.x, s.y, s.z) - o;
		V3 n;
		const float d = inNut(v3(dot(e, X), dot(e, Y), dot(e, Z)), n);
		const int bin = int(s.w);
		if (d < best[bin])
			best[bin] = d, which[bin] = k;
	}
	for (int b = 0; b < kSectors; ++b)
	{
		if (which[b] < 0)
			continue;
		const float4 s = gBoltPoints[which[b]];
		const V3 e = v3(s.x, s.y, s.z) - o;
		V3 n;
		const float d = inNut(v3(dot(e, X), dot(e, Y), dot(e, Z)), n);
		n = -unit(n);
		add(w, n.x * nx + n.y * ny + n.z * nz, w.boltP + s.x * bx + s.y * by + s.z * bz, d, mu, weight, 1, 0);
	}
}

//	A convex polygon's part with dot(n, v) <= offset.
constexpr int kPolygon = 12;
__device__ __forceinline__ int clip(V3* v, int count, V3 n, float offset)
{
	V3 out[kPolygon];
	int m = 0;
	for (int i = 0; i < count; ++i)
	{
		const V3 a = v[i], b = v[i + 1 < count ? i + 1 : 0];
		const float da = dot(n, a) - offset, db = dot(n, b) - offset;
		if (da <= 0 && m < kPolygon)
			out[m++] = a;
		if ((da < 0) != (db < 0) && da != db && m < kPolygon)
			out[m++] = a + (da / (da - db)) * (b - a);
	}
	for (int i = 0; i < m; ++i)
		v[i] = out[i];
	return m;
}

__device__ __forceinline__ float hexSupport(V3 L, V3 X, V3 Y, V3 Z)
{
	const float x = fabsf(dot(L, X)), y = fabsf(dot(L, Y)), z = fabsf(dot(L, Z));
	return fmaxf(kCornerX * x + kCornerY * y, kTopY * y) + kNutHalf * z;
}

//	A fingertip: the convex hull of the source's mesh, in the tip's frame with y towards the pad (the right finger is the
//	left one's mirror image, so for one of them this frame is left-handed; nothing below minds). A profile in x, y, wide
//	+-h in z: the flat pad with its rounded end, and a back that slopes away from the end.
constexpr int kTipCorners = 10, kTipFaces = 8;
__constant__ const float gTipX[kTipCorners] = {0.0065f, 0.0405f, 0.0445f, 0.0405f, 0.0414f, 0.0435f, 0.01406f, 0.01373f, 0.0065f, 0.0085f};
__constant__ const float gTipY[kTipCorners] = {0.00736f, 0.00736f, 0.00736f, 0.0027f, 0.0011f, 0.00124f, -0.01135f, -0.01062f, -0.0118f, 0.00297f};
__constant__ const float gTipH[kTipCorners] = {0.010f, 0.011f, 0.007f, 0.011f, 0.0094f, 0.007f, 0.0073f, 0.0081f, 0.0075f, 0.011f};
//	Its faces: the pad, the back, the sides below and at the pad (+-z), the end, the base.
constexpr float kBackX = 0.399f, kBackY = -0.917f, kBack = 0.01602f, kSlantY = -0.21f, kSlantZ = 0.97770f, kSlant = 0.01022f;
__constant__ const float gFaceX[kTipFaces] = {0, kBackX, 0, 0, 0, 0, 1, -1};
__constant__ const float gFaceY[kTipFaces] = {1, kBackY, kSlantY, kSlantY, 0, 0, 0, 0};
__constant__ const float gFaceZ[kTipFaces] = {0, 0, kSlantZ, -kSlantZ, 1, -1, 0, 0};
__constant__ const float gFaceO[kTipFaces] = {0.00736f, kBack, kSlant, kSlant, 0.011f, 0.011f, 0.0445f, -0.0065f};
//	What of a face's plane is face: from, to in x, y, z (1: no limit).
__constant__ const float gFaceFrom[kTipFaces][3] = {{0.0065f, -1, -0.011f}, {0.01406f, -1, -0.0072f}, {0.0075f, -0.011f, -1}, {0.0075f, -0.011f, -1},
													{0.0085f, 0.0026f, -1}, {0.0085f, 0.0026f, -1}, {-1, 0.0018f, -0.0072f}, {-1, -0.0118f, -0.009f}};
__constant__ const float gFaceTo[kTipFaces][3] = {{0.0445f, 1, 0.011f}, {0.0437f, 1, 0.0072f}, {0.041f, 0.0027f, 1}, {0.041f, 0.0027f, 1},
												  {0.0405f, 0.00736f, 1}, {0.0405f, 0.00736f, 1}, {1, 0.00736f, 0.0072f}, {1, 0.00736f, 0.009f}};
//	Its corners that can rest on something (each at +-z).
constexpr int kRestCorners = 11;
__constant__ const float gRestX[kRestCorners] = {0.0085f, 0.0405f, 0.04333f, 0.0445f, 0.0085f, 0.0405f, 0.0433f, 0.0443f, 0.0435f, 0.0414f, 0.01406f};
__constant__ const float gRestY[kRestCorners] = {0.00736f, 0.00736f, 0.00736f, 0.00736f, 0.00297f, 0.00297f, 0.00297f, 0.0023f, 0.00124f, 0.0011f, -0.01135f};
__constant__ const float gRestZ[kRestCorners] = {0.011f, 0.011f, 0.00983f, 0.007f, 0.011f, 0.011f, 0.00983f, 0.0072f, 0.007f, 0.0094f, 0.0073f};
//	The nut's corners, anticlockwise.
__constant__ const float gHexX[6] = {kCornerX, 0, -kCornerX, -kCornerX, 0, kCornerX};
__constant__ const float gHexY[6] = {kCornerY, kTopY, kCornerY, -kCornerY, -kTopY, -kCornerY};

__device__ __forceinline__ float tipSupport(V3 L)
{
	const float z = fabsf(L.z);
	float most = -1;
#pragma unroll
	for (int k = 0; k < kTipCorners; ++k)
		most = fmaxf(most, gTipX[k] * L.x + gTipY[k] * L.y + gTipH[k] * z);
	return most;
}
//	The nearest point of the fingertip to p, which is outside it.
__device__ __forceinline__ V3 nearestOnTip(V3 p)
{
	const float over = kBackX * p.x + kBackY * p.y - kBack;
	if (over > 0)
		p.x -= over * kBackX, p.y -= over * kBackY;
	p.x = clampf(p.x, 0.0065f, 0.0445f);
	p.y = clampf(p.y, -0.0118f, 0.00736f);
	const float h = fminf(0.011f, (kSlant - kSlantY * p.y) * (1 / kSlantZ));
	p.z = clampf(p.z, -h, h);
	return p;
}

//	The nut against a fingertip: separating axes, then the touching faces clipped against each other.
//	(w.finger: which. As an argument it is a constant, which nvcc 13.4 may put into a uniform register, one for the whole
//	warp, and use that again in a branch which only some of the warp's worlds take: the others then read rubbish.)
__device__ __noinline__ void nutFinger(World& w, float weight)
{
	const int f = w.finger;
	const V3 Bx = xAxis(w.tipQ[f]), By = (f ? 1.f : -1.f) * yAxis(w.tipQ[f]), Bz = zAxis(w.tipQ[f]);
	const V3 toNut = w.nutC + rotate(w.nutQ, v3(-dscene::kNutCom[0], -dscene::kNutCom[1], kNutMid - dscene::kNutCom[2])) - w.tip[f];
	auto local = [&](V3 v) { return v3(dot(v, Bx), dot(v, By), dot(v, Bz)); };
	const V3 c = local(toNut), t = c - v3(0.0255f, -0.0015f, 0);
	if (dot(t, t) > 0.044f * 0.044f)
		return;
	const V3 X = local(xAxis(w.nutQ)), Y = local(yAxis(w.nutQ)), Z = local(zAxis(w.nutQ));
	float best = -1e9f;
	int type = 0;  // 0-7 a face of the fingertip, 8-11 of the nut, 12- two edges
	V3 n = v3(0, 1, 0);  // from the fingertip to the nut
#pragma unroll
	for (int k = 0; k < kTipFaces; ++k)
	{
		const V3 L = v3(gFaceX[k], gFaceY[k], gFaceZ[k]);
		const float s = dot(c, L) - gFaceO[k] - hexSupport(L, X, Y, Z);
		if (s > best)
			best = s, type = k, n = L;
	}
	if (best > kMargin)
		return;
	const V3 side[4] = {X, kSideX * X + kSideY * Y, kSideX * X - kSideY * Y, Z};
	const float half[4] = {kCornerX, kSide, kSide, kNutHalf};
#pragma unroll
	for (int k = 0; k < 4; ++k)
	{
		const V3 L = dot(t, side[k]) < 0 ? -side[k] : side[k];
		const float s = dot(c, L) - half[k] - tipSupport(L);
		if (s > best + 2e-5f)
			best = s, type = 8 + k, n = L;
	}
	if (best > kMargin)
		return;
	//	the edges: the tip's along its length, its back, y, z; the nut's
	const V3 edge[4] = {Y, kSideY * X - kSideX * Y, kSideY * X + kSideX * Y, Z};
	const V3 rim[4] = {v3(1, 0, 0), v3(-kBackY, kBackX, 0), v3(0, 0, 1), v3(0, 1, 0)};
	for (int k = 0; k < 16; ++k)
	{
		V3 L = cross(rim[k >> 2], edge[k & 3]);
		const float l2 = dot(L, L);
		if (l2 < 1e-4f)
			continue;
		L = L * (dot(t, L) < 0 ? -rsqrtf(l2) : rsqrtf(l2));
		const float s = dot(c, L) - hexSupport(L, X, Y, Z) - tipSupport(L);
		if (s > best + 5e-5f)
			best = s, type = 12 + k, n = L;
	}
	if (best > kMargin)
		return;
	const V3 nw = n.x * Bx + n.y * By + n.z * Bz;
	auto put = [&](V3 p, float d) { add(w, nw, w.tip[f] + p.x * Bx + p.y * By + p.z * Bz, d, 2.f, weight, 1, f + 1); };
	if (type >= 12)
	{
		//	two edges: the points of them nearest to each other
		const V3 u = rim[(type - 12) >> 2], e = edge[(type - 12) & 3];
		float high = -1, low = 1e9f;
		V3 pb = c, pn = c;
		for (int k = 0; k < kTipCorners; ++k)
		{
			const V3 v = v3(gTipX[k], gTipY[k], copysignf(gTipH[k], n.z));
			const float s = dot(v, n);
			if (s > high)
				high = s, pb = v;
		}
		for (int k = 0; k < 6; ++k)
		{
			const V3 v = c + gHexX[k] * X + gHexY[k] * Y - copysignf(kNutHalf, dot(n, Z)) * Z;
			const float s = dot(v, n);
			if (s < low)
				low = s, pn = v;
		}
		const V3 r = pn - pb;
		const float ue = dot(u, e), s = (dot(r, u) - ue * dot(r, e)) / fmaxf(1 - ue * ue, 1e-6f);
		put(pb + clampf(s, -0.038f, 0.038f) * u + 0.5f * best * n, best);
		return;
	}
	V3 v[kPolygon];
	int count;
	float d[kPolygon];
	if (type < 8)
	{
		//	the nut's face that looks at the fingertip's most, on the fingertip's face
		int face = 0;
		float most = 0;
#pragma unroll
		for (int k = 0; k < 4; ++k)
		{
			const float s = dot(side[k], n);
			if (fabsf(s) > fabsf(most))
				most = s, face = k;
		}
		const float up = most > 0 ? -1.f : 1.f;  // (the face's normal: up * side)
		if (face == 3)
		{
			count = 6;
			for (int k = 0; k < 6; ++k)
				v[k] = c + gHexX[k] * X + gHexY[k] * Y + up * kNutHalf * Z;
		}
		else
		{
			//	side 0: corners 5, 0 (or 2, 3); side 1: 0, 1 (3, 4); side 2: 4, 5 (1, 2)
			const int i = ((face == 0 ? 5 : face == 1 ? 0 : 4) + (up < 0 ? 3 : 0)) % 6, j = (i + 1) % 6;
			const V3 a = c + gHexX[i] * X + gHexY[i] * Y, b = c + gHexX[j] * X + gHexY[j] * Y;
			count = 4;
			v[0] = a - kNutHalf * Z, v[1] = b - kNutHalf * Z, v[2] = b + kNutHalf * Z, v[3] = a + kNutHalf * Z;
		}
		for (int k = 0; k < 6 && count; ++k)
		{
			const int i = k >> 1;
			const float o = k & 1 ? gFaceTo[type][i] : -gFaceFrom[type][i], s = k & 1 ? 1.f : -1.f;
			if (fabsf(o) < 0.9f)
				count = clip(v, count, v3(i == 0 ? s : 0.f, i == 1 ? s : 0.f, i == 2 ? s : 0.f), o);
		}
		if (type == 0)  // the pad's end is rounded, 4 mm: two chords a corner
			for (int k = 0; k < 4 && count; ++k)
			{
				const float cx = k < 2 ? 0.3826834f : 0.9238795f, cz = k < 2 ? 0.9238795f : 0.3826834f;
				count = clip(v, count, v3(cx, 0, k & 1 ? -cz : cz), 0.0405f * cx + 0.007f * cz + 0.0036955f);
			}
		for (int k = 0; k < count; ++k)
			d[k] = dot(v[k], n) - gFaceO[type];
	}
	else
	{
		//	the fingertip's face that looks at the nut's most, on the nut's face
		int face = 0;
		float most = -1;
		for (int k = 0; k < kTipFaces; ++k)
		{
			const float s = gFaceX[k] * n.x + gFaceY[k] * n.y + gFaceZ[k] * n.z;
			if (s > most)
				most = s, face = k;
		}
		const float sz = gFaceZ[face] < 0 ? -1.f : 1.f;
		auto below = [&](float y) { return sz * (kSlant - kSlantY * y) * (1 / kSlantZ); };
		count = 4;
		if (face == 0)
		{
			count = 6;
			v[0] = v3(0.0065f, 0.00736f, -0.0105f), v[1] = v3(0.0413f, 0.00736f, -0.011f), v[2] = v3(0.0445f, 0.00736f, -0.0078f);
			v[3] = v3(0.0445f, 0.00736f, 0.0078f), v[4] = v3(0.0413f, 0.00736f, 0.011f), v[5] = v3(0.0065f, 0.00736f, 0.0105f);
		}
		else if (face == 1)
			v[0] = v3(0.01406f, -0.01135f, -0.0073f), v[1] = v3(0.0437f, 0.00154f, -0.0072f), v[2] = v3(0.0437f, 0.00154f, 0.0072f),
			v[3] = v3(0.01406f, -0.01135f, 0.0073f);
		else if (face < 4)
			v[0] = v3(0.0075f, -0.011f, below(-0.011f)), v[1] = v3(0.0139f, -0.011f, below(-0.011f)), v[2] = v3(0.0407f, 0.0022f, below(0.0022f)),
			v[3] = v3(0.008f, 0.0027f, below(0.0027f));
		else if (face < 6)
			v[0] = v3(0.0085f, 0.0026f, sz * 0.011f), v[1] = v3(0.0405f, 0.0026f, sz * 0.011f), v[2] = v3(0.0405f, 0.00736f, sz * 0.011f),
			v[3] = v3(0.0085f, 0.00736f, sz * 0.011f);
		else
		{
			const float x = face == 6 ? 0.0445f : 0.0065f, y = face == 6 ? 0.0018f : -0.0118f, h = face == 6 ? 0.0072f : 0.009f;
			v[0] = v3(x, y, -h), v[1] = v3(x, 0.00736f, -h), v[2] = v3(x, 0.00736f, h), v[3] = v3(x, y, h);
		}
		const int nf = type - 8;
		for (int k = 0; k < 8 && count; ++k)
			if (k >> 1 != nf)
			{
				const float o = dot(side[k >> 1], c), s = k & 1 ? -1.f : 1.f;
				count = clip(v, count, s * side[k >> 1], s * o + half[k >> 1]);
			}
		const float o = dot(c, n) - half[nf];
		for (int k = 0; k < count; ++k)
			d[k] = o - dot(v[k], n);
	}
	//	at most four: the deepest, the farthest from it, the farthest to either side of their line
	int pick[4] = {-1, -1, -1, -1};
	float low = kMargin;
	for (int k = 0; k < count; ++k)
		if (d[k] < low)
			low = d[k], pick[0] = k;
	if (pick[0] < 0)
		return;
	const V3 v0 = v[pick[0]];
	float far = 1e-8f;
	for (int k = 0; k < count; ++k)
	{
		const V3 e = v[k] - v0;
		if (d[k] < kMargin && dot(e, e) > far)
			far = dot(e, e), pick[1] = k;
	}
	if (pick[1] >= 0)
	{
		const V3 aside = cross(n, v[pick[1]] - v0);
		float lo = -1e-6f, hi = 1e-6f;
		for (int k = 0; k < count; ++k)
		{
			const float s = dot(aside, v[k] - v0);
			if (d[k] < kMargin && s < lo)
				lo = s, pick[2] = k;
			if (d[k] < kMargin && s > hi)
				hi = s, pick[3] = k;
		}
	}
	for (int k = 0; k < 4; ++k)
		if (pick[k] >= 0)
			put(v[pick[k]] - (type < 8 ? 0.5f : -0.5f) * d[pick[k]] * n, d[pick[k]]);
}

//	A point's distance from what it can touch, and what that is: 0 the table (nothing beside it), 1 the board's top,
//	2-5 its sides (+x, -x, +y, -y).
__device__ __forceinline__ float height(const World& w, V3 p, int& on)
{
	const V3 r = unrotate(w.boardQ, p - w.boardP);
	const float dx = fabsf(r.x) - kBoardHalf, dy = fabsf(r.y) - kBoardHalf, dz = r.z - kBoardTop, side = fmaxf(dx, dy);
	on = 0;
	if (side < 0 && dz > side && dz > -0.012f)
		return on = 1, dz;
	const float d = p.x > kTableLeft && p.x < kTableRight && fabsf(p.y) < kTableHalfY ? p.z - kTableTop : 1.f;
	if (side < fminf(d, kMargin) && side > -0.012f && dz < 0 && r.z > 0)
		return on = dx > dy ? (r.x > 0 ? 2 : 3) : (r.y > 0 ? 4 : 5), side;
	return d;
}
__device__ __forceinline__ V3 upFrom(const World& w, int on)
{
	if (on < 2)
		return on ? zAxis(w.boardQ) : v3(0, 0, 1);
	const V3 n = on < 4 ? xAxis(w.boardQ) : yAxis(w.boardQ);
	return on & 1 ? -n : n;
}
//	Whether something of this size about p can touch the table or the board.
__device__ __forceinline__ bool overGround(const World& w, V3 p, float size)
{
	const V3 r = unrotate(w.boardQ, p - w.boardP);
	return p.z - kTableTop < size || fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)) - kBoardHalf, r.z - kBoardTop) < size;
}

//	The board's rim in the nut (w.finger 2) or a fingertip (0, 1), convex shapes given by their faces: where along the rim
//	it is deepest, and the direction across the rim that parts them.
__device__ __noinline__ void rimContacts(World& w, float mu, float weight)
{
	const bool nut = w.finger == 2;
	const Q4 q = nut ? w.nutQ : w.tipQ[w.finger & 1];
	const V3 U = xAxis(q), V = nut ? yAxis(q) : (w.finger ? 1.f : -1.f) * yAxis(q), W = zAxis(q);
	const V3 o = nut ? w.nutC + rotate(q, v3(-dscene::kNutCom[0], -dscene::kNutCom[1], kNutMid - dscene::kNutCom[2])) : w.tip[w.finger & 1];
	const V3 mid = nut ? o : o + kTipX * U - kTipY * V;
	const float R = nut ? 0.019f : 0.0275f;
	const V3 r = unrotate(w.boardQ, mid - w.boardP);
	const V3 bx = xAxis(w.boardQ), by = yAxis(w.boardQ), bz = zAxis(w.boardQ);
	auto face = [&](int k, V3& m, float& off)
	{
		if (!nut)
		{
			m = v3(gFaceX[k], gFaceY[k], gFaceZ[k]), off = gFaceO[k];
			return;
		}
		const float s = k & 1 ? -1.f : 1.f;
		const int a = k >> 1;
		m = a == 3 ? v3(0, 0, s) : a == 0 ? v3(s, 0, 0) : v3(s * kSideX, a == 1 ? s * kSideY : -s * kSideY, 0);
		off = a == 3 ? kNutHalf : a == 0 ? kCornerX : kSide;
	};
	for (int axis = 0; axis < 2; ++axis)
	{
		const float across = axis ? r.y : r.x, along = axis ? r.x : r.y, out = fabsf(across) - kBoardHalf, dz = r.z - kBoardTop;
		if (out * out + dz * dz > R * R || fabsf(along) > kBoardHalf + R)
			continue;
		const float sign = across > 0 ? 1.f : -1.f;
		const V3 outward = sign * (axis ? by : bx), E = axis ? bx : by;
		const V3 A = w.boardP + kBoardHalf * outward + along * E + kBoardTop * bz, c = A - o;
		const V3 a = v3(dot(c, U), dot(c, V), dot(c, W)), e = v3(dot(E, U), dot(E, V), dot(E, W));
		const float first = fmaxf(-R, -kBoardHalf - along), last = fminf(R, kBoardHalf - along);
		float lo = first, hi = last, most = 0, rise = 0, fall = 0;
		V3 rising = v3(0, 0, 0), falling = v3(0, 0, 0);
		for (int i = 0; i < 14; ++i)  // (the deepest face's distance is convex along the rim)
		{
			const float s = 0.5f * (lo + hi);
			float slope = 0;
			V3 best = v3(0, 0, 0);
			most = -1e9f;
#pragma unroll
			for (int k = 0; k < 8; ++k)
			{
				V3 m;
				float off;
				face(k, m, off);
				const float v = dot(m, a + s * e) - off;
				if (v > most)
					most = v, slope = dot(m, e), best = m;
			}
			if (slope > 0)
				hi = s, rise = slope, rising = best;
			else
				lo = s, fall = slope, falling = best;
		}
		V3 n = rise > 0 ? rise * falling - fall * rising : falling;
		const float l = length(n);
		if (l < 1e-6f)
			continue;
		n = (1 / l) * n;
		const float d = rise > 0 ? most * (rise - fall) / l : most;
		const V3 N = -(n.x * U + n.y * V + n.z * W);
		if (d > kMargin || d < -0.012f || dot(N, bz) < -0.02f || dot(N, outward) < -0.02f)
			continue;
		float from = first, to = last;
#pragma unroll
		for (int k = 0; k < 8; ++k)
		{
			V3 m;
			float off;
			face(k, m, off);
			const float slope = dot(m, e), room = most + 5e-5f - (dot(m, a) - off);
			if (slope > 1e-4f)
				to = fminf(to, room / slope);
			else if (slope < -1e-4f)
				from = fmaxf(from, room / slope);
		}
		const bool two = to - from > 0.002f;
		for (int i = 0; i < (two ? 2 : 1); ++i)
			add(w, N, A + (two ? (i ? to : from) : 0.5f * (lo + hi)) * E + 0.5f * d * N, d, mu, weight, nut, nut ? 0 : w.finger + 1);
	}
}

__device__ __noinline__ void planeContacts(World& w, const WorldParams& p, float nutWeight)
{
	//	the nut's twelve corners: of those that touch, the outermost four
	const V3 X = xAxis(w.nutQ), Y = yAxis(w.nutQ), Z = zAxis(w.nutQ);
	const V3 cn = w.nutC + rotate(w.nutQ, v3(-dscene::kNutCom[0], -dscene::kNutCom[1], kNutMid - dscene::kNutCom[2]));
	if (overGround(w, cn, 0.0195f))
	{
		const float cx[6] = {kCornerX, 0, -kCornerX, -kCornerX, 0, kCornerX}, cy[6] = {kCornerY, kTopY, kCornerY, -kCornerY, -kTopY, -kCornerY};
		float reach[4] = {-1e9f, -1e9f, -1e9f, -1e9f}, d[4] = {};
		int pick[4] = {-1, -1, -1, -1};
		int on[4] = {};
		V3 v[4] = {};
		for (int k = 0; k < 12; ++k)
		{
			const V3 e = cn + cx[k % 6] * X + cy[k % 6] * Y + (k < 6 ? -kNutHalf : kNutHalf) * Z;
			int b;
			const float h = height(w, e, b);
			if (h > kMargin || h < -0.012f)
				continue;
			const float s[4] = {e.x - cn.x, cn.x - e.x, e.y - cn.y, cn.y - e.y};
#pragma unroll
			for (int j = 0; j < 4; ++j)
			{
				const float r = s[j] - 20.f * h;  // (deeper corners first)
				if (r > reach[j])
					reach[j] = r, pick[j] = k, d[j] = h, v[j] = e, on[j] = b;
			}
		}
		for (int j = 0; j < 4; ++j)
		{
			bool again = pick[j] < 0;
			for (int i = 0; i < j; ++i)
				again |= pick[i] == pick[j];
			if (again)
				continue;
			const V3 n = upFrom(w, on[j]);
			add(w, n, v[j] - 0.5f * d[j] * n, d[j], fmaxf(p.muNut, on[j] ? p.muBoard : p.muTable), nutWeight, 1, 0,
				!on[j]);
		}
		w.finger = 2;
		rimContacts(w, fmaxf(p.muNut, p.muBoard), nutWeight);
	}
	w.onNut = w.contacts;
	//	the fingertips, and the bolt's end as three balls
	for (int f = 0; f < 2; ++f)
	{
		const V3 x = xAxis(w.tipQ[f]), y = (f ? -1.f : 1.f) * yAxis(w.tipQ[f]), z = zAxis(w.tipQ[f]);
		const V3 mid = w.tip[f] + kTipX * x + kTipY * y;
		if (overGround(w, mid, 0.0275f))
		{
			w.finger = f;
			rimContacts(w, 2.f, kFingerWeight);
			//	of the corners that touch: the deepest, the farthest from it, the farthest from their line
			auto corner = [&](int k)
			{
				const int c = k >> 1;
				return w.tip[f] + gRestX[c] * x - gRestY[c] * y + (k & 1 ? gRestZ[c] : -gRestZ[c]) * z;
			};
			float h[2 * kRestCorners], low = kMargin;
			unsigned char what[2 * kRestCorners];
			int pick[3] = {-1, -1, -1};
			for (int k = 0; k < 2 * kRestCorners; ++k)
			{
				int b;
				h[k] = height(w, corner(k), b);
				what[k] = (unsigned char)b;
				if (h[k] < -0.015f)
					h[k] = 1;
				if (h[k] < low)
					low = h[k], pick[0] = k;
			}
			if (pick[0] >= 0)
			{
				const V3 v0 = corner(pick[0]);
				float far = 1e-6f;
				for (int k = 0; k < 2 * kRestCorners; ++k)
				{
					const V3 e = corner(k) - v0;
					if (h[k] < kMargin && dot(e, e) > far)
						far = dot(e, e), pick[1] = k;
				}
				if (pick[1] >= 0)
				{
					const V3 u = unit(corner(pick[1]) - v0);
					far = 1e-6f;
					for (int k = 0; k < 2 * kRestCorners; ++k)
					{
						const V3 e = cross(corner(k) - v0, u);
						if (h[k] < kMargin && dot(e, e) > far)
							far = dot(e, e), pick[2] = k;
					}
				}
				for (int i = 0; i < 3; ++i)
					if (pick[i] >= 0)
					{
						const int k = pick[i];
						const V3 n = upFrom(w, what[k]);
						add(w, n, corner(k) - 0.5f * h[k] * n, h[k], 2.f, kFingerWeight, 0, f + 1, !what[k]);
					}
			}
		}
		const V3 boltZ = zAxis(w.boltQ), end = w.boltP + (kBoltEnd - kBoltCrest) * boltZ;
		if (dot(mid - end, mid - end) < 0.045f * 0.045f)
		{
			float low = kMargin;
			V3 n = boltZ, point = end;
			for (int k = 0; k < 3; ++k)
			{
				const V3 c = end - 0.0035f * k * boltZ, r = c - w.tip[f];
				const V3 q = nearestOnTip(v3(dot(r, x), -dot(r, y), dot(r, z)));
				const V3 near = w.tip[f] + q.x * x - q.y * y + q.z * z;
				const V3 e = near - c;
				const float dist = sqrtf(dot(e, e));
				if (dist > 1e-6f && dist - kBoltCrest < low)
					low = dist - kBoltCrest, n = e * (1 / dist), point = near - 0.5f * low * n;
			}
			if (low < kMargin)
				add(w, n, point, low, 2.f, kFingerWeight, 0, f + 1);
		}
	}
}

//	The geometry, the masses and the contacts where the world is now.
__device__ __forceinline__ void look(World& w, const Gripper& G, const WorldParams& p, const Hand& h, float nutWeight, float step = kH)
{
	armDynamics(w.q, w.qd, p.armature, p.massScale, h, w.z, w.zv, w.wrist, w.wristQ, w.M, w.bias);
#pragma unroll
	for (int k = 0; k < 21; ++k)
		w.Mh[k] = w.M[k];
#pragma unroll
	for (int i = 0; i < kArm; ++i)
		w.Mh[at(i, i)] += step * p.viscous[i];
	factor<kArm>(w.Mh);
	const float C = cosf(w.q[6]), S = sinf(w.q[6]);
#pragma unroll
	for (int f = 0; f < 2; ++f)
	{
		w.tip[f] = w.wrist + rotate(w.wristQ, G.a[f] + C * G.b[f] + S * G.c[f]);
		w.tipQ[f] = w.wristQ * G.q[f];
		w.slide[f] = rotate(w.wristQ, C * G.c[f] - S * G.b[f]);
	}
	w.gap = G.gapA + C * G.gapB + S * G.gapC;
	w.gapRate = C * G.gapC - S * G.gapB;
	w.nutI = {0, 0, 0, 0, 0, 0};
	addOuter(w.nutI, p.nutMass * dscene::kNutInertiaPerMass[0], xAxis(w.nutQ));
	addOuter(w.nutI, p.nutMass * dscene::kNutInertiaPerMass[1], yAxis(w.nutQ));
	addOuter(w.nutI, p.nutMass * dscene::kNutInertiaPerMass[2], zAxis(w.nutQ));
	w.contacts = 0;
	w.finger = 0;
	nutFinger(w, nutWeight + kFingerWeight);
	w.finger = 1;
	nutFinger(w, nutWeight + kFingerWeight);
	w.onFinger = w.contacts;
	threadContacts(w, G, fmaxf(p.muNut, p.muBolt), nutWeight);
	planeContacts(w, p, nutWeight);
}

//	Velocities (or accelerations) of the bodies that touch, each at the point where the nut's centre of mass was at the
//	last look: with one point for all, a contact has one arm, and a contact of both pushes them with the same wrench.
struct Motion
{
	V3 V, W;  // the wrist's
	float g;  // the finger joint's
	V3 v, w;  // the nut's
};
__device__ __forceinline__ Motion motion(const V3* z, const V3* zv, const float* a, V3 v, V3 w)  // a: 6 arm, 1 finger
{
	Motion m;
	m.V = m.W = v3(0, 0, 0);
#pragma unroll
	for (int i = 0; i < kArm; ++i)
		m.V += a[i] * zv[i], m.W += a[i] * z[i];
	m.g = a[6];
	m.v = v;
	m.w = w;
	return m;
}
//	Of a contact's two sides, the first's less the second's, as a twist: the same for all contacts of a kind.
struct Twist
{
	V3 v, w;
};
__device__ __forceinline__ Twist between(int kind, const Motion& m, const V3* slide)
{
	Twist t = {v3(0, 0, 0), v3(0, 0, 0)};
	if (kind < kFingerHard)
		t = {m.v, m.w};
	if (kind < kNutHard || kind >= kFingerHard)
	{
		const V3 v = m.V + m.g * slide[kind & 1];
		t = kind < kNutHard ? Twist{t.v - v, t.w - m.W} : Twist{v, m.W};
	}
	return t;
}

//	The blocks of a contact's stiffness K (columns) for wrenches (f, r x f).
__device__ __forceinline__ void addStiffness(float* H, const V3* K, V3 r)
{
	V3 A[3], AA[3];
#pragma unroll
	for (int k = 0; k < 3; ++k)
		A[k] = cross(r, K[k]);
	AA[0] = cross(r, v3(A[0].x, A[1].x, A[2].x));
	AA[1] = cross(r, v3(A[0].y, A[1].y, A[2].y));
	AA[2] = cross(r, v3(A[0].z, A[1].z, A[2].z));
	H[at(0, 0)] += K[0].x, H[at(1, 0)] += K[0].y, H[at(1, 1)] += K[1].y;
	H[at(2, 0)] += K[0].z, H[at(2, 1)] += K[1].z, H[at(2, 2)] += K[2].z;
#pragma unroll
	for (int k = 0; k < 3; ++k)
		H[at(3, k)] += A[k].x, H[at(4, k)] += A[k].y, H[at(5, k)] += A[k].z;
	H[at(3, 3)] += AA[0].x, H[at(4, 3)] += AA[0].y, H[at(5, 3)] += AA[0].z;
	H[at(4, 4)] += AA[1].y, H[at(5, 4)] += AA[1].z, H[at(5, 5)] += AA[2].z;
}

//	What a world's thread counted: Newton steps (all, the most in a substep), substeps that ran out of them, contacts
//	(at the looks), the most of them.
struct Counts
{
	int steps, mostSteps, cut, contacts, mostContacts, substeps, cycles;
};

//	An arm joint past its limit (+-2 pi, the elbow's +-pi): a row that pushes it back, side: which way. Its acceleration
//	(or velocity) along side is to be at least aim (with h the step, for velocities); D its stiffness. The source's limits
//	have 1e4 N m/rad and 10 N m s/rad, and the same impedance as its contacts: from 0.9 to 0.95 over a milliradian.
__device__ __forceinline__ unsigned stopsOf(const float* q)
{
	unsigned stops = 0;
#pragma unroll
	for (int i = 0; i < kArm; ++i)
		stops |= unsigned(fabsf(q[i]) > dscene::kUpper[i]) << i;
	return stops;
}
struct Stop
{
	float side, aim, D;
};
__device__ __forceinline__ Stop stopOf(int i, float q, float qd, float frictionD)
{
	const float past = fabsf(q) - dscene::kUpper[i], side = q > 0 ? -1.f : 1.f;
	const float x = fminf(past * 1000, 1.f), y = x < 0.5f ? 2 * x * x : 1 - 2 * (1 - x) * (1 - x), imp = 0.9f + 0.05f * y;
	return {side, 9 / frictionD * (554.017f * imp * past - 0.526316f * side * qd), frictionD * imp / (9 * (1 - imp))};
}

//	The substeps between two looks at the geometry. Each: MuJoCo's constrained accelerations by its Newton method, then
//	the velocities with the damping implicit, then the positions with the new velocities. a: the last substep's
//	accelerations, to start from.
//	Its speed is the stack's: a warp's shares of it must stay in the L1 cache, so contacts are small, and their rows'
//	residuals y are moved along with a instead of being computed from it at each step.
__device__ __forceinline__ void substeps(World& w, const Gripper& G, const WorldParams& p, const float* tau, float target,
										 const float* frictionD, float* a, int most, Counts& counts)
{
	constexpr float kFrictionDamp = 2 / (0.95f * 0.02f);
	constexpr float limitD = 0.18f, limitK = 49500.f, limitB = 52.f, padD = 412.f;
	const float Ig = G.jointInertia;
	const V3 weight = v3(0, 0, -p.nutMass * p.gravity);
	const V3 slide[2] = {w.slide[0], w.slide[1]};
	const Sym3 nutI = w.nutI;
	const int count = w.contacts, onFinger = w.onFinger, onNut = w.onNut;
	V3 z[kArm], zv[kArm];
	{
		const V3 arm = w.nutC - w.wrist;
#pragma unroll
		for (int i = 0; i < kArm; ++i)
			z[i] = w.z[i], zv[i] = w.zv[i] + cross(w.z[i], arm);
	}
	float M[21], qd[7], Ma[7];
#pragma unroll
	for (int k = 0; k < 21; ++k)
		M[k] = w.M[k];
#pragma unroll
	for (int i = 0; i < 7; ++i)
		qd[i] = w.qd[i];
	times<kArm>(M, a, Ma);
	Ma[6] = Ig * a[6];
	Motion fell = {};  // the last substep's velocities before their limits
	for (int k = 0; k < kRefresh; ++k)
	{
		float b[7];  // the smooth forces
#pragma unroll
		for (int i = 0; i < kArm; ++i)
			b[i] = tau[i] - w.bias[i] - p.viscous[i] * qd[i];
		b[6] = clampf(p.gripKp * (target - w.q[6]) - p.gripKd * qd[6], -60.f, 60.f);
		//	the finger joint's own rows: its lower limit, the empty fingers' pads
		const bool low = w.q[6] < 0, shut = w.gap < 0;
		const unsigned stops = stopsOf(w.q);
		const float limitAim = -limitK * w.q[6] - limitB * qd[6];
		const float padAim = -kStiff * w.gap - kDamp * w.gapRate * qd[6];
		//	the contacts' distances, and their rows' residuals aref - J a
		{
			const Motion mv = motion(z, zv, qd, w.nutV, w.nutW), ma = motion(z, zv, a, v3(a + 7), v3(a + 10));
			Twist fall = {}, both = {};
			int kind = -1;
			for (int j = 0; j < count; ++j)
			{
				Contact& c = w.c[j];
				const bool table = c.kind == kNutTable || c.kind >= kFingerTable;
				if (c.kind != kind)
				{
					kind = c.kind;
					if (k)
						fall = between(kind, fell, slide);
					const Twist v = between(kind, mv, slide), q = between(kind, ma, slide);
					const float damp = table ? kDampT : kDamp;
					both = {damp * v.v + q.v, damp * v.w + q.w};
				}
				if (k)
					c.d += kH * dot(c.n, fall.v + cross(fall.w, c.r));
				const V3 q = both.v + cross(both.w, c.r);
				c.y = c.d < 0 ? v3(-(table ? kStiffT : kStiff) * c.d - dot(q, c.n), -c.mu * dot(q, c.t), -c.mu * dot(q, cross(c.n, c.t)))
							  : v3(-kAway, 0, 0);
				c.dy = v3(0, 0, 0);
			}
		}
		//	the rows that are not contacts, at a + alpha x: s and c2 are the cost's slope and curvature along x; which push
		auto others = [&](const float* x, float alpha, float& s, float& c2)
		{
			unsigned which = 0;
#pragma unroll
			for (int i = 0; i < kArm; ++i)
			{
				const float r = frictionD[i] * (-kFrictionDamp * qd[i] - a[i] - alpha * x[i]);
				s -= clampf(r, -p.loss[i], p.loss[i]) * x[i];
				const int sticks = fabsf(r) < p.loss[i], sign = r > 0;
				c2 += sticks ? frictionD[i] * x[i] * x[i] : 0.f;
				which |= unsigned(sticks ? 1 : 2 * sign) << (2 * i);
			}
			if (low)
			{
				const float r = limitAim - a[6] - alpha * x[6];
				if (r > 0)
					s -= limitD * r * x[6], c2 += limitD * x[6] * x[6], which |= 1u << 28;
			}
			for (unsigned left = stops; left; left &= left - 1)
			{
				const int i = __ffs(left) - 1;
				const Stop e = stopOf(i, w.q[i], qd[i], frictionD[i]);
				const float r = e.aim - e.side * (a[i] + alpha * x[i]);
				if (r > 0)
					s -= e.D * r * e.side * x[i], c2 += e.D * x[i] * x[i], which |= 1u << (16 + i);
			}
			if (shut)
			{
				const float r = padAim - w.gapRate * (a[6] + alpha * x[6]), dr = w.gapRate * x[6];
				if (r > 0)
					s -= padD * r * dr, c2 += padD * dr * dr, which |= 1u << 29;
			}
			return which;
		};
		int steps = 0;
		float alpha = 0;
		for (;;)
		{
			//	the gradient, and the stiffness of the rows that push: S, F, T of the contacts so far; of those between nut and
			//	finger (SB, FB, TB); of all the nut's (Kn). The finger joint's column: Gl, Ga, its own Kgg.
			const V3 av = v3(a + 7), Ia = nutI * v3(a + 10);
			V3 fn = p.nutMass * av - weight, tn = Ia, F = v3(0, 0, 0), T = F, FB = F, TB = F, Gl = F, Ga = F, GlB = F, GaB = F;
			float gr = 0, Kgg = 0;
			float S[21], SB[21], Kn[21];
#pragma unroll
			for (int i = 0; i < 21; ++i)
				S[i] = SB[i] = Kn[i] = 0;
			bool both = false, robot = false;
			for (int j = 0;; ++j)
			{
				if (j == onFinger)
				{
#pragma unroll
					for (int i = 0; i < 21; ++i)
						SB[i] = S[i];
					FB = F, TB = T, GlB = Gl, GaB = Ga;
				}
				if (j == onNut)
				{
#pragma unroll
					for (int i = 0; i < 21; ++i)
						Kn[i] = S[i], S[i] = 0;
					fn -= F, tn -= T;
					F = T = v3(0, 0, 0);
				}
				if (j >= count)
					break;
				Contact& c = w.c[j];
				V3 y = c.y;
				if (steps)
				{
					y += alpha * c.dy;
					c.y = y;
				}
				const float e1 = y.x + y.y, e2 = y.x - y.y, e3 = y.x + y.z, e4 = y.x - y.z;
				const int s1 = e1 > 0, s2 = e2 > 0, s3 = e3 > 0, s4 = e4 > 0;
				if (!(s1 | s2 | s3 | s4))
					continue;
				const V3 n = c.n, t = c.t, u = cross(n, t), r = c.r;
				const float D = c.D, mu = c.mu, Dm = D * mu, Dmm = Dm * mu;
				const float p1 = s1 * e1, p2 = s2 * e2, p3 = s3 * e3, p4 = s4 * e4;
				const V3 f = (D * (p1 + p2 + p3 + p4)) * n + (Dm * (p1 - p2)) * t + (Dm * (p3 - p4)) * u;
				//	K: the sum of D e e' over the pushing edges e = n +- mu t
				const float kn = D * (s1 + s2 + s3 + s4), k1 = Dm * (s1 - s2), k2 = Dm * (s3 - s4), q1 = Dmm * (s1 + s2), q2 = Dmm * (s3 + s4);
				const V3 rown = kn * n + k1 * t + k2 * u, row1 = k1 * n + q1 * t, row2 = k2 * n + q2 * u;
				const V3 K[3] = {n.x * rown + t.x * row1 + u.x * row2, n.y * rown + t.y * row1 + u.y * row2, n.z * rown + t.z * row1 + u.z * row2};
				F += f;
				T += cross(r, f);
				addStiffness(S, K, r);
				if (c.kind < kNutHard || c.kind >= kFingerHard)
				{
					robot = true;
					both |= c.kind < kNutHard;
					const V3 e = slide[c.kind & 1];
					const V3 Ke = e.x * K[0] + e.y * K[1] + e.z * K[2];
					gr += c.kind < kNutHard ? dot(e, f) : -dot(e, f);
					Gl += Ke, Ga += cross(r, Ke);
					Kgg += dot(e, Ke);
				}
			}
			const V3 fr = FB - F, tr = TB - T;
			float g[7], extra[7];
#pragma unroll
			for (int i = 0; i < kArm; ++i)
			{
				const float r = frictionD[i] * (-kFrictionDamp * qd[i] - a[i]);
				g[i] = Ma[i] - b[i] - clampf(r, -p.loss[i], p.loss[i]) + dot(zv[i], fr) + dot(z[i], tr);
				extra[i] = fabsf(r) < p.loss[i] ? frictionD[i] : 0.f;
			}
			g[6] = Ma[6] - b[6] + gr;
			extra[6] = 0;
			if (low && limitAim - a[6] > 0)
				g[6] -= limitD * (limitAim - a[6]), extra[6] += limitD;
			for (unsigned left = stops; left; left &= left - 1)
			{
				const int i = __ffs(left) - 1;
				const Stop e = stopOf(i, w.q[i], qd[i], frictionD[i]);
				const float r = e.aim - e.side * a[i];
				if (r > 0)
					g[i] -= e.D * r * e.side, extra[i] += e.D;
			}
			if (shut && padAim - w.gapRate * a[6] > 0)
				g[6] -= padD * w.gapRate * (padAim - w.gapRate * a[6]), extra[6] += padD * w.gapRate * w.gapRate;
			if (steps >= most)
				break;

			//	the step: the nut's block out of the way first, then the seven joints
			Kn[at(0, 0)] += p.nutMass, Kn[at(1, 1)] += p.nutMass, Kn[at(2, 2)] += p.nutMass;
			Kn[at(3, 3)] += nutI.xx, Kn[at(4, 4)] += nutI.yy, Kn[at(5, 5)] += nutI.zz;
			Kn[at(4, 3)] += nutI.xy, Kn[at(5, 3)] += nutI.xz, Kn[at(5, 4)] += nutI.yz;
			float x[7], yn[6] = {-fn.x, -fn.y, -fn.z, -tn.x, -tn.y, -tn.z};
			factor<6>(Kn);
			forward<6>(Kn, yn);
			float H[28];
#pragma unroll
			for (int i = 0; i < 28; ++i)
				H[i] = i < 21 ? M[i] : 0.f;
			H[at(6, 6)] = Ig + Kgg;
#pragma unroll
			for (int i = 0; i < 7; ++i)
				H[at(i, i)] += extra[i], x[i] = -g[i];
			float X[42];  // (the nut's factor)^-1 times SB and the finger's column: 7 columns of 6
			if (robot)
			{
				float Kg[6] = {Gl.x, Gl.y, Gl.z, Ga.x, Ga.y, Ga.z};
				V3 rl = v3(0, 0, 0), ra = v3(0, 0, 0);
#pragma unroll
				for (int i = 0; i < 21; ++i)
					S[i] += SB[i];
				if (both)
				{
					const float last[6] = {GlB.x, GlB.y, GlB.z, GaB.x, GaB.y, GaB.z};
					float r[7];
#pragma unroll
					for (int i = 0; i < 7; ++i)
					{
#pragma unroll
						for (int j = 0; j < 6; ++j)
							X[6 * i + j] = i == 6 ? last[j] : SB[i >= j ? at(i, j) : at(j, i)];
						forward<6>(Kn, X + 6 * i);
						r[i] = 0;
#pragma unroll
						for (int j = 0; j < 6; ++j)
							r[i] += X[6 * i + j] * yn[j];
#pragma unroll
						for (int j = 0; j <= i; ++j)
						{
							float s = 0;
#pragma unroll
							for (int l = 0; l < 6; ++l)
								s += X[6 * i + l] * X[6 * j + l];
							if (i < 6)
								S[at(i, j)] -= s;
							else if (j < 6)
								Kg[j] -= s;
							else
								H[at(6, 6)] -= s;
						}
					}
					rl = v3(r), ra = v3(r + 3);
					x[6] += r[6];
				}
				//	J' S J with the wrist's Jacobian (zv, z)
#pragma unroll
				for (int i = 0; i < kArm; ++i)
				{
					const float s[6] = {zv[i].x, zv[i].y, zv[i].z, z[i].x, z[i].y, z[i].z};
					float u[6];
					times<6>(S, s, u);
#pragma unroll
					for (int j = 0; j <= i; ++j)
						H[at(i, j)] += dot(zv[j], v3(u)) + dot(z[j], v3(u + 3));
					H[at(6, i)] += dot(zv[i], v3(Kg)) + dot(z[i], v3(Kg + 3));
					x[i] += dot(zv[i], rl) + dot(z[i], ra);
				}
			}
			factor<7>(H);
			forward<7>(H, x);
			backward<7>(H, x);
			Motion d = motion(z, zv, x, v3(0, 0, 0), v3(0, 0, 0));
			if (both)
			{
				const float t[7] = {d.V.x, d.V.y, d.V.z, d.W.x, d.W.y, d.W.z, x[6]};
#pragma unroll
				for (int i = 0; i < 7; ++i)
#pragma unroll
					for (int j = 0; j < 6; ++j)
						yn[j] += X[6 * i + j] * t[i];
			}
			backward<6>(Kn, yn);
			d.v = v3(yn), d.w = v3(yn + 3);

			//	how far: along the step the cost is a parabola between the rows' switches; Newton's method on its slope, kept
			//	between the last points on either side of the minimum (it can bounce between two pieces for ever)
			float Mx[7];
			times<kArm>(M, x, Mx);
			Mx[6] = Ig * x[6];
			float s0 = p.nutMass * dot(av, d.v) - dot(weight, d.v) + dot(Ia, d.w), s1 = p.nutMass * dot(d.v, d.v) + dot(nutI * d.w, d.w);
			float slope0 = dot(fn, d.v) + dot(tn, d.w);
#pragma unroll
			for (int i = 0; i < 7; ++i)
				s0 += (Ma[i] - b[i]) * x[i], s1 += Mx[i] * x[i], slope0 += g[i] * x[i];
			//	a full step first; if it switches no row it is exact
			float none = 0, s = s0 + s1, c2 = s1;
			bool exact = others(x, 1, s, c2) == others(x, 0, none, none);
			{
				Twist q = {};
				int kind = -1;
				for (int j = 0; j < count; ++j)
				{
					Contact& c = w.c[j];
					const V3 y = c.y;
					if (y.x <= -kAway)
						continue;
					if (c.kind != kind)
						kind = c.kind, q = between(kind, d, slide);
					const V3 r = q.v + cross(q.w, c.r);
					const V3 l = v3(-dot(r, c.n), -c.mu * dot(r, c.t), -c.mu * dot(r, cross(c.n, c.t)));
					c.dy = l;
					const float e[4] = {y.x + y.y, y.x - y.y, y.x + y.z, y.x - y.z}, m[4] = {l.x + l.y, l.x - l.y, l.x + l.z, l.x - l.z};
					float sum = 0, square = 0;
#pragma unroll
					for (int i = 0; i < 4; ++i)
					{
						const float then = e[i] + m[i];
						if (then > 0)
							sum += then * m[i], square += m[i] * m[i];
						exact &= (then > 0) == (e[i] > 0);
					}
					s += c.D * sum, c2 += c.D * square;
				}
			}
			alpha = 1;
			if (!exact)
			{
				float under = 0, over = 1e9f;
				for (int l = 0;; ++l)
				{
					if (fabsf(s) <= 1e-3f * fabsf(slope0))
						break;
					(s < 0 ? under : over) = alpha;
					alpha -= s / c2;
					if (alpha <= under || alpha >= over)
						alpha = over < 1e9f ? 0.5f * (under + over) : 2 * under;
					if (l == 11)
						break;
					s = s0 + alpha * s1, c2 = s1;
					others(x, alpha, s, c2);
					for (int j = 0; j < count; ++j)
					{
						const Contact& c = w.c[j];
						const V3 l = c.dy, y = c.y + alpha * l;
						const float e[4] = {y.x + y.y, y.x - y.y, y.x + y.z, y.x - y.z}, m[4] = {l.x + l.y, l.x - l.y, l.x + l.z, l.x - l.z};
						float sum = 0, square = 0;
#pragma unroll
						for (int i = 0; i < 4; ++i)
							if (e[i] > 0)
								sum += e[i] * m[i], square += m[i] * m[i];
						s += c.D * sum, c2 += c.D * square;
					}
				}
			}
#pragma unroll
			for (int i = 0; i < 7; ++i)
				a[i] += alpha * x[i], Ma[i] += alpha * Mx[i];
#pragma unroll
			for (int i = 0; i < 6; ++i)
				a[7 + i] += alpha * yn[i];
			++steps;
			if (exact || -slope0 < kTolerance)
				break;
		}
		counts.steps += steps;
		counts.mostSteps = max(counts.mostSteps, steps);
		counts.cut += steps >= most;
#ifdef NUT_PROBE
		NUT_PROBE(w, a);  // (for looking at single worlds)
#endif
		//	the step in time
		float dv[7];
#pragma unroll
		for (int i = 0; i < 7; ++i)
			dv[i] = kH * Ma[i];
		forward<kArm>(w.Mh, dv);
		backward<kArm>(w.Mh, dv);
		dv[6] /= Ig + kH * p.gripKd;
#pragma unroll
		for (int i = 0; i < 7; ++i)
			qd[i] += dv[i], w.q[i] += kH * qd[i];
		w.nutV += kH * v3(a + 7);
		w.nutW += kH * v3(a + 10);
		w.nutC += kH * w.nutV;
		w.nutQ = integrated(w.nutQ, w.nutW, kH);
		w.gap += kH * w.gapRate * qd[6];
		fell = motion(z, zv, qd, w.nutV, w.nutW);
		//	the source limits the speeds after the positions have moved with the unlimited ones
#pragma unroll
		for (int i = 0; i < 7; ++i)
			qd[i] = clampf(qd[i], -dscene::kSpeedLimit[i], dscene::kSpeedLimit[i]);
	}
#pragma unroll
	for (int i = 0; i < 7; ++i)
		w.qd[i] = qd[i];
}

//	The other solver, for the long early part of a training: Gauss-Seidel sweeps over the impulses of the same rows,
//	small steps instead of many sweeps (TGS): each substep starts from the last one's impulses. With enough sweeps it
//	ends where Newton's method does.
struct Sym6
{
	float s[21];
};
struct Sweeper
{
	V3 z[kArm], zv[kArm];  // the joints' axes at the contacts' common point
	float inverse[21];     // of the arm's mass matrix
	float B[kArm][6];      // the joints' speeds per impulse on the wrist
	float L[21];           // the wrist's twist per impulse on it
	Sym3 nutI;             // the inverse of the nut's
	V3 slide[2];
};
__device__ __forceinline__ Sym3 inverseOf(const Sym3& a)
{
	const float x = a.yy * a.zz - a.yz * a.yz, y = a.xz * a.yz - a.xy * a.zz, z = a.xy * a.yz - a.xz * a.yy;
	const float d = 1 / (a.xx * x + a.xy * y + a.xz * z);
	return {d * x, d * (a.xx * a.zz - a.xz * a.xz), d * (a.xx * a.yy - a.xy * a.xy), d * y, d * z, d * (a.xy * a.xz - a.xx * a.yz)};
}
__device__ __forceinline__ void kick(const float* L, float sign, V3 f, V3 t, V3& V, V3& W)
{
	const float x[6] = {sign * f.x, sign * f.y, sign * f.z, sign * t.x, sign * t.y, sign * t.z};
	float y[6];
	times<6>(L, x, y);
	V += v3(y), W += v3(y + 3);
}

//	After a look: what the sweeps need of the masses and of each contact, and its impulses: those of the nearest
//	contact of its kind before the look.
__device__ __forceinline__ void prepare(World& w, const Gripper& G, const WorldParams& p, Sweeper& s)
{
	const V3 arm = w.nutC - w.wrist;
	float F[21], J[6][kArm];
#pragma unroll
	for (int k = 0; k < 21; ++k)
		F[k] = w.M[k];
	factor<kArm>(F);
#pragma unroll
	for (int i = 0; i < kArm; ++i)
	{
		s.z[i] = w.z[i], s.zv[i] = w.zv[i] + cross(w.z[i], arm);
		J[0][i] = s.zv[i].x, J[1][i] = s.zv[i].y, J[2][i] = s.zv[i].z, J[3][i] = s.z[i].x, J[4][i] = s.z[i].y, J[5][i] = s.z[i].z;
	}
#pragma unroll
	for (int k = 0; k < 6; ++k)
		forward<kArm>(F, J[k]);
#pragma unroll
	for (int i = 0; i < 6; ++i)
#pragma unroll
		for (int j = 0; j <= i; ++j)
		{
			float sum = 0;
#pragma unroll
			for (int k = 0; k < kArm; ++k)
				sum += J[i][k] * J[j][k];
			s.L[at(i, j)] = sum;
		}
#pragma unroll
	for (int k = 0; k < 6; ++k)
	{
		backward<kArm>(F, J[k]);
#pragma unroll
		for (int i = 0; i < kArm; ++i)
			s.B[i][k] = J[k][i];
	}
#pragma unroll
	for (int j = 0; j < kArm; ++j)
	{
		float e[kArm] = {};
		e[j] = 1;
		forward<kArm>(F, e);
		backward<kArm>(F, e);
#pragma unroll
		for (int i = j; i < kArm; ++i)
			s.inverse[at(i, j)] = e[i];
	}
	s.nutI = inverseOf(w.nutI);
	s.slide[0] = w.slide[0], s.slide[1] = w.slide[1];
	const float im = 1 / p.nutMass, ig = 1 / G.jointInertia;
	for (int j = 0; j < w.contacts; ++j)
	{
		Contact& c = w.c[j];
		c.t = c.mu * c.t;
		const V3 dir[3] = {c.n, c.t, cross(c.n, c.t)};
		V3 arms[3];
#pragma unroll
		for (int k = 0; k < 3; ++k)
			arms[k] = cross(c.r, dir[k]);
		float A[6] = {};
		if (c.kind < kFingerHard)
#pragma unroll
			for (int k = 0; k < 3; ++k)
			{
				const V3 turned = s.nutI * arms[k];
#pragma unroll
				for (int l = 0; l <= k; ++l)
					A[at(k, l)] += im * dot(dir[k], dir[l]) + dot(turned, arms[l]);
			}
		if (c.kind < kNutHard || c.kind >= kFingerHard)
#pragma unroll
			for (int k = 0; k < 3; ++k)
			{
				V3 V = v3(0, 0, 0), W = V;
				kick(s.L, 1, dir[k], arms[k], V, W);
				const V3 e = s.slide[c.kind & 1];
#pragma unroll
				for (int l = 0; l <= k; ++l)
					A[at(k, l)] += dot(V, dir[l]) + dot(W, arms[l]) + ig * dot(e, dir[k]) * dot(e, dir[l]);
			}
#pragma unroll
		for (int k = 0; k < 6; ++k)
			c.A[k] = A[k];
#pragma unroll
		for (int k = 0; k < 4; ++k)
			c.p[k] = 0;
		int nearest = -1;
		float d2 = 0.006f * 0.006f;
		for (int i = 0; i < w.olds; ++i)
			if (w.old[i].kind == c.kind)
			{
				const V3 e = w.old[i].r - c.r;
				if (dot(e, e) < d2)
					d2 = dot(e, e), nearest = i;
			}
		if (nearest >= 0)
		{
#pragma unroll
			for (int k = 0; k < 4; ++k)
				c.p[k] = w.old[nearest].p[k];
			w.old[nearest].kind = -1;
		}
	}
}

//	The substeps between two looks; `first`: sweeps in the first of them.
__device__ __forceinline__ void smallSteps(World& w, const Gripper& G, const WorldParams& p, const Sweeper& s, const float* tau, float target,
										   const float* frictionD, float* joint, int first, const Pace& pace)
{
	const float H = pace.h;
	const int sweeps = pace.sweeps, substeps = pace.substeps / pace.looks;
	constexpr float kFrictionDamp = 2 / (0.95f * 0.02f);
	constexpr float limitD = 0.18f, limitK = 49500.f, limitB = 52.f, padD = 412.f;
	const float Ig = G.jointInertia, ig = 1 / Ig, im = 1 / p.nutMass;
	const int count = w.contacts;
	float qd[7];
#pragma unroll
	for (int i = 0; i < 7; ++i)
		qd[i] = w.qd[i];
	Motion fell = {};
	for (int k = 0; k < substeps; ++k)
	{
		float b[7];  // the smooth forces' impulses
#pragma unroll
		for (int i = 0; i < kArm; ++i)
			b[i] = H * (tau[i] - w.bias[i] - p.viscous[i] * qd[i]);
		b[6] = H * clampf(p.gripKp * (target - w.q[6]) - p.gripKd * qd[6], -60.f, 60.f);
		const bool low = w.q[6] < 0, shut = w.gap < 0;
		const unsigned stops = stopsOf(w.q);
		float push[kArm] = {};  // the arm's limits' impulses
		const float limitAim = H * (-limitK * w.q[6] - limitB * qd[6]) + qd[6];
		const float padAim = H * (-kStiff * w.gap - kDamp * w.gapRate * qd[6]) + w.gapRate * qd[6];
		//	the velocities without the rows' impulses; then with the last substep's
		float free[kArm];
		times<kArm>(s.inverse, b, free);
#pragma unroll
		for (int i = 0; i < kArm; ++i)
			free[i] += qd[i];
		const Motion now = motion(s.z, s.zv, qd, w.nutV, w.nutW);
		Motion m = motion(s.z, s.zv, free, w.nutV + v3(0, 0, -H * p.gravity), w.nutW);
		m.g = qd[6] + ig * b[6];
		V3 P = v3(0, 0, 0), T = P;  // the contacts' impulse on the wrist
		{
			V3 f = v3(0, 0, 0), t = f;  // on the nut
			float g = 0;
			Twist fall = {}, v = {};
			int kind = -1;
			for (int j = 0; j < count; ++j)
			{
				Contact& c = w.c[j];
				const bool table = c.kind == kNutTable || c.kind >= kFingerTable;
				if (c.kind != kind)
				{
					kind = c.kind;
					if (k)
						fall = between(kind, fell, s.slide);
					v = between(kind, now, s.slide);
				}
				const V3 u = cross(c.n, c.t);
				if (k)
					c.d += H * dot(c.n, fall.v + cross(fall.w, c.r));
				const V3 q = (1 - H * (table ? kDampT : kDamp)) * (v.v + cross(v.w, c.r));
				if (c.d < 0)
				{
					c.y = v3(dot(q, c.n) - H * (table ? kStiffT : kStiff) * c.d, dot(q, c.t), dot(q, u));
					const V3 e = (c.p[0] + c.p[1] + c.p[2] + c.p[3]) * c.n + (c.p[0] - c.p[1]) * c.t + (c.p[2] - c.p[3]) * u, a = cross(c.r, e);
					if (kind < kFingerHard)
						f += e, t += a;
					if (kind < kNutHard || kind >= kFingerHard)
					{
						const float sign = kind < kNutHard ? -1.f : 1.f;
						P += sign * e, T += sign * a, g += sign * dot(s.slide[kind & 1], e);
					}
				}
				else
				{
					c.y = v3(-kAway, 0, 0);
#pragma unroll
					for (int i = 0; i < 4; ++i)
						c.p[i] = 0;
				}
			}
			m.v += im * f, m.w += s.nutI * t, m.g += ig * g;
			kick(s.L, 1, P, T, m.V, m.W);
			float speeds[7] = {};
			times<kArm>(s.inverse, joint, speeds);  // (the friction's impulses, too)
			const Motion more = motion(s.z, s.zv, speeds, v3(0, 0, 0), v3(0, 0, 0));
			m.V += more.V, m.W += more.W;
		}
		float limit = 0, pad = 0;
		const int turns = k ? sweeps : first;
		for (int turn = 0; turn < turns; ++turn)
		{
			//	the joints' friction
#pragma unroll
			for (int i = 0; i < kArm; ++i)
			{
				float v = free[i];
#pragma unroll
				for (int j = 0; j < kArm; ++j)
					v += s.inverse[i >= j ? at(i, j) : at(j, i)] * (joint[j] + push[j]);
				v += s.B[i][0] * P.x + s.B[i][1] * P.y + s.B[i][2] * P.z + s.B[i][3] * T.x + s.B[i][4] * T.y + s.B[i][5] * T.z;
				const float A = s.inverse[at(i, i)], aim = (1 - H * kFrictionDamp) * qd[i];
				const float next = clampf((aim - v + A * joint[i]) * frictionD[i] / (1 + A * frictionD[i]), -H * p.loss[i], H * p.loss[i]);
				float d = next - joint[i];
				joint[i] = next;
				if (stops >> i & 1)
				{
					const Stop e = stopOf(i, w.q[i], qd[i], frictionD[i]);
					const float most = fmaxf(0.f, e.side * push[i] + (H * e.aim + e.side * (qd[i] - v - A * d) - e.side * push[i] / e.D) / (A + 1 / e.D));
					d += e.side * most - push[i];
					push[i] = e.side * most;
				}
				m.V += v3(d * s.B[i][0], d * s.B[i][1], d * s.B[i][2]), m.W += v3(d * s.B[i][3], d * s.B[i][4], d * s.B[i][5]);
			}
			if (low)
			{
				const float next = fmaxf(0.f, (limitAim - m.g + ig * limit) / (1 / limitD + ig));
				m.g += ig * (next - limit), limit = next;
			}
			if (shut)
			{
				const float A = ig * w.gapRate * w.gapRate, next = fmaxf(0.f, (padAim - w.gapRate * m.g + A * pad) / (1 / padD + A));
				m.g += ig * w.gapRate * (next - pad), pad = next;
			}
			for (int j = 0; j < count; ++j)
			{
				Contact& c = w.c[j];
				const V3 y = c.y;
				if (y.x <= -kAway)
					continue;
				const int kind = c.kind;
				const V3 n = c.n, t = c.t, r = c.r, u = cross(n, t), e = s.slide[kind & 1];
				const bool nut = kind < kFingerHard, finger = kind < kNutHard || !nut;
				const float sign = nut ? -1.f : 1.f;
				V3 v = nut ? m.v + cross(m.w, r) : v3(0, 0, 0);
				if (finger)
					v += sign * (m.V + cross(m.W, r) + m.g * e);
				//	the edges n + t, n - t, n + u, n - u (t, u with the friction in them) one after another
				float vn = y.x - dot(v, n), vt = y.y - dot(v, t), vu = y.z - dot(v, u);
				const float R = 1 / c.D;
				float A[6], q[4], old[4];
#pragma unroll
				for (int i = 0; i < 6; ++i)
					A[i] = c.A[i];
#pragma unroll
				for (int i = 0; i < 4; ++i)
					q[i] = old[i] = c.p[i];
#pragma unroll
				for (int i = 0; i < 4; ++i)
				{
					const float side = i & 1 ? -1.f : 1.f, across = i < 2 ? A[at(1, 0)] : A[at(2, 0)], along = i < 2 ? A[at(1, 1)] : A[at(2, 2)];
					const float a = A[0] + 2 * side * across + along;
					const float next = fmaxf(0.f, q[i] + (vn + side * (i < 2 ? vt : vu) - R * q[i]) / (a + R)), d = next - q[i];
					q[i] = next;
					vn -= d * (A[0] + side * across);
					vt -= d * (A[at(1, 0)] + side * (i < 2 ? A[at(1, 1)] : A[at(2, 1)]));
					vu -= d * (A[at(2, 0)] + side * (i < 2 ? A[at(2, 1)] : A[at(2, 2)]));
				}
#pragma unroll
				for (int i = 0; i < 4; ++i)
					c.p[i] = q[i], q[i] -= old[i];
				const V3 f = (q[0] + q[1] + q[2] + q[3]) * n + (q[0] - q[1]) * t + (q[2] - q[3]) * u, a = cross(r, f);
				if (nut)
					m.v += im * f, m.w += s.nutI * a;
				if (finger)
				{
					P += sign * f, T += sign * a;
					kick(s.L, sign, f, a, m.V, m.W);
					m.g += sign * ig * dot(e, f);
				}
			}
		}
		//	the step in time, with the damping implicit
		float dv[kArm];
#pragma unroll
		for (int i = 0; i < kArm; ++i)
			dv[i] = b[i] + joint[i] + push[i] + dot(s.zv[i], P) + dot(s.z[i], T);
		forward<kArm>(w.Mh, dv);
		backward<kArm>(w.Mh, dv);
#pragma unroll
		for (int i = 0; i < kArm; ++i)
			qd[i] += dv[i], w.q[i] += H * qd[i];
		qd[6] += (m.g - qd[6]) * Ig / (Ig + H * p.gripKd);
		w.q[6] += H * qd[6];
		w.nutV = m.v, w.nutW = m.w;
		w.nutC += H * w.nutV;
		w.nutQ = integrated(w.nutQ, w.nutW, H);
		w.gap += H * w.gapRate * qd[6];
		fell = motion(s.z, s.zv, qd, w.nutV, w.nutW);
#pragma unroll
		for (int i = 0; i < 7; ++i)
			qd[i] = clampf(qd[i], -dscene::kSpeedLimit[i], dscene::kSpeedLimit[i]);
	}
#pragma unroll
	for (int i = 0; i < 7; ++i)
		w.qd[i] = qd[i];
	w.olds = count;
	for (int j = 0; j < count; ++j)
	{
		w.old[j].r = w.c[j].r, w.old[j].kind = w.c[j].kind;
#pragma unroll
		for (int i = 0; i < 4; ++i)
			w.old[j].p[i] = w.c[j].p[i];
	}
}

//	The arm's torques for a tick: armTorques (task.cuh) from the axes of the last look.
__device__ __forceinline__ void torques(const World& w, const Command& c, const WorldParams& p, float* tau)
{
	V3 v = v3(0, 0, 0), om = v3(0, 0, 0);
#pragma unroll
	for (int i = 0; i < kArm; ++i)
		v += w.qd[i] * w.zv[i], om += w.qd[i] * w.z[i];
	const V3 f = p.kp[0] * (v3(c.p) - w.wrist) - p.kd[0] * v;
	const V3 t = p.kp[1] * rotationVector(q4(c.q) * conj(w.wristQ)) - p.kd[1] * om;
#pragma unroll
	for (int i = 0; i < kArm; ++i)
	{
		const float limit = i < 3 ? 150.f : 28.f;
		tau[i] = clampf(dot(w.z[i], t) + dot(w.zv[i], f), -limit, limit);
	}
}

//	`ticks` controller ticks of a world, `most` Newton steps at most in a substep.
//	kSweeps: with Gauss-Seidel sweeps, at `pace`, instead of Newton's method.
template <bool kSweeps>
__device__ __forceinline__ void advance(WorldState& s, const WorldParams& p, const Command& command, const Gripper& G, int ticks,
										int most, Counts& counts, const Pace& pace, Kept* kept)
{
	World w;
#pragma unroll
	for (int i = 0; i < 7; ++i)
		w.q[i] = s.q[i], w.qd[i] = s.qd[i];
	w.nutQ = q4(s.nutQ);
	w.nutC = v3(s.nutP) + rotate(w.nutQ, v3(dscene::kNutCom));
	w.nutV = v3(s.nutV), w.nutW = v3(s.nutW);
	w.boardP = v3(s.boardP), w.boltP = v3(s.boltP);
	w.boardQ = q4(s.boardQ), w.boltQ = q4(s.boltQ);
	const Hand h = hand(G, p.massScale, w.q[6]);
	//	the joint friction's stiffness: MuJoCo's, from the mass matrix at zero angles
	float frictionD[kArm];
	{
		const float zero[kArm] = {};
		V3 z[kArm], zv[kArm], wrist;
		Q4 q;
		float M[21], bias[kArm];
		armDynamics(zero, zero, p.armature, p.massScale, h, z, zv, wrist, q, M, bias);
		factor<kArm>(M);
#pragma unroll
		for (int i = 0; i < kArm; ++i)
		{
			float e[kArm] = {};
			e[i] = 1;
			forward<kArm>(M, e);
			float inverse = 0;
#pragma unroll
			for (int k = 0; k < kArm; ++k)
				inverse += e[k] * e[k];
			frictionD[i] = 9.f / inverse;
		}
	}
	const float nutWeight = 1 / p.nutMass;
	float a[13] = {}, tau[kArm] = {}, joint[kArm] = {};
	w.olds = 0;
	int firstSweeps = kFirstSweeps;
	if (kSweeps)
	{
		bool same = true;
#pragma unroll
		for (int i = 0; i < 7; ++i)
			same &= kept->q[i] == w.q[i];
#pragma unroll
		for (int i = 0; i < 3; ++i)
			same &= kept->nut[i] == s.nutP[i];
		if (same)
		{
			firstSweeps = pace.sweeps;
			w.olds = kept->olds;
#pragma unroll
			for (int i = 0; i < kArm; ++i)
				joint[i] = kept->joint[i];
			for (int i = 0; i < w.olds; ++i)
				w.old[i] = kept->old[i];
		}
	}
	for (int tick = 0; tick < ticks; ++tick)
		for (int k = 0; k < (kSweeps ? pace.looks : kSubsteps / kRefresh); ++k)
		{
			look(w, G, p, h, nutWeight, kSweeps ? pace.h : kH);
			if (k == 0)
				torques(w, command, p, tau);
			counts.contacts += w.contacts;
			counts.mostContacts = max(counts.mostContacts, w.contacts);
			if (kSweeps)
			{
				Sweeper sweeper;
				prepare(w, G, p, sweeper);
				smallSteps(w, G, p, sweeper, tau, command.grip, frictionD, joint, tick + k ? pace.sweeps : firstSweeps, pace);
			}
			else
				substeps(w, G, p, tau, command.grip, frictionD, a, most, counts);
		}
#pragma unroll
	for (int j = 0; j < kJoints; ++j)
	{
		const float m = j < 6 ? 1.f : dscene::kCouplingMultiplier[j + 1];
		s.q[j] = j < 6 ? w.q[j] : m * w.q[6];
		s.qd[j] = j < 6 ? w.qd[j] : m * w.qd[6];
	}
	put(s.nutP, w.nutC - rotate(w.nutQ, v3(dscene::kNutCom)));
	s.nutQ[0] = w.nutQ.x, s.nutQ[1] = w.nutQ.y, s.nutQ[2] = w.nutQ.z, s.nutQ[3] = w.nutQ.w;
	put(s.nutV, w.nutV);
	put(s.nutW, w.nutW);
	if (kSweeps)
	{
#pragma unroll
		for (int i = 0; i < 7; ++i)
			kept->q[i] = w.q[i];
#pragma unroll
		for (int i = 0; i < 3; ++i)
			kept->nut[i] = s.nutP[i];
#pragma unroll
		for (int i = 0; i < kArm; ++i)
			kept->joint[i] = joint[i];
		kept->olds = w.olds;
		for (int i = 0; i < w.olds; ++i)
			kept->old[i] = w.old[i];
	}
}
}  // namespace nutthread
#endif
