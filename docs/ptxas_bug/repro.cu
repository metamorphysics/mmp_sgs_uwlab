// ptxas (12.8 to 13.4, sm_120) keeps an array's address in a uniform register (one a warp) and lets a divergent branch
// overwrite it. The threads in the other branch then write to a wild address.
//   nvcc -O3 -arch=sm_120 -std=c++17 repro.cu -o repro && ./repro 32; ./repro 1
//   32 threads a block: an illegal memory access was encountered       1 thread a block: no error
//   With -Xptxas -O0, or with -prec-div=false, both run without error.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define HD __host__ __device__ __forceinline__

typedef float3 V3;
typedef float4 Q4;

HD V3 v3(float x, float y, float z) { return make_float3(x, y, z); }
HD V3 v3(const float* p) { return make_float3(p[0], p[1], p[2]); }
HD V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD V3 operator-(V3 a) { return v3(-a.x, -a.y, -a.z); }
HD V3 operator*(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
HD V3 operator*(float s, V3 a) { return a * s; }
HD V3& operator+=(V3& a, V3 b) { return a = a + b; }
HD V3& operator-=(V3& a, V3 b) { return a = a - b; }
HD float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD V3 cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
HD float length(V3 a) { return sqrtf(dot(a, a)); }
HD void put(float* p, V3 a) { p[0] = a.x, p[1] = a.y, p[2] = a.z; }
HD float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

HD Q4 q4(float x, float y, float z, float w) { return make_float4(x, y, z, w); }
HD Q4 q4(const float* p) { return make_float4(p[0], p[1], p[2], p[3]); }
HD Q4 normalized(Q4 q)
{
	const float s = 1.f / sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
	return q4(q.x * s, q.y * s, q.z * s, q.w * s);
}
HD V3 rotate(Q4 q, V3 v)
{
	const V3 u = v3(q.x, q.y, q.z), t = 2.f * cross(u, v);
	return v + q.w * t + cross(u, t);
}
HD V3 xAxis(Q4 q) { return v3(1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y + q.w * q.z), 2 * (q.x * q.z - q.w * q.y)); }
HD V3 yAxis(Q4 q) { return v3(2 * (q.x * q.y - q.w * q.z), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z + q.w * q.x)); }
HD V3 zAxis(Q4 q) { return v3(2 * (q.x * q.z + q.w * q.y), 2 * (q.y * q.z - q.w * q.x), 1 - 2 * (q.x * q.x + q.y * q.y)); }
__device__ __forceinline__ V3 unit(V3 v) { return v * (1.f / sqrtf(dot(v, v))); }
constexpr float kImp = 0.99f;
constexpr float kNutMid = 0.019156f, kNutHalf = 0.0065f, kMargin = 0.004f;
constexpr float kCornerX = 0.012f, kCornerY = 0.006741f, kTopY = 0.0135f, kSideX = 0.49077f, kSideY = 0.87130f, kSide = 0.011763f;
struct Contact { V3 n; float d; V3 t; float mu; V3 r; float D; int kind; };
struct World { V3 c; Q4 q; V3 tip[2]; Q4 tipQ[2]; Contact contact[28]; int contacts, finger; };
__device__ __forceinline__ void add(World& w, V3 n, V3 point, float d, float mu, float weight, int finger)
{
	if (w.contacts >= 28)
		return;
	Contact& c = w.contact[w.contacts++];
	c.n = n;
	V3 y = fabsf(n.y) < 0.5f ? v3(0, 1, 0) : v3(0, 0, 1);
	c.t = unit(y - dot(n, y) * n);
	c.r = point - w.c;
	c.d = d;
	c.mu = mu;
	c.D = kImp / (1 - kImp) * 10.f / (2 * mu * mu * (1 + mu * mu) * weight);
	c.kind = finger;
}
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

__constant__ const float gFaceFrom[kTipFaces][3] = {{0.0065f, -1, -0.011f}, {0.01406f, -1, -0.0072f}, {0.0075f, -0.011f, -1}, {0.0075f, -0.011f, -1},
													{0.0085f, 0.0026f, -1}, {0.0085f, 0.0026f, -1}, {-1, 0.0018f, -0.0072f}, {-1, -0.0118f, -0.009f}};
__constant__ const float gFaceTo[kTipFaces][3] = {{0.0445f, 1, 0.011f}, {0.0437f, 1, 0.0072f}, {0.041f, 0.0027f, 1}, {0.041f, 0.0027f, 1},
												  {0.0405f, 0.00736f, 1}, {0.0405f, 0.00736f, 1}, {1, 0.00736f, 0.0072f}, {1, 0.00736f, 0.009f}};
//	Its corners that can rest on something (each at +-z).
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
__device__ __noinline__ void nutFinger(World& w, float weight)
{
	const int f = w.finger;
	const V3 Bx = xAxis(w.tipQ[f]), By = (f ? 1.f : -1.f) * yAxis(w.tipQ[f]), Bz = zAxis(w.tipQ[f]);
	const V3 toNut = w.c + rotate(w.q, v3(0, 0, kNutMid)) - w.tip[f];
	auto local = [&](V3 v) { return v3(dot(v, Bx), dot(v, By), dot(v, Bz)); };
	const V3 c = local(toNut), t = c - v3(0.0255f, -0.0015f, 0);
	if (dot(t, t) > 0.044f * 0.044f)
		return;
	const V3 X = local(xAxis(w.q)), Y = local(yAxis(w.q)), Z = local(zAxis(w.q));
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
	auto put = [&](V3 p, float d) { add(w, nw, w.tip[f] + p.x * Bx + p.y * By + p.z * Bz, d, 2.f, weight, f); };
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


__device__ __forceinline__ float rnd(unsigned& s) { s = s * 1664525u + 1013904223u; return (s >> 8) * (1.f / 16777216.f); }
__device__ __forceinline__ Q4 turn(unsigned& s) { const float a = rnd(s) - .5f, b = rnd(s) - .5f, c = rnd(s) - .5f, d = rnd(s) - .5f; return normalized(q4(a, b, c, d)); }
__global__ void kernel(int n, float* out)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	unsigned s = i * 2654435761u + 12345u;
	World w;
	w.contacts = 0;
	w.c = v3(0, 0, 0);
	w.q = turn(s);
	for (int f = 0; f < 2; ++f)
	{
		w.tipQ[f] = turn(s);
		w.tip[f] = .05f * v3(rnd(s) - .5f, rnd(s) - .5f, rnd(s) - .5f);
	}
	const float weight = 1.1f + .1f * rnd(s);
	w.finger = 0;
	nutFinger(w, weight);
	w.finger = 1;
	nutFinger(w, weight);
	float sum = w.contacts;
	for (int c = 0; c < w.contacts; ++c)
		sum += w.contact[c].d + w.contact[c].r.x + 2 * w.contact[c].r.y + 3 * w.contact[c].D;
	out[i] = sum;
}
int main(int argc, char** argv)
{
	const int lanes = argc > 1 ? atoi(argv[1]) : 32, n = 65536;  // threads a block
	float* out;
	cudaMalloc(&out, n * sizeof(float));
	kernel<<<(n + lanes - 1) / lanes, lanes>>>(n, out);
	const cudaError_t e = cudaDeviceSynchronize();
	printf("%d threads a block: %s\n", lanes, cudaGetErrorString(e));
	return e != cudaSuccess;
}
