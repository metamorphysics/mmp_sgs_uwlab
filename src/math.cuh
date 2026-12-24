// Small vectors, quaternions (x y z w) and random numbers, for the host and the device.
#pragma once
#include <cmath>
#include <cstdint>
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
HD Q4 conj(Q4 q) { return q4(-q.x, -q.y, -q.z, q.w); }
HD Q4 operator*(Q4 a, Q4 b)
{
	return q4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
			  a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}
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
HD V3 unrotate(Q4 q, V3 v) { return rotate(conj(q), v); }
HD V3 xAxis(Q4 q) { return v3(1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y + q.w * q.z), 2 * (q.x * q.z - q.w * q.y)); }
HD V3 yAxis(Q4 q) { return v3(2 * (q.x * q.y - q.w * q.z), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z + q.w * q.x)); }
HD V3 zAxis(Q4 q) { return v3(2 * (q.x * q.z + q.w * q.y), 2 * (q.y * q.z - q.w * q.x), 1 - 2 * (q.x * q.x + q.y * q.y)); }
HD Q4 aboutZ(float angle) { return q4(0, 0, sinf(0.5f * angle), cosf(0.5f * angle)); }
HD Q4 fromRotationVector(V3 r)
{
	const float angle = length(r);
	if (angle < 1e-6f)
		return q4(0, 0, 0, 1);
	const float s = sinf(0.5f * angle) / angle;
	return q4(r.x * s, r.y * s, r.z * s, cosf(0.5f * angle));
}
//	Isaac Lab's axis_angle_from_quat: the rotation vector of the quaternion with w >= 0.
HD V3 rotationVector(Q4 q)
{
	const float sign = q.w < 0 ? -1.f : 1.f;
	const V3 v = sign * v3(q.x, q.y, q.z);
	const float mag = length(v), half = atan2f(mag, sign * q.w), angle = 2 * half;
	const float k = angle > 1e-6f ? sinf(half) / angle : 0.5f - angle * angle / 48.f;
	return v * (1.f / k);
}
//	A step of h of the rotation q with the angular velocity w (world).
HD Q4 integrated(Q4 q, V3 w, float h)
{
	return normalized(fromRotationVector(h * w) * q);
}

//	PCG random numbers: a counter per world.
struct Random
{
	uint32_t s;
	HD explicit Random(uint32_t seed) : s(seed) {}
	HD uint32_t next()
	{
		const uint32_t x = s;
		s = x * 747796405u + 2891336453u;
		const uint32_t w = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u;
		return (w >> 22) ^ w;
	}
	HD float unit() { return (next() >> 8) * (1.f / 16777216.f); }
	HD float uniform(float lo, float hi) { return lo + (hi - lo) * unit(); }
};
