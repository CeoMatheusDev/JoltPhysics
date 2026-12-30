// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/ObjectStream/TypeDeclarations.h>
#include <Jolt/Physics/Particles/ParticleSystem.h>
#include <Jolt/Physics/SDF/SignedDistanceField.h>
#include <Jolt/Core/JobSystem.h>
#include <Jolt/Core/Color.h>
#include <cmath>
#include <algorithm>

JPH_NAMESPACE_BEGIN

JPH_IMPLEMENT_SERIALIZABLE_NON_VIRTUAL(ParticleSystem::DistanceConstraint)
{
	JPH_ADD_ATTRIBUTE(ParticleSystem::DistanceConstraint, mA)
	JPH_ADD_ATTRIBUTE(ParticleSystem::DistanceConstraint, mB)
	JPH_ADD_ATTRIBUTE(ParticleSystem::DistanceConstraint, mRestLength)
	JPH_ADD_ATTRIBUTE(ParticleSystem::DistanceConstraint, mCompliance)
}

JPH_IMPLEMENT_SERIALIZABLE_NON_VIRTUAL(ParticleSystem::VolumeConstraint)
{
	JPH_ADD_ATTRIBUTE(ParticleSystem::VolumeConstraint, mIndices)
	JPH_ADD_ATTRIBUTE(ParticleSystem::VolumeConstraint, mRestVolume)
	JPH_ADD_ATTRIBUTE(ParticleSystem::VolumeConstraint, mCompliance)
}

JPH_IMPLEMENT_SERIALIZABLE_NON_VIRTUAL(ParticleSystem::PlaneCollider)
{
	JPH_ADD_ATTRIBUTE(ParticleSystem::PlaneCollider, mNormal)
	JPH_ADD_ATTRIBUTE(ParticleSystem::PlaneCollider, mOffset)
}

JPH_IMPLEMENT_SERIALIZABLE_NON_VIRTUAL(ParticleSystem::Settings)
{
	JPH_ADD_ENUM_ATTRIBUTE(ParticleSystem::Settings, mMode)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mGravity)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mDamping)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mNumIterations)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mSleepVelocityThreshold)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mRestDensity)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mGasConstant)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mViscosity)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mSmoothingLength)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mSurfaceTension)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mDEMYoungsModulus)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mDEMPoissonRatio)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mDEMFriction)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mDEMRestitution)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mDEMContactDamping)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mBounds)
	JPH_ADD_ATTRIBUTE(ParticleSystem::Settings, mUseBounds)
}

JPH_IMPLEMENT_SERIALIZABLE_VIRTUAL(ParticleSystem)
{
	JPH_ADD_BASE_CLASS(ParticleSystem, SerializableObject)

	JPH_ADD_ATTRIBUTE(ParticleSystem, mSettings)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mPosX)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mPosY)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mPosZ)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mVelX)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mVelY)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mVelZ)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mInvMass)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mRadius)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mDistanceConstraints)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mVolumeConstraints)
	JPH_ADD_ATTRIBUTE(ParticleSystem, mPlanes)
	// Not serialized: mPrevX/Y/Z (rebuilt lazily), mDensity/mPressure/mForce
	// (derived scratch), mGrid (rebuilt per step), mSDFColliders and
	// mVelocityField (live pointers/callbacks; re-attach after load).
}

// ---------------------------------------------------------------- SpatialHashGrid

void SpatialHashGrid::Build(const Array<float> &inPosX, const Array<float> &inPosY, const Array<float> &inPosZ, float inCellSize)
{
	mCellSize = inCellSize;
	mPosX = inPosX.data();
	mPosY = inPosY.data();
	mPosZ = inPosZ.data();
	mEntries.clear();
	mNumCells = 0;
	uint n = uint(inPosX.size());
	if (n == 0 || inCellSize <= 0.0f)
		return;

	// Per-particle cell keys.
	mSortA.resize(n);
	for (uint i = 0; i < n; ++i)
	{
		int cx = int(std::floor(inPosX[i] / inCellSize));
		int cy = int(std::floor(inPosY[i] / inCellSize));
		int cz = int(std::floor(inPosZ[i] / inCellSize));
		mSortA[i] = { HashCell(cx, cy, cz), i };
	}

	// LSD radix sort by key (8 passes of 8 bits), ping-ponging buffers;
	// an even pass count leaves the result in mSortA.
	mSortB.resize(n);
	for (int pass = 0; pass < 8; ++pass)
	{
		Array<KeyIndex> &src = (pass % 2 == 0) ? mSortA : mSortB;
		Array<KeyIndex> &dst = (pass % 2 == 0) ? mSortB : mSortA;
		const int shift = pass * 8;
		uint counts[256] = {};
		for (const KeyIndex &p : src)
			++counts[(p.mKey >> shift) & 0xFF];
		uint cursor = 0;
		for (uint &c : counts)
		{
			uint run = c;
			c = cursor;
			cursor += run;
		}
		for (const KeyIndex &p : src)
			dst[counts[(p.mKey >> shift) & 0xFF]++] = p;
	}

	// Count cell runs.
	uint numCells = 1;
	for (uint i = 1; i < n; ++i)
		if (mSortA[i].mKey != mSortA[i - 1].mKey)
			++numCells;
	mNumCells = numCells;

	// Size the open-addressing table (power of two, load <= 0.5) and clear it.
	uint capacity = 16;
	while (capacity < 2 * numCells)
		capacity <<= 1;
	if (capacity != uint(mTableRanges.size()))
	{
		mTableRanges.resize(capacity);
		mTableKeys.resize(capacity);
	}
	mTableMask = capacity - 1;
	std::fill(mTableRanges.begin(), mTableRanges.end(), CellRange());

	// Emit grouped indices and insert one table entry per cell run.
	mEntries.resize(n);
	uint runStart = 0;
	for (uint i = 0; i < n; ++i)
	{
		mEntries[i] = mSortA[i].mIndex;
		if (i + 1 == n || mSortA[i + 1].mKey != mSortA[runStart].mKey)
		{
			uint64 key = mSortA[runStart].mKey;
			uint slot = uint((key ^ (key >> 32)) & uint64(mTableMask));
			while (mTableRanges[slot].mCount != 0)
				slot = (slot + 1) & mTableMask;
			mTableKeys[slot] = key;
			mTableRanges[slot] = CellRange{ runStart, i + 1 - runStart };
			runStart = i + 1;
		}
	}
}

// ---------------------------------------------------------------- ParticleSystem

void ParticleSystem::Reserve(uint inMaxParticles)
{
	mPosX.reserve(inMaxParticles); mPosY.reserve(inMaxParticles); mPosZ.reserve(inMaxParticles);
	mVelX.reserve(inMaxParticles); mVelY.reserve(inMaxParticles); mVelZ.reserve(inMaxParticles);
	mPrevX.reserve(inMaxParticles); mPrevY.reserve(inMaxParticles); mPrevZ.reserve(inMaxParticles);
	mInvMass.reserve(inMaxParticles); mRadius.reserve(inMaxParticles);
	mDensity.reserve(inMaxParticles); mPressure.reserve(inMaxParticles); mForce.reserve(inMaxParticles);
}

uint ParticleSystem::AddParticle(Vec3Arg inPosition, Vec3Arg inVelocity, float inMass, float inRadius)
{
	uint idx = GetNumParticles();
	mPosX.push_back(inPosition.GetX()); mPosY.push_back(inPosition.GetY()); mPosZ.push_back(inPosition.GetZ());
	mVelX.push_back(inVelocity.GetX()); mVelY.push_back(inVelocity.GetY()); mVelZ.push_back(inVelocity.GetZ());
	mPrevX.push_back(inPosition.GetX()); mPrevY.push_back(inPosition.GetY()); mPrevZ.push_back(inPosition.GetZ());
	mInvMass.push_back(inMass > 0.0f ? 1.0f / inMass : 0.0f);
	mRadius.push_back(inRadius);
	mDensity.push_back(mSettings.mRestDensity);
	mPressure.push_back(0.0f);
	mForce.push_back(Vec3::sZero());
	return idx;
}

void ParticleSystem::RemoveParticle(uint inIndex)
{
	uint n = GetNumParticles();
	if (inIndex >= n)
		return;
	uint last = n - 1;
	auto swapRemove = [](Array<float> &a, uint i, uint l) { if (i != l) a[i] = a[l]; a.pop_back(); };
	swapRemove(mPosX, inIndex, last); swapRemove(mPosY, inIndex, last); swapRemove(mPosZ, inIndex, last);
	swapRemove(mVelX, inIndex, last); swapRemove(mVelY, inIndex, last); swapRemove(mVelZ, inIndex, last);
	swapRemove(mPrevX, inIndex, last); swapRemove(mPrevY, inIndex, last); swapRemove(mPrevZ, inIndex, last);
	swapRemove(mInvMass, inIndex, last); swapRemove(mRadius, inIndex, last);
	swapRemove(mDensity, inIndex, last); swapRemove(mPressure, inIndex, last);
	if (inIndex != last)
		mForce[inIndex] = mForce[last];
	mForce.pop_back();
}

void ParticleSystem::Clear()
{
	mPosX.clear(); mPosY.clear(); mPosZ.clear();
	mVelX.clear(); mVelY.clear(); mVelZ.clear();
	mPrevX.clear(); mPrevY.clear(); mPrevZ.clear();
	mInvMass.clear(); mRadius.clear(); mDensity.clear(); mPressure.clear(); mForce.clear();
	mDistanceConstraints.clear(); mVolumeConstraints.clear();
}

void ParticleSystem::AddDistanceConstraint(uint inA, uint inB, float inRestLength, float inCompliance)
{
	DistanceConstraint c;
	c.mA = inA; c.mB = inB; c.mRestLength = inRestLength; c.mCompliance = inCompliance;
	mDistanceConstraints.push_back(c);
}

void ParticleSystem::AddVolumeConstraint(const uint32 inIndices[4], float inRestVolume, float inCompliance)
{
	VolumeConstraint c;
	for (int i = 0; i < 4; ++i)
		c.mIndices[i] = inIndices[i];
	c.mRestVolume = inRestVolume; c.mCompliance = inCompliance;
	mVolumeConstraints.push_back(c);
}

void ParticleSystem::AddForce(uint inIndex, Vec3Arg inForce)
{
	if (inIndex < mForce.size())
		mForce[inIndex] += inForce;
}

void ParticleSystem::RebuildGrid(float inCellSize)
{
	mGrid.Build(mPosX, mPosY, mPosZ, inCellSize);
}

void ParticleSystem::Integrate(float inDt)
{
	uint n = GetNumParticles();
	Vec3 g = mSettings.mGravity;
	float dampFactor = 1.0f;
	if (mSettings.mDamping > 0.0f)
		dampFactor = std::exp(-mSettings.mDamping * inDt);
	for (uint i = 0; i < n; ++i)
	{
		if (mInvMass[i] <= 0.0f)
			continue;
		Vec3 v(mVelX[i], mVelY[i], mVelZ[i]);
		v += g * inDt;
		// External accumulated force (SPH/DEM fill mForce; PBD users may queue forces too).
		Vec3 f = mForce[i];
		v += f * (mInvMass[i] * inDt);
		v *= dampFactor;
		mVelX[i] = v.GetX(); mVelY[i] = v.GetY(); mVelZ[i] = v.GetZ();
		mPrevX[i] = mPosX[i]; mPrevY[i] = mPosY[i]; mPrevZ[i] = mPosZ[i];
		mPosX[i] += v.GetX() * inDt;
		mPosY[i] += v.GetY() * inDt;
		mPosZ[i] += v.GetZ() * inDt;
		mForce[i] = Vec3::sZero();
	}
}

// XPBD distance constraint projection (single Gauss-Seidel sweep over all constraints).
static void SolveDistanceConstraints(Array<float> &px, Array<float> &py, Array<float> &pz,
	const Array<float> &invMass, Array<ParticleSystem::DistanceConstraint> &constraints, float dt)
{
	float dt2 = dt * dt;
	for (auto &c : constraints)
	{
		float w1 = invMass[c.mA], w2 = invMass[c.mB];
		float wSum = w1 + w2;
		if (wSum <= 0.0f || c.mRestLength <= 0.0f)
			continue;
		float dx = px[c.mB] - px[c.mA];
		float dy = py[c.mB] - py[c.mA];
		float dz = pz[c.mB] - pz[c.mA];
		float len = std::sqrt(dx * dx + dy * dy + dz * dz);
		if (len < 1e-12f)
			continue;
		float C = len - c.mRestLength;
		float alphaTilde = c.mCompliance / dt2;
		float denom = wSum + alphaTilde;
		float lambda = -(C + alphaTilde * c.mLambda) / denom;
		c.mLambda += lambda;
		float s = lambda / len;
		px[c.mA] -= dx * s * w1; py[c.mA] -= dy * s * w1; pz[c.mA] -= dz * s * w1;
		px[c.mB] += dx * s * w2; py[c.mB] += dy * s * w2; pz[c.mB] += dz * s * w2;
	}
}

// Tetrahedron volume constraint (signed volume gradient projection).
static void SolveVolumeConstraints(Array<float> &px, Array<float> &py, Array<float> &pz,
	const Array<float> &invMass, Array<ParticleSystem::VolumeConstraint> &constraints, float dt)
{
	float dt2 = dt * dt;
	for (auto &c : constraints)
	{
		uint i0 = c.mIndices[0], i1 = c.mIndices[1], i2 = c.mIndices[2], i3 = c.mIndices[3];
		float wsum = invMass[i0] + invMass[i1] + invMass[i2] + invMass[i3];
		if (wsum <= 0.0f)
			continue;
		float x0 = px[i0], y0 = py[i0], z0 = pz[i0];
		float x1 = px[i1], y1 = py[i1], z1 = pz[i1];
		float x2 = px[i2], y2 = py[i2], z2 = pz[i2];
		float x3 = px[i3], y3 = py[i3], z3 = pz[i3];
		// V = (1/6) (x1-x0) . ((x2-x0) x (x3-x0))
		float e12x = x2 - x0, e12y = y2 - y0, e12z = z2 - z0;
		float e13x = x3 - x0, e13y = y3 - y0, e13z = z3 - z0;
		float cx_ = e12y * e13z - e12z * e13y;
		float cy_ = e12z * e13x - e12x * e13z;
		float cz_ = e12x * e13y - e12y * e13x;
		float vol = ((x1 - x0) * cx_ + (y1 - y0) * cy_ + (z1 - z0) * cz_) / 6.0f;
		float C = vol - c.mRestVolume;
		// Gradients of V wrt each vertex.
		float g0x = -cx_ / 6.0f, g0y = -cy_ / 6.0f, g0z = -cz_ / 6.0f; // approx via -(g1+g2+g3) below recomputed properly
		// g1 = (1/6) (x2-x0)x(x3-x0); g2 = (1/6)(x3-x0)x(x1-x0); g3=(1/6)(x1-x0)x(x2-x0)
		float e01x = x1 - x0, e01y = y1 - y0, e01z = z1 - z0;
		float g1x = cx_ / 6.0f, g1y = cy_ / 6.0f, g1z = cz_ / 6.0f;
		float g2x = (e13y * e01z - e13z * e01y) / 6.0f;
		float g2y = (e13z * e01x - e13x * e01z) / 6.0f;
		float g2z = (e13x * e01y - e13y * e01x) / 6.0f;
		float g3x = (e01y * e12z - e01z * e12y) / 6.0f;
		float g3y = (e01z * e12x - e01x * e12z) / 6.0f;
		float g3z = (e01x * e12y - e01y * e12x) / 6.0f;
		g0x = -(g1x + g2x + g3x); g0y = -(g1y + g2y + g3y); g0z = -(g1z + g2z + g3z);
		float gradSq = 0.0f;
		const float *ws[4] = { &invMass[i0], &invMass[i1], &invMass[i2], &invMass[i3] };
		float gs[4][3] = { {g0x, g0y, g0z}, {g1x, g1y, g1z}, {g2x, g2y, g2z}, {g3x, g3y, g3z} };
		for (int a = 0; a < 4; ++a)
			gradSq += (*ws[a]) * (gs[a][0] * gs[a][0] + gs[a][1] * gs[a][1] + gs[a][2] * gs[a][2]);
		if (gradSq <= 0.0f)
			continue;
		float alphaTilde = c.mCompliance / dt2;
		float lambda = -(C + alphaTilde * c.mLambda) / (gradSq + alphaTilde);
		c.mLambda += lambda;
		uint idx[4] = { i0, i1, i2, i3 };
		for (int a = 0; a < 4; ++a)
		{
			float w = invMass[idx[a]];
			if (w <= 0.0f)
				continue;
			px[idx[a]] += gs[a][0] * lambda * w;
			py[idx[a]] += gs[a][1] * lambda * w;
			pz[idx[a]] += gs[a][2] * lambda * w;
		}
	}
}

void ParticleSystem::ApplyCollisions(float inDt, bool inPositionLevel)
{
	uint n = GetNumParticles();
	(void)inDt;
	for (uint i = 0; i < n; ++i)
	{
		if (mInvMass[i] <= 0.0f)
			continue;
		Vec3 p(mPosX[i], mPosY[i], mPosZ[i]);
		Vec3 v(mVelX[i], mVelY[i], mVelZ[i]);
		float radius = mRadius[i];
		for (const auto &plane : mPlanes)
		{
			float d = p.Dot(plane.mNormal) - plane.mOffset;
			if (d < radius)
			{
				float depth = radius - d;
				p += plane.mNormal * depth;
				if (!inPositionLevel)
				{
					float vn = v.Dot(plane.mNormal);
					if (vn < 0.0f)
						v -= plane.mNormal * (vn * (1.0f + plane.mRestitution));
					// Friction: damp tangential velocity.
					Vec3 vt = v - plane.mNormal * v.Dot(plane.mNormal);
					v -= vt * plane.mFriction;
				}
			}
		}
		for (const SignedDistanceField *sdf : mSDFColliders)
		{
			if (!sdf)
				continue;
			Vec3 corrected, normal;
			float depth = 0.0f;
			if (sdf->PushOut(p, radius, corrected, normal, depth))
			{
				p = corrected;
				if (!inPositionLevel)
				{
					float vn = v.Dot(normal);
					if (vn < 0.0f)
						v -= normal * vn; // inelastic at SDF contacts (position projection is authoritative)
				}
			}
		}
		mPosX[i] = p.GetX(); mPosY[i] = p.GetY(); mPosZ[i] = p.GetZ();
		mVelX[i] = v.GetX(); mVelY[i] = v.GetY(); mVelZ[i] = v.GetZ();
	}
}

void ParticleSystem::ApplyBounds()
{
	if (!mSettings.mUseBounds)
		return;
	Vec3 mn = mSettings.mBounds.mMin, mx = mSettings.mBounds.mMax;
	uint n = GetNumParticles();
	for (uint i = 0; i < n; ++i)
	{
		float r = mRadius[i];
		mPosX[i] = Clamp(mPosX[i], mn.GetX() + r, mx.GetX() - r);
		mPosY[i] = Clamp(mPosY[i], mn.GetY() + r, mx.GetY() - r);
		mPosZ[i] = Clamp(mPosZ[i], mn.GetZ() + r, mx.GetZ() - r);
	}
}

void ParticleSystem::UpdateVelocitiesFromPositions(float inDt)
{
	uint n = GetNumParticles();
	if (inDt <= 0.0f)
		return;
	float invDt = 1.0f / inDt;
	for (uint i = 0; i < n; ++i)
	{
		if (mInvMass[i] <= 0.0f)
			continue;
		mVelX[i] = (mPosX[i] - mPrevX[i]) * invDt;
		mVelY[i] = (mPosY[i] - mPrevY[i]) * invDt;
		mVelZ[i] = (mPosZ[i] - mPrevZ[i]) * invDt;
	}
}

void ParticleSystem::SolvePBD(float inDt)
{
	uint n = GetNumParticles();
	for (auto &c : mDistanceConstraints)
		c.mLambda = 0.0f;
	for (auto &c : mVolumeConstraints)
		c.mLambda = 0.0f;
	// Save predicted positions, iterate constraints + collisions at position level.
	for (uint iter = 0; iter < mSettings.mNumIterations; ++iter)
	{
		SolveDistanceConstraints(mPosX, mPosY, mPosZ, mInvMass, mDistanceConstraints, inDt);
		SolveVolumeConstraints(mPosX, mPosY, mPosZ, mInvMass, mVolumeConstraints, inDt);
		ApplyCollisions(inDt, true);
		ApplyBounds();
	}
	UpdateVelocitiesFromPositions(inDt);
	// Velocity-level friction/restitution + external velocity field blending.
	if (mVelocityField)
	{
		for (uint i = 0; i < n; ++i)
		{
			if (mInvMass[i] <= 0.0f)
				continue;
			Vec3 fieldV = mVelocityField(GetPosition(i));
			Vec3 v(mVelX[i], mVelY[i], mVelZ[i]);
			// Blend fully toward the field velocity (kinematic coupling).
			mVelX[i] = fieldV.GetX(); mVelY[i] = fieldV.GetY(); mVelZ[i] = fieldV.GetZ();
			(void)v;
		}
	}
	ApplyCollisions(inDt, false);
}

// ---- SPH kernels ------------------------------------------------------------

float ParticleSystem::Poly6Kernel(float inDistSq, float inH)
{
	if (inDistSq >= inH * inH || inH <= 0.0f)
		return 0.0f;
	float h2 = inH * inH;
	float coeff = 315.0f / (64.0f * 3.14159265358979323846f * std::pow(inH, 9));
	float diff = h2 - inDistSq;
	return coeff * diff * diff * diff;
}

float ParticleSystem::SpikyKernelGradientScale(float inDist, float inH)
{
	// |grad W_spiky| = 45/(pi h^6) * (h-r)^2  (magnitude; direction applied by caller)
	if (inDist >= inH || inH <= 0.0f)
		return 0.0f;
	float coeff = 45.0f / (3.14159265358979323846f * std::pow(inH, 6));
	float diff = inH - inDist;
	return coeff * diff * diff;
}

float ParticleSystem::ViscosityKernelLaplacian(float inDist, float inH)
{
	if (inDist >= inH || inH <= 0.0f)
		return 0.0f;
	return 45.0f / (3.14159265358979323846f * std::pow(inH, 6)) * (inH - inDist);
}

static void RunParallelRanges(JobSystem *inJobSystem, uint inCount, const char *inName, const std::function<void(uint, uint)> &inFunc)
{
	if (!inJobSystem || inCount == 0)
	{
		inFunc(0, inCount);
		return;
	}
	uint numJobs = std::min<uint>(uint(inJobSystem->GetMaxConcurrency()), 32);
	if (inCount < 256 || numJobs <= 1)
	{
		inFunc(0, inCount);
		return;
	}
	JobSystem::Barrier *barrier = inJobSystem->CreateBarrier();
	uint chunk = (inCount + numJobs - 1) / numJobs;
	Array<JobSystem::JobHandle> jobs;
	for (uint j = 0; j < numJobs; ++j)
	{
		uint begin = j * chunk;
		uint end = std::min(begin + chunk, inCount);
		if (begin >= end)
			break;
		jobs.push_back(inJobSystem->CreateJob(inName, Color::sOrange, [&inFunc, begin, end]() { inFunc(begin, end); }, 0));
	}
	for (auto &h : jobs)
		barrier->AddJob(h);
	inJobSystem->WaitForJobs(barrier);
	inJobSystem->DestroyBarrier(barrier);
}

void ParticleSystem::SolveSPH(float inDt, JobSystem *inJobSystem)
{
	uint n = GetNumParticles();
	float h = mSettings.mSmoothingLength;
	if (h <= 0.0f)
		h = 0.1f;
	RebuildGrid(h);
	if (mComputeBackend.GetActiveBackend() == EParticleComputeBackend::EmulatedDevice)
	{
		// Emulated-device SPH passes: same kernels, same neighbour order
		// (CSR built in grid-visit order), explicit buffer staging.
		// Results match the CPU passes to float rounding (verified by test).
		Array<uint> offsets, indices;
		mComputeBackend.BuildNeighborCSR(*this, offsets, indices);
		EmulatedDeviceBuffer bPosX, bPosY, bPosZ, bInvMass, bDensity, bPressure;
		bPosX.Upload(mPosX.data(), n * sizeof(float));
		bPosY.Upload(mPosY.data(), n * sizeof(float));
		bPosZ.Upload(mPosZ.data(), n * sizeof(float));
		bInvMass.Upload(mInvMass.data(), n * sizeof(float));
		bDensity.Upload(mDensity.data(), n * sizeof(float));
		bPressure.Upload(mPressure.data(), n * sizeof(float));
		ParticleComputeBackend::KernelSPHDensity(bPosX.GetData(), bPosY.GetData(), bPosZ.GetData(), bInvMass.GetData(),
			offsets.data(), indices.data(), n, h, mSettings.mRestDensity, mSettings.mGasConstant,
			bDensity.GetData(), bPressure.GetData());
		bDensity.Download(mDensity.data(), n * sizeof(float));
		bPressure.Download(mPressure.data(), n * sizeof(float));
		for (uint i = 0; i < n; ++i)
			mForce[i] *= mInvMass[i]; // queued external forces (N) -> accelerations (matches CPU path)
		EmulatedDeviceBuffer bVelX, bVelY, bVelZ, bAccX, bAccY, bAccZ;
		bVelX.Upload(mVelX.data(), n * sizeof(float));
		bVelY.Upload(mVelY.data(), n * sizeof(float));
		bVelZ.Upload(mVelZ.data(), n * sizeof(float));
		Array<float> accX(n), accY(n), accZ(n);
		for (uint i = 0; i < n; ++i)
		{
			accX[i] = mForce[i].GetX();
			accY[i] = mForce[i].GetY();
			accZ[i] = mForce[i].GetZ();
		}
		bAccX.Upload(accX.data(), n * sizeof(float));
		bAccY.Upload(accY.data(), n * sizeof(float));
		bAccZ.Upload(accZ.data(), n * sizeof(float));
		ParticleComputeBackend::KernelSPHForce(bPosX.GetData(), bPosY.GetData(), bPosZ.GetData(),
			bVelX.GetData(), bVelY.GetData(), bVelZ.GetData(), bInvMass.GetData(),
			bDensity.GetData(), bPressure.GetData(), offsets.data(), indices.data(), n, h,
			mSettings.mViscosity, mSettings.mSurfaceTension, bAccX.GetData(), bAccY.GetData(), bAccZ.GetData());
		bAccX.Download(accX.data(), n * sizeof(float));
		bAccY.Download(accY.data(), n * sizeof(float));
		bAccZ.Download(accZ.data(), n * sizeof(float));
		for (uint i = 0; i < n; ++i)
			mForce[i] = Vec3(accX[i], accY[i], accZ[i]);
	}
	else
	{
	// Density estimation (Poly6) + EOS pressure.
	RunParallelRanges(inJobSystem, n, "ParticleSPH_Density", [&](uint begin, uint end) {
		float h2 = h * h;
		float selfW = Poly6Kernel(0.0f, h);
		for (uint i = begin; i < end; ++i)
		{
			if (mInvMass[i] <= 0.0f)
				continue;
			float massI = 1.0f / mInvMass[i];
			Vec3 pi(mPosX[i], mPosY[i], mPosZ[i]);
			float rho = massI * selfW;
			mGrid.ForEachNeighbor(i, pi, h, [&](uint j, Vec3Arg pj, float d2) {
				(void)pj;
				float massJ = mInvMass[j] > 0.0f ? 1.0f / mInvMass[j] : massI;
				rho += massJ * Poly6Kernel(d2, h);
			});
			mDensity[i] = rho;
			// Clamp the EOS evaluation density to [0.5, 1.5] * rho0: weakly-compressible SPH
			// targets <5% density variation, and clamping prevents explicit-integration blow-up
			// when a transient compression spike would otherwise produce enormous pressures.
			float rhoEOS = Clamp(rho, 0.5f * mSettings.mRestDensity, 1.5f * mSettings.mRestDensity);
			float p = mSettings.mGasConstant * (rhoEOS - mSettings.mRestDensity);
			mPressure[i] = std::max(p, 0.0f);
			(void)h2;
		}
	});
	// Pressure + viscosity accelerations (symmetric formulation).
	// NB: the SPH governing sums are accelerations (per unit mass), unlike DEM
	// where mForce holds Newtons. Convert any queued external forces (N) to
	// acceleration here, then accumulate into mForce.
	for (uint i = 0; i < n; ++i)
		mForce[i] *= mInvMass[i];
	RunParallelRanges(inJobSystem, n, "ParticleSPH_Force", [&](uint begin, uint end) {
		for (uint i = begin; i < end; ++i)
		{
			if (mInvMass[i] <= 0.0f)
				continue;
			Vec3 pi(mPosX[i], mPosY[i], mPosZ[i]);
			Vec3 vi(mVelX[i], mVelY[i], mVelZ[i]);
			Vec3 f = Vec3::sZero();
			mGrid.ForEachNeighbor(i, pi, h, [&](uint j, Vec3Arg pj, float d2) {
				float dist = std::sqrt(d2);
				if (dist < 1e-9f)
					return;
				Vec3 rij = pi - pj;
				Vec3 dir = rij / dist;
				float massJ = mInvMass[j] > 0.0f ? 1.0f / mInvMass[j] : 0.0f;
				float rhoI = std::max(mDensity[i], 1e-6f), rhoJ = std::max(mDensity[j], 1e-6f);
				// Pressure acceleration: -m_j (p_i/rho_i^2 + p_j/rho_j^2) grad_i W
				// (grad_i W = -dir * |dW/dr| for the spiky kernel, hence the + sign:
				// pressure pushes particle i away from j along +dir.)
				float gradW = SpikyKernelGradientScale(dist, h);
				float pressTerm = (mPressure[i] / (rhoI * rhoI) + mPressure[j] / (rhoJ * rhoJ));
				f += dir * (massJ * pressTerm * gradW);
				// Viscosity acceleration with KINEMATIC viscosity nu (m^2/s), using the
				// pairwise-mean density rhoBar so the pair force is exactly antisymmetric
				// (m_i a_ij + m_j a_ji = 0) and total momentum is conserved.
				Vec3 vj(mVelX[j], mVelY[j], mVelZ[j]);
				float lap = ViscosityKernelLaplacian(dist, h);
				float rhoBar = 0.5f * (rhoI + rhoJ);
				f += (vj - vi) * (mSettings.mViscosity * massJ / rhoBar * lap);
				// Optional cohesion (surface tension surrogate): short-range attraction.
				if (mSettings.mSurfaceTension > 0.0f)
					f -= dir * (mSettings.mSurfaceTension * massJ * gradW * 0.01f);
			});
			mForce[i] += f;
		}
	});
	} // end CPU passes
	// Integrate with accumulated accelerations (pressure/viscosity/external; gravity added here).
	for (uint i = 0; i < n; ++i)
	{
		if (mInvMass[i] <= 0.0f)
			continue;
		Vec3 v(mVelX[i], mVelY[i], mVelZ[i]);
		v += (mSettings.mGravity + mForce[i]) * inDt; // mForce is acceleration in SPH mode
		v *= std::exp(-mSettings.mDamping * inDt);
		mVelX[i] = v.GetX(); mVelY[i] = v.GetY(); mVelZ[i] = v.GetZ();
		mPrevX[i] = mPosX[i]; mPrevY[i] = mPosY[i]; mPrevZ[i] = mPosZ[i];
		mPosX[i] += v.GetX() * inDt; mPosY[i] += v.GetY() * inDt; mPosZ[i] += v.GetZ() * inDt;
		mForce[i] = Vec3::sZero();
	}
	// XSPH velocity smoothing: v_i += eps * sum_j (m_j/rho_j)(v_j - v_i) W_ij.
	// This is the standard WCSPH stabilizer - it diffuses velocity discontinuities
	// (the main source of explicit pressure-force energy injection) while
	// conserving total momentum.
	{
		const float xsphEpsilon = 0.2f;
		RebuildGrid(h);
		// Jacobi update: read from a snapshot (oldVel) and write to newVel, so the
		// pairwise exchange is exactly momentum-conserving and race-free in parallel.
		Array<Vec3> oldVel(n);
		Array<Vec3> newVel(n);
		for (uint i = 0; i < n; ++i)
		{
			oldVel[i] = Vec3(mVelX[i], mVelY[i], mVelZ[i]);
			newVel[i] = oldVel[i];
		}
		RunParallelRanges(inJobSystem, n, "ParticleSPH_XSPH", [&](uint begin, uint end) {
			for (uint i = begin; i < end; ++i)
			{
				if (mInvMass[i] <= 0.0f)
					continue;
				Vec3 pi(mPosX[i], mPosY[i], mPosZ[i]);
				Vec3 vi = oldVel[i];
				Vec3 dv = Vec3::sZero();
				float rhoI = std::max(mDensity[i], 1e-6f);
				mGrid.ForEachNeighbor(i, pi, h, [&](uint j, Vec3Arg pj, float d2) {
					(void)pj;
					float massJ = mInvMass[j] > 0.0f ? 1.0f / mInvMass[j] : 0.0f;
					// Mean-density weighting keeps the XSPH exchange momentum-conserving pairwise.
					float rhoBar = 0.5f * (rhoI + std::max(mDensity[j], 1e-6f));
					dv += (oldVel[j] - vi) * ((massJ / rhoBar) * Poly6Kernel(d2, h));
				});
				newVel[i] = vi + dv * xsphEpsilon;
			}
		});
		for (uint i = 0; i < n; ++i)
		{
			if (mInvMass[i] <= 0.0f)
				continue;
			// Write back velocity only (positions were advanced with pre-XSPH velocity;
			// the smoothing is a velocity-level filter, standard practice).
			mVelX[i] = newVel[i].GetX(); mVelY[i] = newVel[i].GetY(); mVelZ[i] = newVel[i].GetZ();
		}
	}
	ApplyCollisions(inDt, false);
	ApplyBounds();
}

void ParticleSystem::SolveDEM(float inDt, JobSystem *inJobSystem)
{
	uint n = GetNumParticles();
	// Contact search radius = 2 * max radius.
	float maxR = 0.0f;
	for (uint i = 0; i < n; ++i)
		maxR = std::max(maxR, mRadius[i]);
	float searchR = 2.0f * maxR;
	if (searchR <= 0.0f)
		searchR = 0.1f;
	RebuildGrid(searchR);
	// mForce holds Newtons in DEM mode; queued external forces are preserved
	// and contact forces accumulated on top (zeroed again after integration).

	// Effective modulus -> normal stiffness (linearised Hertz: kn = 2 E* sqrt(R* delta) evaluated at current overlap,
	// clamped to a stable linear spring for explicit integration).
	float E = mSettings.mDEMYoungsModulus;
	float nu = Clamp(mSettings.mDEMFriction >= 0.0f ? mSettings.mDEMPoissonRatio : 0.3f, 0.0f, 0.49f);
	float EstarInv = 2.0f * (1.0f - nu * nu) / E;
	float Estar = EstarInv > 0.0f ? 1.0f / EstarInv : E;

	RunParallelRanges(inJobSystem, n, "ParticleDEM_Force", [&](uint begin, uint end) {
		for (uint beginI = begin; beginI < end; ++beginI)
		{
			uint i = beginI;
			if (mInvMass[i] <= 0.0f)
				continue;
			Vec3 pi(mPosX[i], mPosY[i], mPosZ[i]);
			Vec3 vi(mVelX[i], mVelY[i], mVelZ[i]);
			Vec3 f = Vec3::sZero();
			mGrid.ForEachNeighbor(i, pi, searchR, [&](uint j, Vec3Arg pj, float d2) {
				float dist = std::sqrt(d2);
				float overlap = (mRadius[i] + mRadius[j]) - dist;
				if (overlap <= 0.0f || dist < 1e-12f)
					return;
				// Only apply i<j contacts once per ordered pair by processing both directions with 0.5 factor
				// is wasteful; instead each thread computes full force on its own particle (Newton handled below
				// by the counterpart neighbour visit). This keeps races impossible without atomics.
				Vec3 nrm = (pi - pj) / dist;
				float Rstar = (mRadius[i] * mRadius[j]) / std::max(mRadius[i] + mRadius[j], 1e-12f);
				float kn = 2.0f * Estar * std::sqrt(Rstar) * std::sqrt(std::max(overlap, 0.0f));
				kn = std::max(kn, 1.0f);
				Vec3 vj(mVelX[j], mVelY[j], mVelZ[j]);
				float relVn = (vi - vj).Dot(nrm);
				float cn = 2.0f * std::sqrt(std::max(kn * std::min(1.0f / mInvMass[i], mInvMass[j] > 0.0f ? 1.0f / mInvMass[j] : 1.0f / mInvMass[i]), 0.0f)) * mSettings.mDEMContactDamping * 0.05f;
				float fn = kn * overlap - cn * relVn;
				fn = std::max(fn, 0.0f);
				Vec3 force = nrm * fn;
				// Tangential: relative tangential velocity, Coulomb-clamped.
				Vec3 relV = vi - vj;
				Vec3 vt = relV - nrm * relVn;
				float kt = kn * 2.0f / 3.0f;
				Vec3 ft = -vt * kt * 0.001f * inDt; // viscous shear surrogate scaled to stability
				float maxFriction = mSettings.mDEMFriction * fn;
				float ftLen = ft.Length();
				if (ftLen > maxFriction && ftLen > 0.0f)
					ft *= (maxFriction / ftLen);
				force += ft;
				f += force;
			});
			mForce[i] += f;
		}
	});
	// Semi-implicit Euler with substep stability guard (explicit DEM requires small dt).
	for (uint i = 0; i < n; ++i)
	{
		if (mInvMass[i] <= 0.0f)
			continue;
		Vec3 v(mVelX[i], mVelY[i], mVelZ[i]);
		v += (mSettings.mGravity + mForce[i] * mInvMass[i]) * inDt;
		v *= std::exp(-mSettings.mDamping * inDt);
		mVelX[i] = v.GetX(); mVelY[i] = v.GetY(); mVelZ[i] = v.GetZ();
		mPrevX[i] = mPosX[i]; mPrevY[i] = mPosY[i]; mPrevZ[i] = mPosZ[i];
		mPosX[i] += v.GetX() * inDt; mPosY[i] += v.GetY() * inDt; mPosZ[i] += v.GetZ() * inDt;
		mForce[i] = Vec3::sZero();
	}
	ApplyCollisions(inDt, false);
	ApplyBounds();
}

void ParticleSystem::EnsureBuffers()
{
	const uint n = GetNumParticles();
	auto resize_if_needed = [n](Array<float> &inArray, float inFill)
	{
		if (inArray.size() != n)
		{
			uint32 old = uint32(inArray.size());
			inArray.resize(n, inFill);
			for (uint32 i = old; i < n; ++i)
				inArray[i] = inFill;
		}
	};
	resize_if_needed(mPrevX, 0.0f);
	resize_if_needed(mPrevY, 0.0f);
	resize_if_needed(mPrevZ, 0.0f);
	resize_if_needed(mDensity, mSettings.mRestDensity);
	resize_if_needed(mPressure, 0.0f);
	if (mForce.size() != n)
		mForce.resize(n, Vec3::sZero());
	// PBD prev-positions derive from current positions (no jump).
	for (uint i = 0; i < n; ++i)
		if (mPrevX[i] == 0.0f && mPrevY[i] == 0.0f && mPrevZ[i] == 0.0f)
		{
			mPrevX[i] = mPosX[i];
			mPrevY[i] = mPosY[i];
			mPrevZ[i] = mPosZ[i];
		}
}

void ParticleSystem::Step(float inDeltaTime, JobSystem *inJobSystem)
{
	EnsureBuffers();
	if (inDeltaTime <= 0.0f || GetNumParticles() == 0)
		return;
	switch (mSettings.mMode)
	{
	case EParticleMode::PBD:
		Integrate(inDeltaTime);
		SolvePBD(inDeltaTime);
		break;
	case EParticleMode::SPH:
	{
		// Explicit WCSPH requires dt << h/c; cap the substep at 1/960 s for stability.
		const float cMaxDt = 1.0f / 960.0f;
		int numSub = std::max(1, int(std::ceil(inDeltaTime / cMaxDt)));
		float subDt = inDeltaTime / float(numSub);
		for (int s = 0; s < numSub; ++s)
			SolveSPH(subDt, inJobSystem);
		break;
	}
	case EParticleMode::DEM:
	{
		// Explicit DEM contact is stiff: cap the substep (callers may still pass
		// smaller steps; this only subdivides overly large ones for stability).
		const float cMaxDt = 1.0f / 1000.0f;
		int numSub = std::max(1, int(std::ceil(inDeltaTime / cMaxDt)));
		float subDt = inDeltaTime / float(numSub);
		for (int s = 0; s < numSub; ++s)
			SolveDEM(subDt, inJobSystem);
		break;
	}
	}
}

Vec3 ParticleSystem::GetTotalMomentum() const
{
	Vec3 total = Vec3::sZero();
	uint n = GetNumParticles();
	for (uint i = 0; i < n; ++i)
	{
		if (mInvMass[i] <= 0.0f)
			continue;
		total += Vec3(mVelX[i], mVelY[i], mVelZ[i]) / mInvMass[i];
	}
	return total;
}

float ParticleSystem::GetKineticEnergy() const
{
	float ke = 0.0f;
	uint n = GetNumParticles();
	for (uint i = 0; i < n; ++i)
	{
		if (mInvMass[i] <= 0.0f)
			continue;
		ke += 0.5f * (1.0f / mInvMass[i]) * (mVelX[i] * mVelX[i] + mVelY[i] * mVelY[i] + mVelZ[i] * mVelZ[i]);
	}
	return ke;
}

float ParticleSystem::GetAverageDensity() const
{
	if (GetNumParticles() == 0)
		return 0.0f;
	float sum = 0.0f;
	uint n = GetNumParticles();
	for (uint i = 0; i < n; ++i)
		sum += mDensity[i];
	return sum / float(n);
}

JPH_NAMESPACE_END
