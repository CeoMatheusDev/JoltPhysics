// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Core/Array.h>
#include <Jolt/Core/UnorderedMap.h>
#include <Jolt/Core/HashTable.h>
#include <functional>
#include <Jolt/Core/NonCopyable.h>
#include <Jolt/Math/Vec3.h>
#include <Jolt/Math/Float3.h>
#include <Jolt/Geometry/AABox.h>
#include <Jolt/ObjectStream/SerializableObject.h>
#include <Jolt/Core/Reference.h>

JPH_NAMESPACE_BEGIN

class JobSystem;
class SignedDistanceField;

/// Solver family used by ParticleSystem.
enum class EParticleMode
{
	PBD,	///< Position Based Dynamics (distance + volume constraints, XPBD-style compliance)
	SPH,	///< Weakly-compressible SPH (Monaghan EOS, Poly6/Spiky/Viscosity kernels)
	DEM		///< Discrete Element Method (spring-damper + Coulomb friction granular contact)
};

/// Spatial hash grid for neighbour search. Rebuilt every step; storage is
/// reused across steps (no per-step heap allocation in steady state).
/// Cell indices are hashed to 64-bit keys and stored in a Jolt UnorderedMap
/// mapping a cell to a contiguous range in a sorted index buffer.
class JPH_EXPORT SpatialHashGrid : public NonCopyable
{
public:
	JPH_OVERRIDE_NEW_DELETE
						SpatialHashGrid() = default;

	/// (Re)build the grid for the given positions. inCellSize must be >= search radius.
	void				Build(const Array<float> &inPosX, const Array<float> &inPosY, const Array<float> &inPosZ, float inCellSize);

	/// Visit every particle j (j != i) whose cell is within the 27 neighbouring
	/// cells of particle i and whose distance is < inRadius. Callback returns
	/// bool-ish void; distance-squared is provided to avoid recomputation.
	template <typename TFunc>
	inline void			ForEachNeighbor(uint inIndex, Vec3Arg inPos, float inRadius, TFunc &&inFunc) const
	{
		if (mCellSize <= 0.0f || mEntries.empty())
			return;
		float r2 = inRadius * inRadius;
		int cx = int(std::floor(inPos.GetX() / mCellSize));
		int cy = int(std::floor(inPos.GetY() / mCellSize));
		int cz = int(std::floor(inPos.GetZ() / mCellSize));
		for (int dz = -1; dz <= 1; ++dz)
		for (int dy = -1; dy <= 1; ++dy)
		for (int dx = -1; dx <= 1; ++dx)
		{
			uint64 key = HashCell(cx + dx, cy + dy, cz + dz);
			auto it = mCellMap.find(key);
			if (it == mCellMap.end())
				continue;
			for (uint k = it->second.mStart; k < it->second.mStart + it->second.mCount; ++k)
			{
				uint j = mEntries[k];
				if (j == inIndex)
					continue;
				Vec3 jp(mPosX[j], mPosY[j], mPosZ[j]);
				float d2 = (inPos - jp).LengthSq();
				if (d2 < r2 && d2 > 0.0f)
					inFunc(j, jp, d2);
			}
		}
	}

	float				GetCellSize() const { return mCellSize; }
	uint				GetNumCells() const { return uint(mCellMap.size()); }

private:
	struct CellRange { uint mStart = 0; uint mCount = 0; };
	static uint64		HashCell(int inX, int inY, int inZ)
	{
		// Splitmix-style mixing of the three coordinates.
		uint64 h = uint64(uint32(inX)) * 0x9E3779B97F4A7C15ull;
		h ^= uint64(uint32(inY)) * 0xC2B2AE3D27D4EB4Full + (h << 6) + (h >> 2);
		h ^= uint64(uint32(inZ)) * 0x165667B19E3779F9ull + (h << 6) + (h >> 2);
		h ^= h >> 29;
		h *= 0xBF58476D1CE4E5B9ull;
		h ^= h >> 32;
		return h;
	}

	// NOTE: mPos* are non-owning views set during Build (pointers into the
	// ParticleSystem SoA arrays, which outlive the grid within a step).
	const float *		mPosX = nullptr;
	const float *		mPosY = nullptr;
	const float *		mPosZ = nullptr;
	float				mCellSize = 0.0f;
	Array<uint>			mEntries;					///< Particle indices grouped by cell
	UnorderedMap<uint64, CellRange> mCellMap;		///< Cell hash -> range in mEntries
};

/// A standalone particle simulation system (PBD / SPH / DEM).
///
/// Storage is Structure-of-Arrays (separate X/Y/Z arrays for position and
/// velocity, plus per-particle mass/radius/density/pressure arrays) so that
/// neighbour loops stream contiguously and SIMD-friendly. All solver buffers
/// are preallocated on Reserve/AddParticle growth and reused every step;
/// Step() performs no heap allocation in steady state apart from the spatial
/// hash (whose storage is also reused).
///
/// Collision with the world is handled by:
///  - a list of oriented planes (normal, offset) with friction/restitution, and
///  - a list of SignedDistanceField colliders (push-out along the SDF gradient),
/// which together support non-convex obstacles. Two-way rigid-body
/// coupling (momentum-conserving impulses in both directions) is provided
/// by ParticleBodyCoupler, which queries this system against a
/// PhysicsSystem's narrowphase; callers may additionally sample body
/// velocities via SetVelocityField.
class JPH_EXPORT ParticleSystem : public SerializableObject, public RefTarget<ParticleSystem>, public NonCopyable
{
	JPH_DECLARE_SERIALIZABLE_VIRTUAL(JPH_EXPORT, ParticleSystem)

public:

	struct DistanceConstraint
	{
		JPH_DECLARE_SERIALIZABLE_NON_VIRTUAL(JPH_EXPORT, DistanceConstraint)
		uint			mA = 0, mB = 0;
		float			mRestLength = 0.0f;
		float			mCompliance = 0.0f;	///< XPBD compliance (0 = rigid)
		float			mLambda = 0.0f;		///< Accumulated XPBD multiplier, reset each step
	};

	struct VolumeConstraint
	{
		JPH_DECLARE_SERIALIZABLE_NON_VIRTUAL(JPH_EXPORT, VolumeConstraint)
		uint			mIndices[4] = { 0, 0, 0, 0 };
		float			mRestVolume = 0.0f;
		float			mCompliance = 0.0f;
		float			mLambda = 0.0f;
	};

	struct PlaneCollider
	{
		JPH_DECLARE_SERIALIZABLE_NON_VIRTUAL(JPH_EXPORT, PlaneCollider)
		Vec3			mNormal = Vec3::sAxisY();
		float			mOffset = 0.0f;		///< Plane: n.x = offset (solid below/outside)
		float			mFriction = 0.5f;	///< 0..1
		float			mRestitution = 0.0f;
	};

	/// All solver parameters for the three modes.
	struct Settings
	{
		JPH_DECLARE_SERIALIZABLE_NON_VIRTUAL(JPH_EXPORT, Settings)
		EParticleMode	mMode = EParticleMode::PBD;
		Vec3			mGravity = Vec3(0, -9.81f, 0);
		float			mDamping = 0.01f;			///< Velocity damping coefficient (1/s-ish blend factor per step clamp)

		// PBD
		uint			mNumIterations = 10;
		float			mSleepVelocityThreshold = 0.0f;

		// SPH ( weakly compressible, Monaghan )
		float			mRestDensity = 1000.0f;
		float			mGasConstant = 200.0f;		///< EOS stiffness k in p = k (rho - rho0)
		float			mViscosity = 0.01f;			///< Kinematic viscosity nu (m^2/s); 0 disables viscous acceleration
		float			mSmoothingLength = 0.1f;	///< Kernel support radius h (search radius)
		float			mSurfaceTension = 0.0f;		///< Optional cohesive coefficient (short-range attraction)

		// DEM
		float			mDEMYoungsModulus = 1e7f;
		float			mDEMPoissonRatio = 0.3f;
		float			mDEMFriction = 0.5f;
		float			mDEMRestitution = 0.3f;
		float			mDEMContactDamping = 50.0f;

		// Common
		AABox			mBounds;					///< If valid and non-empty, particles are clamped inside (boundary condition)
		bool			mUseBounds = false;
	};

						ParticleSystem() = default;
						ParticleSystem(const Settings &inSettings) : mSettings(inSettings) { }

	void				SetSettings(const Settings &inSettings) { mSettings = inSettings; }
	const Settings &	GetSettings() const { return mSettings; }
	Settings &			GetSettings() { return mSettings; }

	/// Preallocate capacity for inMaxParticles (avoids reallocation during the run).
	void				Reserve(uint inMaxParticles);

	/// Add a particle; returns its index. inRadius is used by DEM (contact radius),
	/// inInvMass = 0 pins the particle.
	uint				AddParticle(Vec3Arg inPosition, Vec3Arg inVelocity, float inMass, float inRadius = 0.05f);

	/// Swap-remove a particle (invalidates constraints referencing it - caller must rebuild).
	void				RemoveParticle(uint inIndex);
	void				Clear();
	uint				GetNumParticles() const { return uint(mPosX.size()); }
	uint				GetCapacity() const { return uint(mPosX.capacity()); }

	// SoA accessors
	Vec3				GetPosition(uint inIndex) const { return Vec3(mPosX[inIndex], mPosY[inIndex], mPosZ[inIndex]); }
	Vec3				GetVelocity(uint inIndex) const { return Vec3(mVelX[inIndex], mVelY[inIndex], mVelZ[inIndex]); }
	void				SetPosition(uint inIndex, Vec3Arg inV) { mPosX[inIndex] = inV.GetX(); mPosY[inIndex] = inV.GetY(); mPosZ[inIndex] = inV.GetZ(); }
	void				SetVelocity(uint inIndex, Vec3Arg inV) { mVelX[inIndex] = inV.GetX(); mVelY[inIndex] = inV.GetY(); mVelZ[inIndex] = inV.GetZ(); }
	float				GetInvMass(uint inIndex) const { return mInvMass[inIndex]; }
	float				GetMass(uint inIndex) const { return mInvMass[inIndex] > 0.0f ? 1.0f / mInvMass[inIndex] : 0.0f; }
	void				SetInvMass(uint inIndex, float inInvMass) { mInvMass[inIndex] = inInvMass; }
	float				GetRadius(uint inIndex) const { return mRadius[inIndex]; }
	float				GetDensity(uint inIndex) const { return mDensity[inIndex]; }
	float				GetPressure(uint inIndex) const { return mPressure[inIndex]; }

	const Array<float> & GetPosX() const { return mPosX; }
	const Array<float> & GetPosY() const { return mPosY; }
	const Array<float> & GetPosZ() const { return mPosZ; }
	const Array<float> & GetVelX() const { return mVelX; }
	const Array<float> & GetVelY() const { return mVelY; }
	const Array<float> & GetVelZ() const { return mVelZ; }

	/// Constraints (PBD).
	void				AddDistanceConstraint(uint inA, uint inB, float inRestLength, float inCompliance = 0.0f);
	void				AddVolumeConstraint(const uint32 inIndices[4], float inRestVolume, float inCompliance = 0.0f);
	Array<DistanceConstraint> & GetDistanceConstraints() { return mDistanceConstraints; }
	Array<VolumeConstraint> &	GetVolumeConstraints() { return mVolumeConstraints; }
	void				ClearConstraints() { mDistanceConstraints.clear(); mVolumeConstraints.clear(); }

	/// World collision.
	void				AddPlaneCollider(const PlaneCollider &inPlane) { mPlanes.push_back(inPlane); }
	void				ClearPlaneColliders() { mPlanes.clear(); }
	void				AddSDFCollider(const SignedDistanceField *inSDF) { mSDFColliders.push_back(inSDF); }
	void				ClearSDFColliders() { mSDFColliders.clear(); }

	/// External fields / coupling.
	/// Velocity field callback: V(x) sampled per particle (e.g. velocity of a rigid body / moving platform).
	using VelocityField = std::function<Vec3(Vec3Arg inPosition)>;
	void				SetVelocityField(VelocityField inField) { mVelocityField = std::move(inField); }

	/// Queue an external force (N) applied to a particle during the next Step.
	void				AddForce(uint inIndex, Vec3Arg inForce);

	/// Advance the simulation by inDeltaTime. If inJobSystem is non-null the
	/// SPH/DEM force loops and the spatial-hash build are parallelised over
	/// particle index ranges; otherwise they run sequentially.
	void				Step(float inDeltaTime, JobSystem *inJobSystem = nullptr);

	// Diagnostics
	Vec3				GetTotalMomentum() const;
	float				GetKineticEnergy() const;
	float				GetAverageDensity() const;
	SpatialHashGrid &	GetGrid() { return mGrid; }
	const SpatialHashGrid & GetGrid() const { return mGrid; }

	/// SPH kernel helpers (exposed for testing / GPU shader parity).
	static float		Poly6Kernel(float inDistSq, float inH);
	static float		SpikyKernelGradientScale(float inDist, float inH);	///< dW/dr magnitude factor (without direction)
	static float		ViscosityKernelLaplacian(float inDist, float inH);

private:
	/// Rebuild/resize scratch buffers if sizes are inconsistent with the
	/// particle arrays (e.g. after ObjectStream deserialization, which
	/// restores primary state only). Cheap size checks; no-op in normal use.
	void				EnsureBuffers();
	void				Integrate(float inDt);
	void				SolvePBD(float inDt);
	void				SolveSPH(float inDt, JobSystem *inJobSystem);
	void				SolveDEM(float inDt, JobSystem *inJobSystem);
	void				UpdateVelocitiesFromPositions(float inDt);
	void				ApplyCollisions(float inDt, bool inPositionLevel);
	void				ApplyBounds();
	void				RebuildGrid(float inCellSize);

	Settings			mSettings;
	Array<float>		mPosX, mPosY, mPosZ;	///< SoA positions
	Array<float>		mVelX, mVelY, mVelZ;	///< SoA velocities
	Array<float>		mPrevX, mPrevY, mPrevZ;	///< PBD previous positions
	Array<float>		mInvMass;
	Array<float>		mRadius;
	Array<float>		mDensity;
	Array<float>		mPressure;
	Array<Vec3>			mForce;					///< Per-particle accumulated force (SPH/DEM/external)
	Array<DistanceConstraint> mDistanceConstraints;
	Array<VolumeConstraint>	mVolumeConstraints;
	Array<PlaneCollider>		mPlanes;
	Array<const SignedDistanceField *> mSDFColliders;
	SpatialHashGrid		mGrid;
	VelocityField		mVelocityField;
};

JPH_NAMESPACE_END
