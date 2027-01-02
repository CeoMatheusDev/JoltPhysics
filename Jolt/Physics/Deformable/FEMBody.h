// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Core/Array.h>
#include <Jolt/Core/NonCopyable.h>
#include <Jolt/Math/Vec3.h>
#include <Jolt/Math/Mat44.h>
#include <Jolt/Core/Reference.h>
#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Body/BodyID.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Collision/ShapeFilter.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/ObjectStream/SerializableObject.h>
#include <Jolt/Physics/Particles/ParticleSystem.h>

JPH_NAMESPACE_BEGIN

class SignedDistanceField;
class PhysicsSystem;
class SphereShape;

/// Finite-element deformable body based on a tetrahedral volume mesh.
///
/// Material model: compressible Neo-Hookean hyperelasticity
///   P(F) = mu (F - F^{-T}) + lambda ln(J) F^{-T},  J = det(F)
/// with Lame parameters derived from Young's modulus E and Poisson ratio nu.
/// Forces are assembled per element as H = V * P * gradPhi (gradient of the
/// barycentric shape functions in the rest configuration) and integrated with
/// semi-implicit Euler + Rayleigh damping on configurable substeps.
/// Neo-Hookean is stable for the moderate-to-large deformations typical of
/// soft bodies and handles volume preservation well; very stiff materials
/// require small substeps (documented in Settings).
///
/// The FEM body is deliberately independent of SoftBody (which remains the
/// XPBD constraint-based system). Interoperability:
///  - pinned vertices can be driven to a target position each step
///    (e.g. skinned to a Body's transform),
///  - ground-plane and SDF colliders provide collision response,
///  - vertex positions/velocities are queryable by the caller.
class JPH_EXPORT FEMBody : public SerializableObject, public RefTarget<FEMBody>, public NonCopyable
{
	JPH_DECLARE_SERIALIZABLE_VIRTUAL(JPH_EXPORT, FEMBody)

public:

	struct Settings
	{
		JPH_DECLARE_SERIALIZABLE_NON_VIRTUAL(JPH_EXPORT, Settings)
		float			mYoungsModulus = 1e5f;			///< Pa
		float			mPoissonRatio = 0.45f;			///< [-1, 0.5); 0.5 = incompressible
		float			mDensity = 1000.0f;				///< kg/m^3 (vertex masses derived from element volumes)
		Vec3			mGravity = Vec3(0, -9.81f, 0);
		float			mRayleighDamping = 0.1f;		///< Mass-proportional damping coefficient (1/s)
		uint			mNumSubsteps = 8;				///< Solver substeps per Step (stability control)
		float			mGroundY = -FLT_MAX;			///< Ground plane height (disabled when -FLT_MAX)
		float			mGroundFriction = 0.5f;			///< 0..1 tangential velocity retained factor is (1-friction)
		// Rigid-body coupling (active when SetPhysicsSystem() has been called)
		float			mNodeCollisionRadius = 0.05f;///< Sphere radius used to query each vertex against bodies (m)
		float			mBodyFriction = 0.5f;		///< Friction vs bodies (combined with the body's by sqrt(product) when mUseBodyMaterial)
		float			mBodyRestitution = 0.0f;	///< Restitution vs bodies (combined with the body's by max when mUseBodyMaterial)
		bool			mUseBodyMaterial = true;	///< Combine friction/restitution with the contacted body's values
		float			mBodyPenetrationSlop = 0.001f; ///< Penetration allowed without correction vs bodies (m)
		float			mBodyBaumgarte = 0.2f;		///< Fraction of (depth - slop) recovered as bias velocity per substep
		float			mBodyMaxRecoveryVelocity = 10.0f; ///< Cap on Baumgarte bias velocity vs bodies (m/s)

		// Inverted-element recovery: after each substep, vertices of elements with
		// det(F) < 0 are restored to their previous-substep positions and their
		// velocities damped. Prevents a single bad impact from poisoning the mesh.
		bool			mRecoverInvertedElements = true;

		// Corotational linear elasticity: F is polar-decomposed each assembly
		// (F = R·U) and stress is linear elasticity on the Biot strain
		// (U − I) in the rotated frame, P = R·(λ tr(ε) I + 2μ ε). Objective
		// under rigid rotation (zero stress for pure rotation) and robust for
		// large rotations; falls back to Neo-Hookean per element when the
		// polar decomposition fails (singular F).
		bool			mCorotational = false;
		// Hybrid XPBD: after force integration each substep, tet volumes are
		// projected toward their rest volumes with one XPBD Gauss-Seidel
		// pass (constraint C = V − V0, compliance α = scale·V0/K_bulk,
		// K_bulk = λ + 2μ/3). Deviatoric response stays with the FEM stress;
		// the projection removes volumetric drift/compression.
		bool			mXPBDVolumeProjection = false;
		float				mXPBDVolumeComplianceScale = 1.0f; ///< < 1 stiffer, > 1 softer
		// Vertex self-collision: non-adjacent vertices closer than this
		// thickness are pushed apart positionally each substep (0 = off).
		float				mSelfCollisionThickness = 0.0f;
	};

	struct Tet
	{
		JPH_DECLARE_SERIALIZABLE_NON_VIRTUAL(JPH_EXPORT, Tet)
		uint32			mIndices[4] = { 0, 0, 0, 0 };
		Mat44			mDmInv;							///< Inverse of rest edge matrix (3x3 in upper part)
		float			mVolume = 0.0f;					///< Rest volume (absolute)
		float			mMu = 0.0f, mLambda = 0.0f;		///< Cached Lame parameters
	};

	struct Pin
	{
		JPH_DECLARE_SERIALIZABLE_NON_VIRTUAL(JPH_EXPORT, Pin)
		bool								mPinned = false;
		Vec3								mTarget = Vec3::sZero();
	};

						FEMBody() = default;
						FEMBody(const Settings &inSettings) : mSettings(inSettings) { }

	void				SetSettings(const Settings &inSettings) { mSettings = inSettings; }
	const Settings &	GetSettings() const { return mSettings; }

	/// Set the mesh. Vertices are copied; per-vertex masses are computed from
	/// incident tet volumes * density (lumped). Degenerate tets are skipped.
	/// Returns the number of accepted tets.
	uint				SetMesh(const Array<Vec3> &inVertices, const Array<uint32> &inTetIndices /*4 per tet*/);

	/// Convenience: regular grid box mesh split into 5 tets per voxel.
	/// Returns false on invalid input. Vertices are ordered x-fastest.
	bool				CreateBoxGrid(Vec3Arg inMin, Vec3Arg inMax, uint inNumCellsX, uint inNumCellsY, uint inNumCellsZ);

	uint				GetNumVertices() const { return uint(mPositions.size()); }
	uint				GetNumTets() const { return uint(mTets.size()); }
	Vec3				GetVertexPosition(uint inIndex) const { return mPositions[inIndex]; }
	void				SetVertexPosition(uint inIndex, Vec3Arg inV) { if (inIndex < mPositions.size()) mPositions[inIndex] = inV; }
	Vec3				GetVertexVelocity(uint inIndex) const { return mVelocities[inIndex]; }
	void				SetVertexVelocity(uint inIndex, Vec3Arg inV) { mVelocities[inIndex] = inV; }
	float				GetVertexInvMass(uint inIndex) const { return mInvMass[inIndex]; }
	const Array<Tet> &	GetTets() const { return mTets; }

	/// Pin/unpin a vertex. A pinned vertex is held at mPinTargets (or its current position).
	bool				IsVertexPinned(uint inIndex) const { return inIndex < mPins.size() && mPins[inIndex].mPinned; }
	void				PinVertex(uint inIndex, Vec3Arg inTargetPosition);
	void				PinVertex(uint inIndex) { PinVertex(inIndex, GetVertexPosition(inIndex)); }
	void				UnpinVertex(uint inIndex);
	void				SetPinTarget(uint inIndex, Vec3Arg inTargetPosition);

	/// Add an external force (N) to a vertex, consumed by the next Step.
	void				AddForce(uint inIndex, Vec3Arg inForce);

	/// Optional SDF collider for collision (non-owning).
	void				SetSDFCollider(const SignedDistanceField *inSDF) { mSDF = inSDF; }

	/// Attach a PhysicsSystem for two-way rigid-body coupling (non-owning).
	/// Each substep, every free vertex is queried (as a sphere of
	/// Settings::mNodeCollisionRadius) against the narrowphase; vertex
	/// velocities are corrected with the rigid-body effective mass and the
	/// equal-and-opposite impulse is accumulated onto the body
	/// (AddImpulse/AddAngularImpulse), so momentum is conserved across the
	/// coupling. Sensor bodies are ignored; static/kinematic bodies
	/// contribute their point velocity but receive no impulse. Must be used
	/// outside PhysicsSystem::Update, between steps.
	void				SetPhysicsSystem(PhysicsSystem *inPhysicsSystem) { mPhysicsSystem = inPhysicsSystem; }
	PhysicsSystem *		GetPhysicsSystem() const { return mPhysicsSystem; }

	/// Collision filters for the rigid-body coupling queries (non-owning, nullptr = accept all).
	void				SetBodyFilter(const BodyFilter *inFilter) { mBodyFilter = inFilter; }
	void				SetObjectLayerFilter(const ObjectLayerFilter *inFilter) { mObjectLayerFilter = inFilter; }
	void				SetBroadPhaseLayerFilter(const BroadPhaseLayerFilter *inFilter) { mBroadPhaseLayerFilter = inFilter; }
	void				SetShapeFilter(const ShapeFilter *inFilter) { mShapeFilter = inFilter; }

	/// Number of elements currently inverted (det(F) <= 0). Diagnostic for robustness monitoring.
	uint				GetNumInvertedElements() const;
	/// Number of inverted elements detected (and recovered, if enabled) in the last Step().
	uint				GetLastStepInvertedElementCount() const { return mLastInvertedCount; }
	/// Number of body contacts resolved in the last Step() (rigid-body coupling diagnostic).
	uint				GetLastStepBodyContactCount() const { return mLastBodyContactCount; }
	/// Number of self-collision corrections applied in the last Step() (0 when disabled).
	uint				GetLastStepSelfCollisionCount() const { return mLastSelfCollisionCount; }
	/// Total number of full self-collision resolution passes executed
	/// (Phase 4.3 zero-contact optimisation diagnostic: passes are skipped
	/// while every vertex has moved less than thickness/16 since the last
	/// pass, bounding any missed penetration to < thickness/8).
	uint64				GetSelfCollisionResolutionCount() const { return mSelfCollisionResolutionCount; }
	/// Total polar-decomposition Newton iterations performed by
	/// corotational stress evaluations (Phase 5.1 warm-start diagnostic).
	uint64				GetPolarIterationCount() const { return mPolarIterationCount; }
	/// Current total signed volume of the mesh (sum of tet volumes; diagnostic).
	float				GetCurrentVolume() const;

	/// Advance by inDeltaTime using internal substeps. When inJobSystem is
	/// given, element stress+assembly is parallelised over tet ranges with
	/// per-chunk force buffers (deterministic for a fixed job count;
	/// summation order differs from sequential at float-rounding level).
	void				Step(float inDeltaTime, JobSystem *inJobSystem = nullptr);

	/// Deformation gradient F for a tet (columns = deformed edges * DmInv).
	Mat44				ComputeDeformationGradient(uint inTetIndex) const;
	/// First Piola-Kirchhoff stress P for a tet.
	Mat44				ComputeStress(uint inTetIndex) const;
	/// Green-Lagrange strain E = 0.5 (F^T F - I) for a tet.
	Mat44				ComputeStrain(uint inTetIndex) const;
	/// Total elastic + kinetic energy (diagnostics).
	float				GetKineticEnergy() const;
	float				GetElasticEnergy() const;

private:

	/// Rebuild/resize scratch buffers after ObjectStream deserialization:
	/// forces are re-zeroed, pins resized to vertex count, prev-substep
	/// positions derived from current positions. Cheap size checks.
	void				EnsureBuffers();
	void				AssembleForces(Array<Vec3> &outForces, JobSystem *inJobSystem);
	void				Substep(float inDt, JobSystem *inJobSystem);
	/// Ground-plane + SDF positional projection (removes inward normal
	/// velocity). Called before and after XPBD/self-collision projection
	/// within a substep so those projections cannot leave vertices inside
	/// the ground/SDF (Phase 4.4 ordering fix).
	void				ApplyGroundAndSDFCollisions();
	void				EnsureWarmRotCache() const;
	void				CollideNodesWithBodies(float inDt);
	void				RecoverInvertedElements();
	/// One XPBD Gauss-Seidel pass over tet-volume constraints (see Settings).
	void				ProjectVolumesXPBD(float inDt);
	/// Positional vertex self-collision for non-adjacent pairs (see Settings).
	void				ResolveSelfCollisions(float inDt);
	/// (Re)build the vertex adjacency set used by self-collision (lazy; see EnsureBuffers).
	void				RebuildAdjacency();
	bool				AreAdjacent(uint inA, uint inB) const;

	struct BodyAccum
	{
		BodyID			mBodyID;
		bool			mIsDynamic = false;
		float			mInvMass = 0.0f;
		Quat			mRotation = Quat::sIdentity();
		Vec3			mCenterOfMass = Vec3::sZero();
		Vec3			mLinearVelocity = Vec3::sZero();
		Vec3			mAngularVelocity = Vec3::sZero();
		float			mFriction = 0.5f;
		float			mRestitution = 0.0f;
		Vec3			mImpulse = Vec3::sZero();		///< Accumulated linear impulse for the body
		Vec3			mAngularImpulse = Vec3::sZero();///< Accumulated angular impulse for the body
	};

	Settings			mSettings;
	Array<Vec3>			mPositions;
	Array<Vec3>			mVelocities;
	Array<Vec3>			mForces;
	Array<float>		mInvMass;
	Array<Pin>			mPins;
	Array<Tet>			mTets;
	const SignedDistanceField * mSDF = nullptr;
	Array<Vec3>			mPrevSubstepPositions;
	PhysicsSystem *		mPhysicsSystem = nullptr;
	const BodyFilter *	mBodyFilter = nullptr;
	const ObjectLayerFilter * mObjectLayerFilter = nullptr;
	const BroadPhaseLayerFilter * mBroadPhaseLayerFilter = nullptr;
	const ShapeFilter *	mShapeFilter = nullptr;
	Ref<SphereShape>		mQuerySphere;
	Array<BodyAccum>		mBodyAccums;
	uint					mLastInvertedCount = 0;
	uint					mLastBodyContactCount = 0;
	uint					mLastSelfCollisionCount = 0;
	Array<Array<Vec3>>		mAssemblyBuffers;
	// Warm-start cache for corotational polar decomposition (Phase 5.1):
	// previous converged rotation per tet (9 floats, column-major).
	// Derived state, never serialized; invalidated when untracked.
	mutable Array<float>	mWarmRot;
	mutable Array<uint8>	mWarmRotValid;
	mutable uint64			mPolarIterationCount = 0;			///< Per-chunk force buffers for parallel assembly
	Array<Vec3>				mElasticForcesScratch;	///< Reused elastic-force buffer (explicitly zeroed per assembly)
	Array<Vec3>				mProjectionDelta;			///< Scratch positional corrections (XPBD / self-collision)
	Array<uint64>			mAdjacentPairs;			///< Sorted (min<<32|max) vertex pairs sharing a tet
	SpatialHashGrid			mSelfGrid;				///< Scratch grid for self-collision queries
	Array<float>			mGridPosX, mGridPosY, mGridPosZ; ///< SoA scratch views for mSelfGrid
	Array<Vec3>			mSelfCheckedPositions;	///< Positions at last full self-collision pass
	float				mSelfCheckedThickness = 0.0f; ///< Thickness the checked positions belong to
	uint64				mSelfCollisionResolutionCount = 0; ///< Full resolution passes executed
	bool					mAdjacencyDirty = true;	///< Rebuild mAdjacentPairs at next Step
};

JPH_NAMESPACE_END
