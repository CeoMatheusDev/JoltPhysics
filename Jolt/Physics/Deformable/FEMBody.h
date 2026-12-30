// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Core/Array.h>
#include <Jolt/Core/NonCopyable.h>
#include <Jolt/Math/Vec3.h>
#include <Jolt/Math/Mat44.h>

JPH_NAMESPACE_BEGIN

class SignedDistanceField;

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
class JPH_EXPORT FEMBody : public NonCopyable
{
public:
	JPH_OVERRIDE_NEW_DELETE

	struct Settings
	{
		float			mYoungsModulus = 1e5f;			///< Pa
		float			mPoissonRatio = 0.45f;			///< [-1, 0.5); 0.5 = incompressible
		float			mDensity = 1000.0f;				///< kg/m^3 (vertex masses derived from element volumes)
		Vec3			mGravity = Vec3(0, -9.81f, 0);
		float			mRayleighDamping = 0.1f;		///< Mass-proportional damping coefficient (1/s)
		uint			mNumSubsteps = 8;				///< Solver substeps per Step (stability control)
		float			mGroundY = -FLT_MAX;			///< Ground plane height (disabled when -FLT_MAX)
		float			mGroundFriction = 0.5f;			///< 0..1 tangential velocity retained factor is (1-friction)
	};

	struct Tet
	{
		uint32			mIndices[4] = { 0, 0, 0, 0 };
		Mat44			mDmInv;							///< Inverse of rest edge matrix (3x3 in upper part)
		float			mVolume = 0.0f;					///< Rest volume (absolute)
		float			mMu = 0.0f, mLambda = 0.0f;		///< Cached Lame parameters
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
	Vec3				GetVertexVelocity(uint inIndex) const { return mVelocities[inIndex]; }
	void				SetVertexVelocity(uint inIndex, Vec3Arg inV) { mVelocities[inIndex] = inV; }
	float				GetVertexInvMass(uint inIndex) const { return mInvMass[inIndex]; }
	const Array<Tet> &	GetTets() const { return mTets; }

	/// Pin/unpin a vertex. A pinned vertex is held at mPinTargets (or its current position).
	void				PinVertex(uint inIndex, Vec3Arg inTargetPosition);
	void				PinVertex(uint inIndex) { PinVertex(inIndex, GetVertexPosition(inIndex)); }
	void				UnpinVertex(uint inIndex);
	void				SetPinTarget(uint inIndex, Vec3Arg inTargetPosition);

	/// Add an external force (N) to a vertex, consumed by the next Step.
	void				AddForce(uint inIndex, Vec3Arg inForce);

	/// Optional SDF collider for collision (non-owning).
	void				SetSDFCollider(const SignedDistanceField *inSDF) { mSDF = inSDF; }

	/// Advance by inDeltaTime using internal substeps.
	void				Step(float inDeltaTime);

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
	struct Pin { bool mPinned = false; Vec3 mTarget = Vec3::sZero(); };
	void				AssembleForces(Array<Vec3> &outForces) const;
	void				Substep(float inDt);

	Settings			mSettings;
	Array<Vec3>			mPositions;
	Array<Vec3>			mVelocities;
	Array<Vec3>			mForces;
	Array<float>		mInvMass;
	Array<Pin>			mPins;
	Array<Tet>			mTets;
	const SignedDistanceField * mSDF = nullptr;
};

JPH_NAMESPACE_END
