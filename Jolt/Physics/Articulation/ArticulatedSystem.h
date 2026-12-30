// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Core/Array.h>
#include <Jolt/Core/NonCopyable.h>
#include <Jolt/Math/Vec3.h>
#include <Jolt/Math/Mat44.h>
#include <Jolt/Math/Quat.h>
#include <Jolt/Core/Reference.h>
#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Body/BodyID.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Collision/ShapeFilter.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/ObjectStream/SerializableObject.h>

JPH_NAMESPACE_BEGIN

/// Joint type for an articulated body link.
enum class EArticulationJointType
{
	Fixed,		///< 0 DOF, rigidly welded to parent
	Revolute,	///< 1 DOF rotation about mAxis
	Prismatic,	///< 1 DOF translation along mAxis
	Spherical,	///< 3 DOF (three revolute sub-axes X, Y, Z in the joint frame)
};

/// Definition of one link (body) of an articulation tree. Link 0 is the
/// fixed base; every other link has exactly one parent joint, which yields
/// a tree (branching allowed).
struct ArticulatedLink
{
	float				mMass = 1.0f;								///< kg (ignored for the fixed base)
	Vec3				mInertiaDiagonal = Vec3(1, 1, 1);			///< Principal moments of inertia about the COM (link frame)
	Vec3				mCenterOfMass = Vec3::sZero();			///< COM offset in link frame (joint frame of this link)
	int					mParent = -1;							///< Parent link index (-1 for base)
	EArticulationJointType mJointType = EArticulationJointType::Fixed;
	Vec3				mAxis = Vec3::sAxisX();					///< Joint axis in the joint frame (revolute/prismatic)
	Vec3				mParentAnchor = Vec3::sZero();			///< Joint origin expressed in the parent link frame
	Vec3				mChildAnchor = Vec3::sZero();				///< Joint origin expressed in this link frame
	float				mMinAngle = -FLT_MAX, mMaxAngle = FLT_MAX;///< Joint limits (revolute: rad, prismatic: m; spherical: per-axis, X/Y/Z)
	bool				mHasLimits = false;
	float				mLimitRestitution = 0.0f;		///< 0 = inelastic stop at limits, >0 reflects velocity * factor
	Vec3				mCollisionSphereCenter = Vec3::sZero(); ///< Optional link collision sphere center (link/COM frame)
	float				mCollisionRadius = 0.0f;		///< Optional link collision sphere radius (m); 0 disables
	Vec3				mGravityBiasScale = Vec3(1, 1, 1);		///< Reserved (per-axis gravity scaling, currently unused by solver)
};

JPH_DECLARE_SERIALIZABLE_OUTSIDE_CLASS(JPH_EXPORT, ArticulatedLink);

/// Per-DOF drive (motor) configuration.
struct ArticulationMotor
{
	bool				mEnabled = false;
	float				mTarget = 0.0f;				///< Target position (rad or m)
	float				mStiffness = 0.0f;			///< kp (N m / rad or N / m)
	float				mDamping = 0.0f;			///< kd
	float				mMaxForce = FLT_MAX;		///< Torque/force saturation
	float				mFriction = 0.0f;			///< Viscous joint friction coefficient
};

JPH_DECLARE_SERIALIZABLE_OUTSIDE_CLASS(JPH_EXPORT, ArticulationMotor);

/// Reduced-coordinate articulation system.
///
/// Dynamics are formulated in joint coordinates q (one coordinate per joint
/// DOF):  M(q) qdd + h(q, qd) = tau,  where M is the joint-space mass matrix
/// obtained from body Jacobians (M = sum J^T I_body J, algebraically identical
/// to the mass matrix built by the Composite Rigid Body Algorithm), h contains
/// Coriolis/centrifugal and gravity terms obtained by recursive bias
/// acceleration propagation (equivalent to RNEA with qdd = 0), and tau holds
/// motor, friction and external generalized forces. The dense system is
/// solved either by Gaussian elimination of the dense mass matrix
/// (reference) or by the Featherstone articulated-body algorithm in O(n)
/// time (default, algebraically equivalent - validated by tests that
/// compare both solvers on random trees).
///
/// This is a true reduced-coordinate system: constraints between parent and
/// child are eliminated by construction rather than solved iteratively.
class PhysicsSystem;
class SphereShape;

/// Forward-dynamics solver selection.
enum class EArticulationSolver
{
	JacobianMassMatrix,	///< Dense joint-space mass matrix + Gaussian solve, O(n^3) (reference solver)
	FeatherstoneABA		///< Featherstone articulated-body algorithm, O(n) (default for large trees)
};

class JPH_EXPORT ArticulatedSystem : public SerializableObject, public RefTarget<ArticulatedSystem>, public NonCopyable
{
	JPH_DECLARE_SERIALIZABLE_VIRTUAL(JPH_EXPORT, ArticulatedSystem)

public:

						ArticulatedSystem() = default;

	/// Gravity used by the solver (m/s^2).
	void				SetGravity(Vec3Arg inGravity) { mGravity = inGravity; }
	Vec3				GetGravity() const { return mGravity; }

	/// Add a link. Links must be added parent-before-child. The first link
	/// (index 0) is the fixed base and must have mParent = -1.
	/// Returns the link index.
	uint				AddLink(const ArticulatedLink &inLink);

	uint				GetNumLinks() const { return uint(mLinks.size()); }
	uint				GetNumDOFs() const { return mNumDOFs; }
	const ArticulatedLink & GetLink(uint inIndex) const { return mLinks[inIndex]; }

	/// Generalized coordinates.
	const Array<float> & GetPositions() const { return mQ; }
	const Array<float> & GetVelocities() const { return mQd; }
	void				SetPosition(uint inDOF, float inValue);
	void				SetVelocity(uint inDOF, float inValue);
	float				GetPosition(uint inDOF) const { return mQ[inDOF]; }
	float				GetVelocity(uint inDOF) const { return mQd[inDOF]; }

	/// First DOF index of a link's joint (-1 if fixed/base).
	int					GetLinkDOFStart(uint inLink) const;

	/// Configure the motor of a DOF.
	void				SetMotor(uint inDOF, const ArticulationMotor &inMotor);
	ArticulationMotor &	GetMotor(uint inDOF) { return mMotors[inDOF]; }

	/// Add a generalized force (torque/force per DOF), consumed by next Step.
	void				AddGeneralizedForce(uint inDOF, float inForce);
	/// Add an external world force at a world point on a link (mapped through the Jacobian).
	void				AddExternalForce(uint inLink, Vec3Arg inWorldPoint, Vec3Arg inForce);
	/// Add an external world torque about a link COM.
	void				AddExternalTorque(uint inLink, Vec3Arg inTorque);

	/// World transform (link frame) of a link, refreshed by FK in Step / UpdateKinematics.
	Mat44				GetLinkWorldTransform(uint inLink) const;
	Vec3				GetLinkCenterOfMassPosition(uint inLink) const;

	/// Run forward kinematics (refreshes cached world transforms/angular velocities).
	void				UpdateKinematics();

	/// Select the forward-dynamics solver. FeatherstoneABA is O(n) and
	/// algebraically equivalent to the dense Jacobian solver (validated by
	/// unit tests); the dense solver remains as reference/fallback.
	void				SetSolver(EArticulationSolver inSolver) { mSolver = inSolver; }
	EArticulationSolver GetSolver() const { return mSolver; }

	/// Advance the articulation by inDeltaTime (semi-implicit Euler in joint space).
	void				Step(float inDeltaTime);

	/// Attach a PhysicsSystem for two-way link-vs-body collision (non-owning).
	/// Links with mCollisionRadius > 0 are queried as spheres after each
	/// Step; contacts are resolved with sequential impulses in both
	/// directions: the generalized impulse M^-1 J^T lambda is applied to
	/// the articulation and -lambda to the body (effective masses use the
	/// dense joint-space mass matrix, factorized once per contacting step;
	/// forward-dynamics accelerations still use the selected solver).
	/// Systems above 256 DOF, or with a singular mass matrix, fall back to
	/// the legacy one-way generalized projection (bodies not pushed).
	/// Sensor bodies are ignored.
	void				SetPhysicsSystem(PhysicsSystem *inPhysicsSystem) { mPhysicsSystem = inPhysicsSystem; }
	void				SetBodyFilter(const BodyFilter *inFilter) { mBodyFilter = inFilter; }
	void				SetObjectLayerFilter(const ObjectLayerFilter *inFilter) { mObjectLayerFilter = inFilter; }
	void				SetBroadPhaseLayerFilter(const BroadPhaseLayerFilter *inFilter) { mBroadPhaseLayerFilter = inFilter; }
	void				SetShapeFilter(const ShapeFilter *inFilter) { mShapeFilter = inFilter; }
	/// Restitution for link-vs-body contacts (combined with the body's by max).
	void				SetLinkCollisionRestitution(float inRestitution) { mLinkCollisionRestitution = inRestitution; }
	/// Friction for link-vs-body contacts (combined with the body's by sqrt(product)).
	void				SetLinkCollisionFriction(float inFriction) { mLinkCollisionFriction = inFriction; }
	/// Number of link-body contacts resolved in the last Step().
	uint				GetLastStepLinkContactCount() const { return mLastLinkContactCount; }

	/// Total kinetic energy of all links.
	float				GetKineticEnergy() const;
	/// Joint-space mass matrix (row-major n x n, n = GetNumDOFs()); returned for testing/debugging.
	void				ComputeMassMatrix(Array<float> &outMatrix) const;

	/// World velocity of a point rigidly attached to a link, from the
	/// current generalized velocities (sum of J_col * qd over ancestor
	/// DOFs). Phase 4.4: exposed for external contact couplers (e.g.
	/// ArticulatedFEMCoupler). Requires an ensured structure (call
	/// UpdateKinematics() or Step() first).
	Vec3				GetLinkPointVelocity(uint inLink, Vec3Arg inWorldPoint) const;
	/// Directional inverse effective mass of a link point,
	/// dir^T J M^-1 J^T dir (unit dir). Returns 0 when the point cannot
	/// move along dir through the joints (fixed base, perpendicular
	/// Jacobian) or when the dense mass matrix is unavailable
	/// (n > 256 DOFs or singular). The LU factorization is cached and
	/// reused while generalized positions are unchanged.
	float				GetLinkPointInverseMass(uint inLink, Vec3Arg inWorldPoint, Vec3Arg inDirection) const;
	/// Apply a world impulse at a point rigidly attached to a link:
	/// qd += M^-1 J^T impulse (dense mass matrix, cached LU as above).
	/// Returns false when no factorization is available (see
	/// GetLinkPointInverseMass); the impulse is then not applied.
	bool				ApplyLinkImpulse(uint inLink, Vec3Arg inWorldPoint, Vec3Arg inImpulse);

private:
	/// Per-link dynamics state computed by the forward propagation pass,
	/// shared by the dense and ABA solvers.
	struct DynLink
	{
		Mat44				mRot = Mat44::sIdentity();
		Vec3				mCom = Vec3::sZero();
		Vec3				mJC = Vec3::sZero();		///< Child-side joint point (world)
		Vec3				mW = Vec3::sZero();			///< Angular velocity
		Vec3				mAlphaBias = Vec3::sZero();	///< Bias angular acceleration (qdd = 0)
		Vec3				mVelCom = Vec3::sZero();
		Vec3				mAccBiasCom = Vec3::sZero();
	};

	struct DOFInfo
	{
		uint			mLink = 0;				///< Link this DOF moves
		uint			mJointDOFIndex = 0;		///< 0/1/2 sub-axis within the joint
		bool			mIsPrismatic = false;
		Vec3			mLocalAxis = Vec3::sAxisX();
	};

	struct LinkState
	{
		Mat44			mWorld = Mat44::sIdentity();	///< Link frame in world
		Vec3			mAngularVelocity = Vec3::sZero();
		Vec3			mJointPointWorld = Vec3::sZero();
	};

	/// Rebuild derived structure (DOF table, per-link states, motor/force
	/// array sizes) if inconsistent - e.g. after ObjectStream
	/// deserialization, which restores primary state only. Cheap size
	/// checks on the fast path.
	void				EnsureStructure();
	void				ForwardKinematics(bool inComputeBias);
	uint				DescendantOrSelf(uint inLink, uint inAncestor) const;
	/// Per-DOF world axes/joint points and per-link rotation/COM positions
	/// from generalized positions alone (extracted from ComputeMassMatrix;
	/// single source of truth for point Jacobians).
	void				ComputeDOFWorldFK(Array<Vec3> &outAxisWorld, Array<Vec3> &outJointWorld, Array<Mat44> &outLinkRot, Array<Vec3> &outLinkCom) const;
	/// Ensure the cached dense mass-matrix LU (keyed by mQ) is valid.
	bool				EnsurePointImpulseLU() const;

	/// Forward propagation: FK, per-DOF world axes/joint points, velocities and
	/// bias accelerations (qdd = 0). Identical math to the original dense Step.
	void				PropagateDynamics(Array<DynLink> &outDyn, Array<Vec3> &outDofAxisWorld, Array<Vec3> &outDofJointWorld) const;
	/// tau = queued generalized forces + motors (PD, saturated) + viscous friction.
	void				ComputeGeneralizedForces(Array<float> &outTau) const;
	/// Featherstone ABA: solves M qdd = tau - h in O(n). tau includes motors/queued forces.
	void				SolveAccelerationsABA(const Array<DynLink> &inDyn, const Array<float> &inTau, Array<float> &outQdd) const;
	/// Semi-implicit integration + joint limit clamping (shared by both solvers).
	void				IntegrateAndClampLimits(const Array<float> &inQdd, float inDeltaTime);
	/// Link-vs-body collision projection (only when a PhysicsSystem is attached).
	void				CollideLinksWithBodies(const Array<DynLink> &inDyn, const Array<Vec3> &inDofAxisWorld, const Array<Vec3> &inDofJointWorld, float inDeltaTime);

	Vec3				mGravity = Vec3(0, -9.81f, 0);
	Array<ArticulatedLink> mLinks;
	Array<DOFInfo>		mDOFs;
	Array<int>			mLinkDOFStart;		///< Per link, -1 when fixed/base
	Array<float>		mQ, mQd;
	Array<ArticulationMotor> mMotors;
	Array<float>		mGeneralizedForces;
	Array<LinkState>	mStates;
	uint				mNumDOFs = 0;
	uint				mNumLinks = 0;
	EArticulationSolver	mSolver = EArticulationSolver::FeatherstoneABA;
	PhysicsSystem *		mPhysicsSystem = nullptr;
	const BodyFilter *	mBodyFilter = nullptr;
	const ObjectLayerFilter * mObjectLayerFilter = nullptr;
	const BroadPhaseLayerFilter * mBroadPhaseLayerFilter = nullptr;
	const ShapeFilter *	mShapeFilter = nullptr;
	Ref<SphereShape>		mLinkQuerySphere;
	float				mLinkCollisionRestitution = 0.0f;
	float				mLinkCollisionFriction = 0.5f;
	uint				mLastLinkContactCount = 0;
	// Cached LU of the dense mass matrix for point-impulse queries
	// (invalidated whenever generalized positions change).
	mutable Array<float>	mPointImpulseLU;
	mutable Array<float>	mPointImpulseLUQ;
	mutable Array<int>	mPointImpulsePivots;
	mutable bool			mPointImpulseLUValid = false;
};

JPH_NAMESPACE_END
