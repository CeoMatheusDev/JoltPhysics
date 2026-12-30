// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Physics/Particles/ParticleSystem.h>
#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Collision/ShapeFilter.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Core/Array.h>
#include <Jolt/Core/Reference.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>

JPH_NAMESPACE_BEGIN

class PhysicsSystem;
class JobSystem;

/// Two-way impulse coupling between a ParticleSystem and the rigid bodies
/// in a PhysicsSystem.
///
/// Each coupling step queries every particle (as a sphere of the particle's
/// radius) against the PhysicsSystem's narrowphase and solves the resulting
/// contacts with a sequential-impulse solver:
///  - normal impulses with accumulated-impulse clamping, Baumgarte
///    penetration recovery and restitution,
///  - Coulomb-clamped friction impulses,
///  - full rigid-body effective mass (including rotational terms via the
///    body's world-space inverse inertia),
///  - equal-and-opposite impulses applied to bodies with
///    BodyInterface::AddImpulse / AddAngularImpulse, so linear and angular
///    momentum are transferred consistently (action = -reaction).
/// Particle positions are additionally pushed out of penetration (the body
/// side is recovered through the Baumgarte velocity bias, keeping rigid
/// body transforms owned by the PhysicsSystem).
///
/// Sensor bodies are ignored. Static and kinematic bodies contribute their
/// point velocity but receive no impulse. Particles with inverse mass 0 act
/// as infinite-mass obstacles that still push dynamic bodies.
///
/// Collision filtering is inherited from the filters supplied through
/// SetBodyFilter / SetObjectLayerFilter / SetBroadPhaseLayerFilter /
/// SetShapeFilter (all accept everything by default, matching
/// NarrowPhaseQuery defaults).
///
/// Threading: detection and impulse solving run over fixed-size particle
/// chunks through the supplied JobSystem; per-chunk body impulse
/// accumulators are merged in chunk order. Results are therefore bit-stable
/// regardless of the number of worker threads. Couple() must be called
/// outside PhysicsSystem::Update (between steps), like other
/// BodyInterface velocity/impulse modifications.
class JPH_EXPORT ParticleBodyCoupler : public NonCopyable
{
public:
	JPH_OVERRIDE_NEW_DELETE

	struct Settings
	{
		float	mRestitution = 0.0f;			///< Restitution (combined with the body's by max when mUseBodyMaterial)
		float	mFriction = 0.5f;				///< Friction coefficient (combined with the body's by sqrt(product) when mUseBodyMaterial)
		bool	mUseBodyMaterial = true;		///< Combine friction/restitution with the contacted body's material values
		float	mPenetrationSlop = 0.001f;		///< Penetration allowed without positional correction (m)
		float	mBaumgarte = 0.2f;				///< Fraction of (depth - slop) recovered as bias velocity per step
		float	mMaxRecoveryVelocity = 10.0f;	///< Cap on the Baumgarte bias velocity (m/s)
		float	mRestitutionVelocityThreshold = 1.0f; ///< Restitution only for impact speeds above this (m/s)
		float	mPositionCorrectionFraction = 0.5f; ///< Fraction of remaining penetration removed from the particle per step
		float	mMaxPositionCorrection = 0.25f;	///< Absolute cap on particle position correction per step (m); < 0 means uncapped
		uint	mNumIterations = 3;			///< Sequential-impulse iterations per coupling step
		float	mMaxSeparationDistance = 0.0f;	///< > 0 enables speculative contacts within this distance (m)
	};

							ParticleBodyCoupler() = default;

	/// Bind the coupler to a particle system and a physics system.
	void					Init(ParticleSystem *inParticles, PhysicsSystem *inPhysicsSystem);

	inline ParticleSystem *	GetParticleSystem() const { return mParticles; }
	inline PhysicsSystem *	GetPhysicsSystem() const { return mPhysicsSystem; }
	inline Settings &		GetSettings() { return mSettings; }
	inline const Settings &	GetSettings() const { return mSettings; }

	/// Collision filters (non-owning; nullptr = accept all). Set before stepping.
	void					SetBodyFilter(const BodyFilter *inFilter) { mBodyFilter = inFilter; }
	void					SetObjectLayerFilter(const ObjectLayerFilter *inFilter) { mObjectLayerFilter = inFilter; }
	void					SetBroadPhaseLayerFilter(const BroadPhaseLayerFilter *inFilter) { mBroadPhaseLayerFilter = inFilter; }
	void					SetShapeFilter(const ShapeFilter *inFilter) { mShapeFilter = inFilter; }

	/// Advance the particle system by inDeltaTime, then solve body contacts.
	/// inJobSystem may be null (sequential).
	void					Step(float inDeltaTime, JobSystem *inJobSystem = nullptr);

	/// Only the contact solve (call after ParticleSystem::Step, before/after
	/// PhysicsSystem::Update). inDeltaTime is used for the Baumgarte bias.
	void					Couple(float inDeltaTime, JobSystem *inJobSystem = nullptr);

	// Diagnostics of the last Couple() call
	uint					GetNumContacts() const { return mNumContacts; }
	uint					GetNumPenetratingContacts() const { return mNumPenetratingContacts; }
	float					GetTotalNormalImpulse() const { return mTotalNormalImpulse; }
	float					GetTotalFrictionImpulse() const { return mTotalFrictionImpulse; }

private:
	struct Contact
	{
		uint		mParticleIndex = 0;
		uint		mBodyIndex = 0;			///< Index into mBodySnapshots
		Vec3		mNormal = Vec3::sAxisY();	///< From body toward particle
		Vec3		mTangent1 = Vec3::sAxisX();
		Vec3		mTangent2 = Vec3::sAxisZ();
		Vec3		mPointOnBody;				///< World contact point on the body
		float		mPenetrationDepth = 0.0f;	///< > 0 penetrating, < 0 separated (speculative)
		float		mLambdaN = 0.0f;			///< Accumulated normal impulse
		float		mLambdaT1 = 0.0f;			///< Accumulated friction impulses
		float		mLambdaT2 = 0.0f;
		float		mTargetNormalVelocity = 0.0f; ///< Baumgarte bias (+ restitution on first iteration)
		float		mRestitution = 0.0f;
		float		mFriction = 0.0f;
		float		mEffMassN = 0.0f;			///< Effective inverse-mass terms (1 / k)
		float		mEffMassT1 = 0.0f;
		float		mEffMassT2 = 0.0f;
		bool		mRestitutionComputed = false;
	};

	struct BodySnapshot
	{
		BodyID		mBodyID;
		bool		mIsDynamic = false;
		float		mInvMass = 0.0f;
		Quat		mRotation = Quat::sIdentity();
		Vec3		mCenterOfMass = Vec3::sZero();
		Vec3		mLinearVelocity = Vec3::sZero();	///< At COM, snapshot at Couple() start (plus accumulated deltas below)
		Vec3		mAngularVelocity = Vec3::sZero();
		float		mFriction = 0.5f;
		float		mRestitution = 0.0f;
		Vec3		mDeltaVelocity = Vec3::sZero();		///< Accumulated from coupling impulses this step
		Vec3		mDeltaAngularVelocity = Vec3::sZero();
		Vec3		mAccumImpulse = Vec3::sZero();		///< Total linear impulse to apply to the body
		Vec3		mAccumAngularImpulse = Vec3::sZero(); ///< Total angular impulse (torque * dt equivalent)
	};

	/// Run fn(begin, end) over fixed-size chunks (deterministic merging).
	void					RunChunks(uint inCount, JobSystem *inJobSystem, const char *inName, const std::function<void(uint, uint, uint)> &inFn);
	void					DetectContacts(JobSystem *inJobSystem);
	void					BuildBodySnapshots();
	void					SolveVelocities(JobSystem *inJobSystem, float inDeltaTime);
	void					ApplyBodyImpulses();
	void					CorrectPositions();

	ParticleSystem *		mParticles = nullptr;
	PhysicsSystem *			mPhysicsSystem = nullptr;
	Settings				mSettings;
	Ref<SphereShape>		mUnitSphere;	///< Query shape (scaled per particle)

	const BodyFilter *				mBodyFilter = nullptr;
	const ObjectLayerFilter *		mObjectLayerFilter = nullptr;
	const BroadPhaseLayerFilter *	mBroadPhaseLayerFilter = nullptr;
	const ShapeFilter *				mShapeFilter = nullptr;

	Array<BodySnapshot>		mBodySnapshots;
	Array<Contact>			mContacts;			///< Flat, ordered by particle index
	Array<uint>				mContactCounts;		///< Per-particle contact counts (detection scratch)
	Array<uint>				mContactOffsets;	///< Per-particle start offset in mContacts

	uint					mNumContacts = 0;
	uint					mNumPenetratingContacts = 0;
	float					mTotalNormalImpulse = 0.0f;
	float					mTotalFrictionImpulse = 0.0f;
};

JPH_NAMESPACE_END
