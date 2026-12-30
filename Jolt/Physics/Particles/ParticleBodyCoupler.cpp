// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Particles/ParticleBodyCoupler.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/BodyLockInterface.h>
#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/MotionProperties.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Core/JobSystem.h>
#include <Jolt/Core/Color.h>
#include <cmath>

JPH_NAMESPACE_BEGIN

void ParticleBodyCoupler::Init(ParticleSystem *inParticles, PhysicsSystem *inPhysicsSystem)
{
	mParticles = inParticles;
	mPhysicsSystem = inPhysicsSystem;
	if (!mUnitSphere)
		mUnitSphere = new SphereShape(1.0f);
}

void ParticleBodyCoupler::RunChunks(uint inCount, JobSystem *inJobSystem, const char *inName, const std::function<void(uint, uint, uint)> &inFn)
{
	if (inCount == 0)
		return;
	// Fixed chunk size (only depends on the particle count, never on the
	// thread count) so merged results are identical for any job pool size.
	uint chunkSize = 256;
	uint numChunks = (inCount + chunkSize - 1) / chunkSize;
	if (numChunks > 128)
	{
		chunkSize = (inCount + 127) / 128;
		numChunks = (inCount + chunkSize - 1) / chunkSize;
	}
	if (!inJobSystem || numChunks <= 1 || inJobSystem->GetMaxConcurrency() <= 1)
	{
		for (uint c = 0; c < numChunks; ++c)
			inFn(c * chunkSize, std::min((c + 1) * chunkSize, inCount), c);
		return;
	}
	JobSystem::Barrier *barrier = inJobSystem->CreateBarrier();
	Array<JobSystem::JobHandle> jobs;
	jobs.reserve(numChunks);
	for (uint c = 0; c < numChunks; ++c)
	{
		uint begin = c * chunkSize;
		uint end = std::min(begin + chunkSize, inCount);
		jobs.push_back(inJobSystem->CreateJob(inName, Color::sOrange, [&inFn, begin, end, c]() { inFn(begin, end, c); }, 0));
	}
	for (auto &h : jobs)
		barrier->AddJob(h);
	inJobSystem->WaitForJobs(barrier);
	inJobSystem->DestroyBarrier(barrier);
}

void ParticleBodyCoupler::Step(float inDeltaTime, JobSystem *inJobSystem)
{
	if (mParticles)
		mParticles->Step(inDeltaTime, inJobSystem);
	Couple(inDeltaTime, inJobSystem);
}

void ParticleBodyCoupler::Couple(float inDeltaTime, JobSystem *inJobSystem)
{
	mNumContacts = 0;
	mNumPenetratingContacts = 0;
	mTotalNormalImpulse = 0.0f;
	mTotalFrictionImpulse = 0.0f;
	mContacts.clear();
	mBodySnapshots.clear();
	if (!mParticles || !mPhysicsSystem || mParticles->GetNumParticles() == 0)
		return;
	if (!mUnitSphere)
		mUnitSphere = new SphereShape(1.0f);

	DetectContacts(inJobSystem);
	if (mContacts.empty())
		return;
	BuildBodySnapshots();
	SolveVelocities(inJobSystem, inDeltaTime);
	ApplyBodyImpulses();
	CorrectPositions();

	mNumContacts = uint(mContacts.size());
	for (const Contact &c : mContacts)
	{
		if (c.mPenetrationDepth > 0.0f)
			++mNumPenetratingContacts;
		mTotalNormalImpulse += c.mLambdaN;
		mTotalFrictionImpulse += std::sqrt(c.mLambdaT1 * c.mLambdaT1 + c.mLambdaT2 * c.mLambdaT2);
	}
}

void ParticleBodyCoupler::DetectContacts(JobSystem *inJobSystem)
{
	uint numParticles = mParticles->GetNumParticles();
	uint chunkSize = 256;
	uint numChunks = (numParticles + chunkSize - 1) / chunkSize;
	if (numChunks > 128)
	{
		chunkSize = (numParticles + 127) / 128;
		numChunks = (numParticles + chunkSize - 1) / chunkSize;
	}
	// Per-chunk contact storage, concatenated in chunk order afterwards.
	Array<Array<Contact>> chunkContacts(numChunks);

	const NarrowPhaseQuery &query = mPhysicsSystem->GetNarrowPhaseQuery();
	const BroadPhaseLayerFilter defaultBPFilter;
	const ObjectLayerFilter defaultObjectFilter;
	const BodyFilter defaultBodyFilter;
	const ShapeFilter defaultShapeFilter;
	const BroadPhaseLayerFilter &bpFilter = mBroadPhaseLayerFilter ? *mBroadPhaseLayerFilter : defaultBPFilter;
	const ObjectLayerFilter &objectFilter = mObjectLayerFilter ? *mObjectLayerFilter : defaultObjectFilter;
	const BodyFilter &bodyFilter = mBodyFilter ? *mBodyFilter : defaultBodyFilter;
	const ShapeFilter &shapeFilter = mShapeFilter ? *mShapeFilter : defaultShapeFilter;

	CollideShapeSettings collideSettings;
	collideSettings.mMaxSeparationDistance = mSettings.mMaxSeparationDistance;
	collideSettings.mCollectFacesMode = ECollectFacesMode::CollectFaces;

	RunChunks(numParticles, inJobSystem, "ParticleBodyDetect", [&](uint inBegin, uint inEnd, uint inChunk) {
		Array<Contact> &out = chunkContacts[inChunk];
		AllHitCollisionCollector<CollideShapeCollector> collector;
		for (uint i = inBegin; i < inEnd; ++i)
		{
			float radius = mParticles->GetRadius(i);
			if (radius <= 0.0f)
				continue;
			Vec3 pos = mParticles->GetPosition(i);
			collector.Reset();
			query.CollideShape(mUnitSphere, Vec3::sReplicate(radius), RMat44::sTranslation(RVec3(pos)), collideSettings, RVec3::sZero(), collector, bpFilter, objectFilter, bodyFilter, shapeFilter);
			for (const CollideShapeResult &hit : collector.mHits)
			{
				Contact c;
				c.mParticleIndex = i;
				// Store the body ID in a dedicated field of the snapshot index for now:
				// we keep BodyID in mBodyIndex's slot companion via a parallel pass below.
				// Instead, encode: snapshots are built from a BodyID list collected here.
				c.mBodyIndex = uint(hit.mBodyID2.GetIndexAndSequenceNumber()); // temporary, replaced by snapshot index
				// Penetration axis points along the direction to move shape 2 (the body)
				// to resolve; the particle must move the opposite way. Note that not
				// all dispatch handlers return a normalized axis (e.g. sphere-vs-box
				// returns the center-to-surface vector), so normalize explicitly.
				Vec3 axis = hit.mPenetrationAxis;
				float axisLength = axis.Length();
				if (axisLength < 1e-8f)
					continue;
				c.mNormal = -axis / axisLength;
				c.mPointOnBody = hit.mContactPointOn2;
				c.mPenetrationDepth = hit.mPenetrationDepth;
				out.push_back(c);
			}
		}
	});

	// Concatenate in chunk order, recording per-particle offsets. Body IDs are
	// temporarily stored as (indexAndSequenceNumber); BuildBodySnapshots
	// reconstructs BodyID from that encoding and rewrites mBodyIndex.
	mContactOffsets.resize(numParticles + 1); std::fill(mContactOffsets.begin(), mContactOffsets.end(), 0);
	mContacts.clear();
	uint particle = 0;
	for (uint c = 0; c < numChunks; ++c)
	{
		for (const Contact &contact : chunkContacts[c])
		{
			while (particle < contact.mParticleIndex)
			{
				mContactOffsets[particle + 1] = uint(mContacts.size());
				++particle;
			}
			mContacts.push_back(contact);
		}
	}
	while (particle < numParticles)
	{
		mContactOffsets[particle + 1] = uint(mContacts.size());
		++particle;
	}
}

void ParticleBodyCoupler::BuildBodySnapshots()
{
	mBodySnapshots.clear();
	const BodyLockInterface &lockInterface = mPhysicsSystem->GetBodyLockInterface();

	auto findOrAdd = [&](const BodyID &inBodyID) -> int {
		for (uint i = 0; i < mBodySnapshots.size(); ++i)
			if (mBodySnapshots[i].mBodyID == inBodyID)
				return int(i);
		BodySnapshot snap;
		snap.mBodyID = inBodyID;
		{
			BodyLockRead lock(lockInterface, inBodyID);
			const Body *body = &lock.GetBody();
			if (!body || body->IsSensor())
				return -1; // sensors are ignored by the coupler
			snap.mIsDynamic = body->GetMotionType() == EMotionType::Dynamic;
			snap.mRotation = body->GetRotation();
			snap.mCenterOfMass = Vec3(body->GetCenterOfMassPosition());
			snap.mFriction = body->GetFriction();
			snap.mRestitution = body->GetRestitution();
			const MotionProperties *mp = body->GetMotionPropertiesUnchecked();
			if (mp && body->GetMotionType() != EMotionType::Static)
			{
				snap.mLinearVelocity = mp->GetLinearVelocity();
				snap.mAngularVelocity = mp->GetAngularVelocity();
				snap.mInvMass = snap.mIsDynamic ? mp->GetInverseMassUnchecked() : 0.0f;
			}
		}
		mBodySnapshots.push_back(snap);
		return int(mBodySnapshots.size() - 1);
	};

	// Rewrite temporary body encodings into snapshot indices; drop sensor contacts.
	uint writeIndex = 0;
	for (uint i = 0; i < mContacts.size(); ++i)
	{
		Contact &c = mContacts[i];
		BodyID bodyID = BodyID(c.mBodyIndex);
		int snapIndex = findOrAdd(bodyID);
		if (snapIndex < 0)
			continue;
		c.mBodyIndex = uint(snapIndex);
		mContacts[writeIndex++] = c;
	}
	mContacts.resize(writeIndex);
	// Rebuild offsets after possible removals (contacts remain particle-ordered).
	uint numParticles = mParticles->GetNumParticles();
	mContactOffsets.resize(numParticles + 1); std::fill(mContactOffsets.begin(), mContactOffsets.end(), 0);
	for (const Contact &c : mContacts)
		++mContactOffsets[c.mParticleIndex + 1];
	for (uint p = 1; p <= numParticles; ++p)
		mContactOffsets[p] += mContactOffsets[p - 1];

	// Per-contact solver preparation: tangents, combined material, linear effective mass.
	for (Contact &c : mContacts)
	{
		const BodySnapshot &snap = mBodySnapshots[c.mBodyIndex];
		float invMp = mParticles->GetInvMass(c.mParticleIndex);
		// Tangent basis
		Vec3 arbitrary = std::fabs(c.mNormal.GetY()) < 0.9f ? Vec3::sAxisY() : Vec3::sAxisX();
		c.mTangent1 = (arbitrary - c.mNormal * arbitrary.Dot(c.mNormal)).NormalizedOr(Vec3::sAxisX());
		c.mTangent2 = c.mNormal.Cross(c.mTangent1);

		// Combined material (Jolt conventions)
		c.mFriction = mSettings.mUseBodyMaterial ? std::sqrt(std::max(0.0f, mSettings.mFriction * snap.mFriction)) : mSettings.mFriction;
		c.mRestitution = mSettings.mUseBodyMaterial ? std::max(mSettings.mRestitution, snap.mRestitution) : mSettings.mRestitution;

		// Linear part of the effective mass; the rotational part (world inverse
		// inertia term) is added in SolveVelocities, where MotionProperties are read.
		float linearMass = invMp + snap.mInvMass;
		c.mEffMassN = linearMass;
		c.mEffMassT1 = linearMass;
		c.mEffMassT2 = linearMass;
	}
}

void ParticleBodyCoupler::SolveVelocities(JobSystem *inJobSystem, float inDeltaTime)
{
	uint numParticles = mParticles->GetNumParticles();
	uint numSnap = uint(mBodySnapshots.size());
	if (numSnap == 0 || mContacts.empty())
		return;

	// Add rotational effective-mass terms using each body's MotionProperties.
	{
		const BodyLockInterface &lockInterface = mPhysicsSystem->GetBodyLockInterface();
		// Cache inverse-inertia application per snapshot: store rotation already in snapshot.
		for (Contact &c : mContacts)
		{
			BodySnapshot &snap = mBodySnapshots[c.mBodyIndex];
			if (!snap.mIsDynamic)
				continue;
			BodyID bodyID = snap.mBodyID;
			BodyLockRead lock(lockInterface, bodyID);
			const Body *body = &lock.GetBody();
			const MotionProperties *mp = body ? body->GetMotionPropertiesUnchecked() : nullptr;
			if (!mp)
				continue;
			Vec3 r = c.mPointOnBody - snap.mCenterOfMass;
			auto rotationalTerm = [&](Vec3Arg inDir) -> float {
				Vec3 ang = mp->MultiplyWorldSpaceInverseInertiaByVector(snap.mRotation, r.Cross(inDir));
				return inDir.Dot(ang.Cross(r));
			};
			c.mEffMassN += rotationalTerm(c.mNormal);
			c.mEffMassT1 += rotationalTerm(c.mTangent1);
			c.mEffMassT2 += rotationalTerm(c.mTangent2);
		}
	}

	// Baumgarte bias targets (per contact).
	float invDt = inDeltaTime > 0.0f ? 1.0f / inDeltaTime : 0.0f;
	for (Contact &c : mContacts)
	{
		float pen = std::max(0.0f, c.mPenetrationDepth - mSettings.mPenetrationSlop);
		float bias = mSettings.mBaumgarte * pen * invDt;
		if (mSettings.mMaxRecoveryVelocity >= 0.0f)
			bias = std::min(bias, mSettings.mMaxRecoveryVelocity);
		c.mTargetNormalVelocity = bias;
	}

	uint chunkSize = 256;
	uint numChunks = (numParticles + chunkSize - 1) / chunkSize;
	if (numChunks > 128)
	{
		chunkSize = (numParticles + 127) / 128;
		numChunks = (numParticles + chunkSize - 1) / chunkSize;
	}
	Array<Vec3> chunkLin(numChunks * numSnap);
	Array<Vec3> chunkAng(numChunks * numSnap);

	for (uint iteration = 0; iteration < mSettings.mNumIterations; ++iteration)
	{
		std::fill(chunkLin.begin(), chunkLin.end(), Vec3::sZero());
		std::fill(chunkAng.begin(), chunkAng.end(), Vec3::sZero());

		RunChunks(numParticles, inJobSystem, "ParticleBodySolve", [&](uint inBegin, uint inEnd, uint inChunk) {
			Vec3 *linAcc = chunkLin.data() + size_t(inChunk) * numSnap;
			Vec3 *angAcc = chunkAng.data() + size_t(inChunk) * numSnap;
			for (uint pi = inBegin; pi < inEnd; ++pi)
			{
				uint begin = mContactOffsets[pi];
				uint end = mContactOffsets[pi + 1];
				if (begin >= end)
					continue;
				float invMp = mParticles->GetInvMass(pi);
				Vec3 vel = mParticles->GetVelocity(pi);
				for (uint ci = begin; ci < end; ++ci)
				{
					Contact &c = mContacts[ci];
					if (c.mEffMassN <= 0.0f && invMp <= 0.0f)
						continue;
					BodySnapshot &snap = mBodySnapshots[c.mBodyIndex];
					Vec3 r = c.mPointOnBody - snap.mCenterOfMass;
					Vec3 bodyPointVel = snap.mLinearVelocity + snap.mDeltaVelocity + (snap.mAngularVelocity + snap.mDeltaAngularVelocity).Cross(r);
					Vec3 relVel = vel - bodyPointVel;

					Vec3 applied = Vec3::sZero();

					// Restitution target on first touch
					if (!c.mRestitutionComputed)
					{
						c.mRestitutionComputed = true;
						float vn = relVel.Dot(c.mNormal);
						if (vn < -mSettings.mRestitutionVelocityThreshold)
							c.mTargetNormalVelocity = std::max(c.mTargetNormalVelocity, -c.mRestitution * vn);
					}

					// Normal impulse (accumulated, clamped >= 0)
					if (c.mEffMassN > 0.0f)
					{
						float vn = relVel.Dot(c.mNormal);
						float dLambda = -(vn - c.mTargetNormalVelocity) / c.mEffMassN;
						float newLambda = std::max(0.0f, c.mLambdaN + dLambda);
						dLambda = newLambda - c.mLambdaN;
						c.mLambdaN = newLambda;
						applied += c.mNormal * dLambda;
					}

					// Friction impulses (accumulated, Coulomb clamped by normal impulse)
					float maxFriction = c.mFriction * c.mLambdaN;
					if (maxFriction > 0.0f)
					{
						if (c.mEffMassT1 > 0.0f)
						{
							float vt = relVel.Dot(c.mTangent1);
							float dLambda = -vt / c.mEffMassT1;
							float newLambda = Clamp(c.mLambdaT1 + dLambda, -maxFriction, maxFriction);
							dLambda = newLambda - c.mLambdaT1;
							c.mLambdaT1 = newLambda;
							applied += c.mTangent1 * dLambda;
						}
						if (c.mEffMassT2 > 0.0f)
						{
							float vt = relVel.Dot(c.mTangent2);
							float dLambda = -vt / c.mEffMassT2;
							float newLambda = Clamp(c.mLambdaT2 + dLambda, -maxFriction, maxFriction);
							dLambda = newLambda - c.mLambdaT2;
							c.mLambdaT2 = newLambda;
							applied += c.mTangent2 * dLambda;
						}
					}

					vel += applied * invMp;
					linAcc[c.mBodyIndex] -= applied;
					angAcc[c.mBodyIndex] -= r.Cross(applied);
				}
				mParticles->SetVelocity(pi, vel);
			}
		});

		// Merge chunk accumulators in chunk order (deterministic) and advance
		// snapshot velocities used by the next iteration.
		const BodyLockInterface &lockInterface = mPhysicsSystem->GetBodyLockInterface();
		for (uint s = 0; s < numSnap; ++s)
		{
			BodySnapshot &snap = mBodySnapshots[s];
			if (!snap.mIsDynamic)
				continue;
			Vec3 totalLin = Vec3::sZero();
			Vec3 totalAng = Vec3::sZero();
			for (uint ch = 0; ch < numChunks; ++ch)
			{
				totalLin += chunkLin[size_t(ch) * numSnap + s];
				totalAng += chunkAng[size_t(ch) * numSnap + s];
			}
			snap.mAccumImpulse += totalLin;
			snap.mAccumAngularImpulse += totalAng;
			snap.mDeltaVelocity += totalLin * snap.mInvMass;
			{
				BodyLockRead lock(lockInterface, snap.mBodyID);
				const Body *body = &lock.GetBody();
				const MotionProperties *mp = body ? body->GetMotionPropertiesUnchecked() : nullptr;
				if (mp)
					snap.mDeltaAngularVelocity += mp->MultiplyWorldSpaceInverseInertiaByVector(snap.mRotation, totalAng);
			}
		}
	}
}

void ParticleBodyCoupler::ApplyBodyImpulses()
{
	BodyInterface &bodyInterface = mPhysicsSystem->GetBodyInterface();
	for (const BodySnapshot &snap : mBodySnapshots)
	{
		if (!snap.mIsDynamic)
			continue;
		if (snap.mAccumImpulse != Vec3::sZero())
			bodyInterface.AddImpulse(snap.mBodyID, snap.mAccumImpulse);
		if (snap.mAccumAngularImpulse != Vec3::sZero())
			bodyInterface.AddAngularImpulse(snap.mBodyID, snap.mAccumAngularImpulse);
	}
}

void ParticleBodyCoupler::CorrectPositions()
{
	for (uint pi = 0; pi < mParticles->GetNumParticles(); ++pi)
	{
		float invMp = mParticles->GetInvMass(pi);
		if (invMp <= 0.0f)
			continue;
		uint begin = mContactOffsets[pi];
		uint end = mContactOffsets[pi + 1];
		const Contact *deepest = nullptr;
		for (uint ci = begin; ci < end; ++ci)
			if (!deepest || mContacts[ci].mPenetrationDepth > deepest->mPenetrationDepth)
				deepest = &mContacts[ci];
		if (!deepest || deepest->mPenetrationDepth <= mSettings.mPenetrationSlop)
			continue;
		const BodySnapshot &snap = mBodySnapshots[deepest->mBodyIndex];
		float weight = invMp / (invMp + snap.mInvMass);
		float corr = (deepest->mPenetrationDepth - mSettings.mPenetrationSlop) * mSettings.mPositionCorrectionFraction * weight;
		if (mSettings.mMaxPositionCorrection >= 0.0f)
			corr = std::min(corr, mSettings.mMaxPositionCorrection);
		if (corr > 0.0f)
			mParticles->SetPosition(pi, mParticles->GetPosition(pi) + deepest->mNormal * corr);
	}
}

JPH_NAMESPACE_END
