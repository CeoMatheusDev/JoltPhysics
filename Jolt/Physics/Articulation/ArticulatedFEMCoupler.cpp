// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Articulation/ArticulatedFEMCoupler.h>

#include <algorithm>
#include <cmath>

JPH_NAMESPACE_BEGIN

uint ArticulatedFEMCoupler::Resolve(ArticulatedSystem &inArticulation, FEMBody &inFEM, float inDeltaTime)
{
	mLastContactCount = 0;
	if (!(inDeltaTime > 0.0f) || inFEM.GetNumVertices() == 0 || inArticulation.GetNumLinks() == 0)
		return 0;

	// Refresh cached world transforms/angular velocities (also ensures the
	// derived DOF structure the point helpers rely on).
	inArticulation.UpdateKinematics();

	const bool twoWay = mSettings.mDirection == EArticulatedFEMCouplingDirection::TwoWay;
	const float restitution = std::clamp(mSettings.mRestitution, 0.0f, 1.0f);
	const float frictionMu = std::max(0.0f, mSettings.mFriction);
	const float vertexRadius = std::max(0.0f, mSettings.mVertexRadius);
	const uint numIterations = std::max(1u, mSettings.mIterations);
	const float invDt = 1.0f / inDeltaTime;

	// Solver constants mirror ArticulatedSystem's link-vs-body solver.
	constexpr float cSlop = 0.001f;
	constexpr float cBaumgarte = 0.2f;
	constexpr float cMaxBiasVel = 3.0f;
	constexpr float cRestitutionThreshold = 1.0f;

	struct Contact
	{
		uint	mLink = 0;
		uint	mVertex = 0;
		Vec3	mPoint = Vec3::sZero();		///< Contact point on the link (world)
		Vec3	mNormal = Vec3::sZero();		///< Link center -> FEM vertex (world)
		Vec3	mTangent = Vec3::sZero();
		float	mPenetration = 0.0f;
		float	mInvMassVertex = 0.0f;
		float	mKnLink = 0.0f;				///< Articulation inverse effective mass (normal)
		float	mKn = 0.0f;					///< mKnLink + mInvMassVertex
		float	mKt = 0.0f;					///< Inverse effective mass (tangent), for friction
		float	mVnTarget = 0.0f;				///< Desired separating velocity (vVert - vLink) . n
		float	mLambdaN = 0.0f;				///< Accumulated normal impulse (>= 0)
		float	mLambdaT = 0.0f;				///< Accumulated friction impulse along -tangent
		bool	mHasFriction = false;
		bool	mActive = false;
	};
	Array<Contact> contacts;

	const uint numLinks = inArticulation.GetNumLinks();
	const uint numVerts = inFEM.GetNumVertices();
	for (uint linkIdx = 0; linkIdx < numLinks; ++linkIdx)
	{
		const ArticulatedLink &link = inArticulation.GetLink(linkIdx);
		if (!(link.mCollisionRadius > 0.0f))
			continue;
		const Mat44 world = inArticulation.GetLinkWorldTransform(linkIdx);
		const Vec3 center = inArticulation.GetLinkCenterOfMassPosition(linkIdx)
			+ world.Multiply3x3(link.mCollisionSphereCenter);
		const float linkRadius = link.mCollisionRadius;
		const float contactDist = linkRadius + vertexRadius;
		const float contactDistSq = contactDist * contactDist;

		for (uint v = 0; v < numVerts; ++v)
		{
			const float invMass = inFEM.GetVertexInvMass(v);
			if (invMass <= 0.0f || inFEM.IsVertexPinned(v))
				continue;
			const Vec3 pos = inFEM.GetVertexPosition(v);
			const Vec3 r = pos - center;
			if (r.LengthSq() >= contactDistSq)
				continue;

			Contact c;
			c.mLink = linkIdx;
			c.mVertex = v;
			c.mInvMassVertex = invMass;
			const float dist = std::sqrt(std::max(0.0f, r.LengthSq()));
			if (dist > 1e-9f)
			{
				c.mNormal = r / dist;
			}
			else
			{
				// Vertex (nearly) at the sphere center: direction is
				// ill-defined; separate against the relative velocity,
				// falling back to +X (Baumgarte bias is capped, so this
				// degenerate spawn case recovers over a few steps).
				Vec3 rel = inFEM.GetVertexVelocity(v) - inArticulation.GetLinkPointVelocity(linkIdx, center);
				const float len = rel.Length();
				c.mNormal = len > 1e-9f ? -rel / len : Vec3::sAxisX();
			}
			c.mPenetration = contactDist - dist;
			c.mPoint = center + c.mNormal * linkRadius;
			contacts.push_back(c);
		}
	}
	if (contacts.empty())
		return 0;

	// ---- Per-contact preparation (effective masses, targets). ----
	for (Contact &c : contacts)
	{
		const Vec3 vVert = inFEM.GetVertexVelocity(c.mVertex);
		const Vec3 vLink = inArticulation.GetLinkPointVelocity(c.mLink, c.mPoint);
		const Vec3 vRel = vVert - vLink;
		const float vn = vRel.Dot(c.mNormal);

		c.mKnLink = twoWay ? inArticulation.GetLinkPointInverseMass(c.mLink, c.mPoint, c.mNormal) : 0.0f;
		c.mKn = c.mKnLink + c.mInvMassVertex;
		if (!std::isfinite(c.mKn) || c.mKn < 1e-12f)
			continue;
		// Graze guard (same criterion as the link-vs-body solver): neither
		// side can move along the normal, so the response is ill-posed.
		if (c.mKnLink < 1e-3f && c.mInvMassVertex < 1e-3f)
			continue;

		const float pen = std::max(0.0f, c.mPenetration - cSlop);
		float vnTarget = std::min(pen * cBaumgarte * invDt, cMaxBiasVel);
		if (vn < -cRestitutionThreshold && restitution > 0.0f)
			vnTarget += -restitution * vn;
		c.mVnTarget = vnTarget;

		// Friction tangent: direction of the vertex's tangential sliding.
		const Vec3 vtVec = vRel - c.mNormal * vn;
		const float vtLen = vtVec.Length();
		if (vtLen > 1e-9f && frictionMu > 0.0f)
		{
			c.mTangent = vtVec / vtLen;
			const float ktLink = twoWay ? inArticulation.GetLinkPointInverseMass(c.mLink, c.mPoint, c.mTangent) : 0.0f;
			c.mKt = ktLink + c.mInvMassVertex;
			if (c.mKt > 1e-12f && std::isfinite(c.mKt) && (ktLink >= 1e-3f || c.mInvMassVertex >= 1e-3f))
				c.mHasFriction = true;
		}
		c.mActive = true;
	}

	// ---- Sequential impulses. ----
	for (uint iter = 0; iter < numIterations; ++iter)
	{
		for (Contact &c : contacts)
		{
			if (!c.mActive)
				continue;
			const Vec3 vVert = inFEM.GetVertexVelocity(c.mVertex);
			const Vec3 vLink = inArticulation.GetLinkPointVelocity(c.mLink, c.mPoint);
			const Vec3 vRel = vVert - vLink;
			const float vn = vRel.Dot(c.mNormal);

			// Normal: accumulated impulse clamp at >= 0.
			float lambdaNew = c.mLambdaN + (c.mVnTarget - vn) / c.mKn;
			if (!std::isfinite(lambdaNew))
				continue;
			lambdaNew = std::max(0.0f, lambdaNew);
			const float delta = lambdaNew - c.mLambdaN;
			c.mLambdaN = lambdaNew;
			if (delta != 0.0f)
			{
				inFEM.SetVertexVelocity(c.mVertex, vVert + c.mNormal * (delta * c.mInvMassVertex));
				if (twoWay)
					inArticulation.ApplyLinkImpulse(c.mLink, c.mPoint, -c.mNormal * delta);
			}

			// Friction: accumulated impulse along -tangent, Coulomb-clamped
			// by mu * lambdaN. Recompute vt with the post-normal velocity.
			if (c.mHasFriction && c.mLambdaN > 0.0f)
			{
				const Vec3 vVert2 = inFEM.GetVertexVelocity(c.mVertex);
				const Vec3 vLink2 = inArticulation.GetLinkPointVelocity(c.mLink, c.mPoint);
				const float vt = (vVert2 - vLink2).Dot(c.mTangent);
				const float maxFriction = frictionMu * c.mLambdaN;
				float lambdaTNew = std::clamp(c.mLambdaT + vt / c.mKt, -maxFriction, maxFriction);
				if (!std::isfinite(lambdaTNew))
					continue;
				const float deltaT = lambdaTNew - c.mLambdaT;
				c.mLambdaT = lambdaTNew;
				if (deltaT != 0.0f)
				{
					inFEM.SetVertexVelocity(c.mVertex, vVert2 - c.mTangent * (deltaT * c.mInvMassVertex));
					if (twoWay)
						inArticulation.ApplyLinkImpulse(c.mLink, c.mPoint, c.mTangent * deltaT);
				}
			}
		}
	}

	uint activeCount = 0;
	for (const Contact &c : contacts)
		if (c.mActive)
			++activeCount;
	mLastContactCount = activeCount;
	return activeCount;
}

JPH_NAMESPACE_END
