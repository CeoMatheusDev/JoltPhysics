// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/ObjectStream/TypeDeclarations.h>
#include <Jolt/Physics/Deformable/FEMBody.h>
#include <Jolt/Physics/SDF/SignedDistanceField.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/BodyLockInterface.h>
#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/MotionProperties.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <cmath>

JPH_NAMESPACE_BEGIN

JPH_IMPLEMENT_SERIALIZABLE_NON_VIRTUAL(FEMBody::Settings)
{
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mYoungsModulus)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mPoissonRatio)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mDensity)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mGravity)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mRayleighDamping)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mNumSubsteps)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mGroundY)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mGroundFriction)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mNodeCollisionRadius)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mBodyFriction)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mBodyRestitution)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mUseBodyMaterial)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mBodyPenetrationSlop)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mBodyBaumgarte)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mBodyMaxRecoveryVelocity)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mRecoverInvertedElements)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mCorotational)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mXPBDVolumeProjection)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mXPBDVolumeComplianceScale)
	JPH_ADD_ATTRIBUTE(FEMBody::Settings, mSelfCollisionThickness)
}

JPH_IMPLEMENT_SERIALIZABLE_NON_VIRTUAL(FEMBody::Tet)
{
	for (int i = 0; i < 4; ++i)
		AddSerializableAttributeTyped<uint32>(inRTTI, offsetof(FEMBody::Tet, mIndices) + i * sizeof(uint32),
			(i == 0) ? "mIdx0" : (i == 1) ? "mIdx1" : (i == 2) ? "mIdx2" : "mIdx3");
	JPH_ADD_ATTRIBUTE(FEMBody::Tet, mDmInv)
	JPH_ADD_ATTRIBUTE(FEMBody::Tet, mVolume)
	JPH_ADD_ATTRIBUTE(FEMBody::Tet, mMu)
	JPH_ADD_ATTRIBUTE(FEMBody::Tet, mLambda)
}

JPH_IMPLEMENT_SERIALIZABLE_NON_VIRTUAL(FEMBody::Pin)
{
	JPH_ADD_ATTRIBUTE(FEMBody::Pin, mPinned)
	JPH_ADD_ATTRIBUTE(FEMBody::Pin, mTarget)
}

JPH_IMPLEMENT_SERIALIZABLE_VIRTUAL(FEMBody)
{
	JPH_ADD_BASE_CLASS(FEMBody, SerializableObject)

	JPH_ADD_ATTRIBUTE(FEMBody, mSettings)
	JPH_ADD_ATTRIBUTE(FEMBody, mPositions)
	JPH_ADD_ATTRIBUTE(FEMBody, mVelocities)
	JPH_ADD_ATTRIBUTE(FEMBody, mInvMass)
	JPH_ADD_ATTRIBUTE(FEMBody, mPins)
	JPH_ADD_ATTRIBUTE(FEMBody, mTets)
}

namespace
{
	// Build a Mat44 whose columns are the three edge vectors (upper 3x3).
	inline Mat44 sEdgeMatrix(Vec3Arg inCol0, Vec3Arg inCol1, Vec3Arg inCol2)
	{
		return Mat44(Vec4(inCol0, 0.0f), Vec4(inCol1, 0.0f), Vec4(inCol2, 0.0f), Vec4(0, 0, 0, 1));
	}

	inline void sLameParameters(float inE, float inNu, float &outMu, float &outLambda)
	{
		float nu = Clamp(inNu, -0.9f, 0.499f);
		outMu = inE / (2.0f * (1.0f + nu));
		outLambda = inE * nu / ((1.0f + nu) * (1.0f - 2.0f * nu));
	}
}

uint FEMBody::SetMesh(const Array<Vec3> &inVertices, const Array<uint32> &inTetIndices)
{
	mPositions = inVertices;
	mPrevSubstepPositions = inVertices;
	mVelocities.resize(inVertices.size(), Vec3::sZero());
	mForces.resize(inVertices.size(), Vec3::sZero());
	mInvMass.resize(inVertices.size(), 0.0f);
	mPins.resize(inVertices.size(), Pin());
	mTets.clear();
	mAdjacencyDirty = true; // self-collision adjacency rebuilt lazily

	float mu = 0.0f, lambda = 0.0f;
	sLameParameters(mSettings.mYoungsModulus, mSettings.mPoissonRatio, mu, lambda);

	uint numTets = uint(inTetIndices.size() / 4);
	Array<float> lumpedMass(inVertices.size(), 0.0f);
	for (uint t = 0; t < numTets; ++t)
	{
		uint32 i0 = inTetIndices[4 * t], i1 = inTetIndices[4 * t + 1], i2 = inTetIndices[4 * t + 2], i3 = inTetIndices[4 * t + 3];
		if (i0 >= inVertices.size() || i1 >= inVertices.size() || i2 >= inVertices.size() || i3 >= inVertices.size())
			continue;
		Vec3 x0 = inVertices[i0];
		Vec3 dm0 = inVertices[i1] - x0, dm1 = inVertices[i2] - x0, dm2 = inVertices[i3] - x0;
		Mat44 dm = sEdgeMatrix(dm0, dm1, dm2);
		float det = dm.GetDeterminant3x3();
		if (std::fabs(det) < 1e-12f)
			continue;
		Mat44 dmInv = dm.Inversed3x3();
		Tet tet;
		tet.mIndices[0] = i0; tet.mIndices[1] = i1; tet.mIndices[2] = i2; tet.mIndices[3] = i3;
		tet.mDmInv = dmInv;
		tet.mVolume = std::fabs(det) / 6.0f;
		tet.mMu = mu; tet.mLambda = lambda;
		mTets.push_back(tet);
		// Lumped mass: quarter of each tet's mass to each vertex.
		float tetMass = tet.mVolume * mSettings.mDensity;
		lumpedMass[i0] += 0.25f * tetMass;
		lumpedMass[i1] += 0.25f * tetMass;
		lumpedMass[i2] += 0.25f * tetMass;
		lumpedMass[i3] += 0.25f * tetMass;
	}
	for (uint i = 0; i < inVertices.size(); ++i)
		mInvMass[i] = lumpedMass[i] > 0.0f ? 1.0f / lumpedMass[i] : 0.0f;
	return uint(mTets.size());
}

bool FEMBody::CreateBoxGrid(Vec3Arg inMin, Vec3Arg inMax, uint inNumCellsX, uint inNumCellsY, uint inNumCellsZ)
{
	uint nx = inNumCellsX, ny = inNumCellsY, nz = inNumCellsZ;
	if (nx == 0 || ny == 0 || nz == 0)
		return false;
	Vec3 size = inMax - inMin;
	auto vidx = [nx, ny](uint x, uint y, uint z) -> uint32 { return uint32(x + (nx + 1) * (y + (ny + 1) * z)); };
	Array<Vec3> verts;
	verts.reserve((nx + 1) * (ny + 1) * (nz + 1));
	for (uint z = 0; z <= nz; ++z)
		for (uint y = 0; y <= ny; ++y)
			for (uint x = 0; x <= nx; ++x)
			{
				Vec3 p(inMin.GetX() + size.GetX() * float(x) / float(nx),
					inMin.GetY() + size.GetY() * float(y) / float(ny),
					inMin.GetZ() + size.GetZ() * float(z) / float(nz));
				verts.push_back(p);
			}
	Array<uint32> tets;
	// 6-tet decomposition of each cube around the main diagonal.
	for (uint z = 0; z < nz; ++z)
		for (uint y = 0; y < ny; ++y)
			for (uint x = 0; x < nx; ++x)
			{
				uint32 c[8];
				c[0] = vidx(x, y, z);         c[1] = vidx(x + 1, y, z);
				c[2] = vidx(x, y + 1, z);     c[3] = vidx(x + 1, y + 1, z);
				c[4] = vidx(x, y, z + 1);     c[5] = vidx(x + 1, y, z + 1);
				c[6] = vidx(x, y + 1, z + 1); c[7] = vidx(x + 1, y + 1, z + 1);
				const uint32 cubeTets[6][4] = {
					{ c[0], c[1], c[3], c[7] },
					{ c[0], c[3], c[2], c[7] },
					{ c[0], c[2], c[6], c[7] },
					{ c[0], c[6], c[4], c[7] },
					{ c[0], c[4], c[5], c[7] },
					{ c[0], c[5], c[1], c[7] },
				};
				for (auto &ct : cubeTets)
					for (int k = 0; k < 4; ++k)
						tets.push_back(ct[k]);
			}
	uint accepted = SetMesh(verts, tets);
	return accepted > 0;
}

void FEMBody::PinVertex(uint inIndex, Vec3Arg inTargetPosition)
{
	if (inIndex >= mPins.size())
		return;
	mPins[inIndex].mPinned = true;
	mPins[inIndex].mTarget = inTargetPosition;
}

void FEMBody::UnpinVertex(uint inIndex)
{
	if (inIndex < mPins.size())
		mPins[inIndex].mPinned = false;
}

void FEMBody::SetPinTarget(uint inIndex, Vec3Arg inTargetPosition)
{
	if (inIndex < mPins.size() && mPins[inIndex].mPinned)
		mPins[inIndex].mTarget = inTargetPosition;
}

void FEMBody::AddForce(uint inIndex, Vec3Arg inForce)
{
	if (inIndex < mForces.size())
		mForces[inIndex] += inForce;
}

Mat44 FEMBody::ComputeDeformationGradient(uint inTetIndex) const
{
	const Tet &tet = mTets[inTetIndex];
	Vec3 x0 = mPositions[tet.mIndices[0]];
	Vec3 ds0 = mPositions[tet.mIndices[1]] - x0;
	Vec3 ds1 = mPositions[tet.mIndices[2]] - x0;
	Vec3 ds2 = mPositions[tet.mIndices[3]] - x0;
	Mat44 ds = sEdgeMatrix(ds0, ds1, ds2);
	return ds.Multiply3x3(tet.mDmInv);
}


namespace
{
	/// Frobenius norm of the upper 3x3 part of a Mat44.
	float sFrobeniusNorm3(const Mat44 &inM)
	{
		float s = 0.0f;
		for (int c = 0; c < 3; ++c)
			s += inM.GetColumn3(c).LengthSq();
		return std::sqrt(s);
	}

	bool sFinite3x3(const Mat44 &inM)
	{
		for (int c = 0; c < 3; ++c)
		{
			Vec3 col = inM.GetColumn3(c);
			if (!std::isfinite(col.GetX()) || !std::isfinite(col.GetY()) || !std::isfinite(col.GetZ()))
				return false;
		}
		return true;
	}

	/// Polar decomposition F = R·U (R orthogonal, U symmetric positive
	/// semi-definite stretch) via Higham's scaled Newton iteration.
	/// Returns false for singular/non-finite F or non-convergence; callers
	/// fall back to the Neo-Hookean stress in that case.
	bool sPolarDecomposition(const Mat44 &inF, Mat44 &outR, Mat44 &outU)
	{
		float det = inF.GetDeterminant3x3();
		if (!std::isfinite(det) || std::fabs(det) < 1e-14f || !sFinite3x3(inF))
			return false;
		Mat44 FinvT = inF.Inversed3x3().Transposed3x3();
		if (!sFinite3x3(FinvT))
			return false;
		float nF = sFrobeniusNorm3(inF);
		float nFinvT = sFrobeniusNorm3(FinvT);
		if (!(nF > 0.0f) || !(nFinvT > 0.0f) || !std::isfinite(nF) || !std::isfinite(nFinvT))
			return false;
		// Positive scaling does not change the polar factor.
		Mat44 X = inF * (1.0f / std::sqrt(nF * nFinvT));
		for (int iter = 0; iter < 24; ++iter)
		{
			Mat44 Xt = X.Inversed3x3().Transposed3x3();
			if (!sFinite3x3(Xt))
				return false;
			Mat44 Xn = (X + Xt) * 0.5f;
			float diff = sFrobeniusNorm3(Xn - X);
			X = Xn;
			if (diff < 1e-7f)
				break;
		}
		// Validate orthogonality of the result.
		Mat44 XtX = X.Transposed3x3().Multiply3x3(X);
		if (sFrobeniusNorm3(XtX - Mat44::sIdentity()) > 1e-3f)
			return false;
		outR = X;
		Mat44 U = X.Transposed3x3().Multiply3x3(inF);
		outU = (U + U.Transposed3x3()) * 0.5f; // symmetrize (numerical hygiene)
		return sFinite3x3(outU);
	}

	/// Corotational linear-elasticity stress: P = R·(λ tr(ε) I + 2μ ε) with
	/// Biot strain ε = U − I from the polar decomposition F = R·U.
	bool sCorotationalStress(const Mat44 &inF, float inMu, float inLambda, Mat44 &outP)
	{
		Mat44 R, U;
		if (!sPolarDecomposition(inF, R, U))
			return false;
		Mat44 I = Mat44::sIdentity();
		Mat44 eps = U - I;
		float tr = eps.GetColumn3(0).GetX() + eps.GetColumn3(1).GetY() + eps.GetColumn3(2).GetZ();
		Mat44 Phat = eps * (2.0f * inMu) + I * (inLambda * tr);
		outP = R.Multiply3x3(Phat);
		return sFinite3x3(outP);
	}
}

Mat44 FEMBody::ComputeStress(uint inTetIndex) const
{
	const Tet &tet = mTets[inTetIndex];
	Mat44 F = ComputeDeformationGradient(inTetIndex);
	if (mSettings.mCorotational)
	{
		Mat44 P;
		if (sCorotationalStress(F, tet.mMu, tet.mLambda, P))
			return P;
		// Polar decomposition failed (singular F): fall through to Neo-Hookean.
	}
	float J = F.GetDeterminant3x3();
	Mat44 FinvT = F.Inversed3x3().Transposed3x3();
	// Sanitize non-finite entries (singular F): a NaN here would poison every
	// attached vertex force in one assembly. Zero columns are clamped below.
	for (int c = 0; c < 3; ++c)
	{
		Vec3 col = FinvT.GetColumn3(c);
		if (!std::isfinite(col.GetX()) || !std::isfinite(col.GetY()) || !std::isfinite(col.GetZ()))
			FinvT.SetColumn3(c, Vec3::sZero());
	}
	// Inversion safeguard: when an element is inverted or nearly degenerate (e.g. during
	// ground impact) F^{-T} explodes and explicit integration diverges. Clamp its column
	// norms and the ln(J) term - a standard practical regularisation that keeps the
	// simulation bounded while elements recover; it does not affect well-posed states (J~1).
	if (J < 0.05f)
	{
		for (int c = 0; c < 3; ++c)
		{
			Vec3 col = FinvT.GetColumn3(c);
			float len = col.Length();
			if (len > 20.0f)
			{
				Vec3 clamped = col * (20.0f / len);
				if (c == 0) FinvT.SetColumn3(0, clamped);
				else if (c == 1) FinvT.SetColumn3(1, clamped);
				else FinvT.SetColumn3(2, clamped);
			}
		}
	}
	float lnJ = J > 0.05f ? std::log(J) : std::log(0.05f);
	Mat44 I = Mat44::sIdentity();
	// P = mu (F - F^{-T}) + lambda ln(J) F^{-T}
	Mat44 P = (F - FinvT) * tet.mMu + FinvT * (tet.mLambda * lnJ);
	(void)I;
	return P;
}

Mat44 FEMBody::ComputeStrain(uint inTetIndex) const
{
	Mat44 F = ComputeDeformationGradient(inTetIndex);
	Mat44 FtF = F.Transposed3x3().Multiply3x3(F);
	Mat44 I = Mat44::sIdentity();
	return (FtF - I) * 0.5f;
}

float FEMBody::GetKineticEnergy() const
{
	float ke = 0.0f;
	for (uint i = 0; i < mPositions.size(); ++i)
	{
		if (mInvMass[i] <= 0.0f)
			continue;
		ke += 0.5f * (1.0f / mInvMass[i]) * mVelocities[i].LengthSq();
	}
	return ke;
}

float FEMBody::GetElasticEnergy() const
{
	// Neo-Hookean energy density: mu/2 (tr(F^T F) - 3) - mu ln J + lambda/2 (ln J)^2
	float energy = 0.0f;
	for (uint t = 0; t < mTets.size(); ++t)
	{
		const Tet &tet = mTets[t];
		Mat44 F = ComputeDeformationGradient(t);
		float J = F.GetDeterminant3x3();
		if (J <= 1e-12f)
			continue;
		auto col = [&](int c) -> Vec3 { return F.GetColumn3(c); };
		float trFtF = col(0).LengthSq() + col(1).LengthSq() + col(2).LengthSq();
		float lnJ = std::log(J);
		float density = 0.5f * tet.mMu * (trFtF - 3.0f) - tet.mMu * lnJ + 0.5f * tet.mLambda * lnJ * lnJ;
		energy += tet.mVolume * density;
	}
	return energy;
}

void FEMBody::AssembleForces(Array<Vec3> &outForces) const
{
	outForces.resize(mPositions.size(), Vec3::sZero());
	for (uint t = 0; t < mTets.size(); ++t)
	{
		const Tet &tet = mTets[t];
		Mat44 P = ComputeStress(t);
		// Nodal forces: f_a = -V * P * grad(phi_a), grad(phi_{1..3}) are the rows of DmInv,
		// i.e. columns of DmInv^T. f_0 = -(f_1+f_2+f_3) since the shape gradients sum to zero.
		Mat44 H = P.Multiply3x3(tet.mDmInv.Transposed3x3()) * tet.mVolume;
		Vec3 f1 = -H.GetColumn3(0), f2 = -H.GetColumn3(1), f3 = -H.GetColumn3(2);
		outForces[tet.mIndices[1]] += f1;
		outForces[tet.mIndices[2]] += f2;
		outForces[tet.mIndices[3]] += f3;
		outForces[tet.mIndices[0]] -= (f1 + f2 + f3); // sum of nodal forces must vanish (translation invariance)
	}
}

void FEMBody::Substep(float inDt)
{
	if (mPositions.empty() || mTets.empty())
		return;
	mPrevSubstepPositions = mPositions; // for inverted-element recovery
	Array<Vec3> elasticForces;
	AssembleForces(elasticForces);
	float damp = std::exp(-mSettings.mRayleighDamping * inDt);
	for (uint i = 0; i < mPositions.size(); ++i)
	{
		if (mPins[i].mPinned)
		{
			// Kinematic pin: move directly to the target. The prescribed
			// velocity (target - previous position) / dt is reported so that
			// coupling (rigid bodies, external forces on neighbours) sees the
			// true boundary velocity when a pin is driven along a trajectory;
			// for a static pin this decays to zero after the first substep.
			mVelocities[i] = inDt > 0.0f ? (mPins[i].mTarget - mPositions[i]) / inDt : Vec3::sZero();
			mPositions[i] = mPins[i].mTarget;
			continue;
		}
		if (mInvMass[i] <= 0.0f)
			continue;
		Vec3 force = elasticForces[i] + mForces[i];
		Vec3 v = mVelocities[i];
		// Gravity as body force: F = m g
		force += mSettings.mGravity / mInvMass[i];
		v += (force * mInvMass[i]) * inDt;
		v *= damp;
		// Safety velocity clamp: prevents a single bad element state from producing NaN/Inf
		// positions in one substep (does not trigger in well-posed simulations).
		float speed = v.Length();
		if (speed > 100.0f)
			v *= (100.0f / speed);
		mVelocities[i] = v;
		mPositions[i] += v * inDt;
	}
	// Collision: ground plane + optional SDF (position projection + friction).
	for (uint i = 0; i < mPositions.size(); ++i)
	{
		if (mPins[i].mPinned || mInvMass[i] <= 0.0f)
			continue;
		Vec3 p = mPositions[i];
		Vec3 v = mVelocities[i];
		if (mSettings.mGroundY > -FLT_MAX * 0.5f && p.GetY() < mSettings.mGroundY)
		{
			p.SetY(mSettings.mGroundY);
			if (v.GetY() < 0.0f)
				v.SetY(0.0f);
			Vec3 vt(v.GetX(), 0.0f, v.GetZ());
			vt *= (1.0f - mSettings.mGroundFriction);
			v.SetX(vt.GetX()); v.SetZ(vt.GetZ());
			// Contact damping: dissipates the elastic rebound jitter that explicit
			// FEM otherwise sustains at a rigid ground contact.
			v *= (1.0f - 0.5f * mSettings.mGroundFriction);
		}
		if (mSDF)
		{
			Vec3 corrected, normal;
			float depth = 0.0f;
			if (mSDF->PushOut(p, 0.0f, corrected, normal, depth))
			{
				p = corrected;
				float vn = v.Dot(normal);
				if (vn < 0.0f)
					v -= normal * vn;
			}
		}
		mPositions[i] = p;
		mVelocities[i] = v;
	}
	// Hybrid XPBD volumetric projection, then rigid-body coupling
	// (two-way impulses) and inverted-element recovery.
	ProjectVolumesXPBD(inDt);
	ResolveSelfCollisions(inDt);
	if (mPhysicsSystem)
		CollideNodesWithBodies(inDt);
	if (mSettings.mRecoverInvertedElements)
		RecoverInvertedElements();
	else
	{
		// Still count inversions for diagnostics.
		uint count = 0;
		for (uint tIdx = 0; tIdx < mTets.size(); ++tIdx)
			if (ComputeDeformationGradient(tIdx).GetDeterminant3x3() < 0.0f)
				++count;
		mLastInvertedCount += count;
	}
	// Clear external forces after consuming them in this substep (first substep only semantics:
	// forces are re-applied each substep if caller adds them per Step; clear here to avoid accumulation).
	for (auto &f : mForces)
		f = Vec3::sZero();
}

void FEMBody::EnsureBuffers()
{
	const uint32 n = uint32(mPositions.size());
	if (mForces.size() != n)
		mForces.resize(n, Vec3::sZero());
	if (mPins.size() != n)
		mPins.resize(n, Pin());
	if (mInvMass.size() != n)
		mInvMass.resize(n, 0.0f);
	if (mProjectionDelta.size() != n)
		mProjectionDelta.resize(n, Vec3::sZero());
}

void FEMBody::Step(float inDeltaTime)
{
	EnsureBuffers();
	if (inDeltaTime <= 0.0f || mTets.empty())
		return;
	mLastInvertedCount = 0;
	mLastBodyContactCount = 0;
	mLastSelfCollisionCount = 0;
	uint substeps = std::max(mSettings.mNumSubsteps, 1u);
	float h = inDeltaTime / float(substeps);
	for (uint s = 0; s < substeps; ++s)
		Substep(h);
}

uint FEMBody::GetNumInvertedElements() const
{
	uint count = 0;
	for (uint tIdx = 0; tIdx < mTets.size(); ++tIdx)
		if (ComputeDeformationGradient(tIdx).GetDeterminant3x3() <= 0.0f)
			++count;
	return count;
}

float FEMBody::GetCurrentVolume() const
{
	float total = 0.0f;
	for (const Tet &tet : mTets)
	{
		Vec3 x0 = mPositions[tet.mIndices[0]];
		Vec3 e1 = mPositions[tet.mIndices[1]] - x0;
		Vec3 e2 = mPositions[tet.mIndices[2]] - x0;
		Vec3 e3 = mPositions[tet.mIndices[3]] - x0;
		total += e1.Dot(e2.Cross(e3)) / 6.0f;
	}
	return total;
}

void FEMBody::ProjectVolumesXPBD(float inDt)
{
	if (!mSettings.mXPBDVolumeProjection || inDt <= 0.0f || mTets.empty())
		return;
	const uint n = uint(mPositions.size());
	if (mProjectionDelta.size() != n)
		mProjectionDelta.resize(n, Vec3::sZero());
	for (auto &d : mProjectionDelta)
		d = Vec3::sZero();

	const float scale = std::max(mSettings.mXPBDVolumeComplianceScale, 0.0f);
	const float invDt2 = 1.0f / (inDt * inDt);

	for (const Tet &tet : mTets)
	{
		const uint i0 = tet.mIndices[0], i1 = tet.mIndices[1], i2 = tet.mIndices[2], i3 = tet.mIndices[3];
		auto pos = [&](uint i) { return mPositions[i] + mProjectionDelta[i]; };
		Vec3 x0 = pos(i0);
		Vec3 e1 = pos(i1) - x0;
		Vec3 e2 = pos(i2) - x0;
		Vec3 e3 = pos(i3) - x0;
		float volume = e1.Dot(e2.Cross(e3)) / 6.0f;
		// Signed rest volume: sign follows the DmInv determinant (inverse of
		// the rest edge matrix), magnitude is the stored absolute volume.
		float restSign = tet.mDmInv.GetDeterminant3x3() >= 0.0f ? 1.0f : -1.0f;
		float constraint = volume - restSign * tet.mVolume;
		// Volume gradients: dV/dx1 = (e2 x e3)/6 (cyclic), x0 = -(sum).
		Vec3 g1 = e2.Cross(e3) / 6.0f;
		Vec3 g2 = e3.Cross(e1) / 6.0f;
		Vec3 g3 = e1.Cross(e2) / 6.0f;
		Vec3 g0 = -(g1 + g2 + g3);
		auto weight = [&](uint i) { return (mPins[i].mPinned || mInvMass[i] <= 0.0f) ? 0.0f : mInvMass[i]; };
		float w0 = weight(i0), w1 = weight(i1), w2 = weight(i2), w3 = weight(i3);
		float kBulk = tet.mLambda + 2.0f * tet.mMu / 3.0f;
		float alpha = (kBulk > 0.0f) ? scale * tet.mVolume / kBulk : 0.0f;
		float denom = w0 * g0.LengthSq() + w1 * g1.LengthSq() + w2 * g2.LengthSq() + w3 * g3.LengthSq() + alpha * invDt2;
		if (!(denom > 1e-20f) || !std::isfinite(denom))
			continue;
		float dLambda = -constraint / denom;
		mProjectionDelta[i0] += g0 * (w0 * dLambda);
		mProjectionDelta[i1] += g1 * (w1 * dLambda);
		mProjectionDelta[i2] += g2 * (w2 * dLambda);
		mProjectionDelta[i3] += g3 * (w3 * dLambda);
	}

	// Apply corrections and make velocities consistent (v += dx/dt).
	for (uint i = 0; i < n; ++i)
	{
		if (mPins[i].mPinned || mInvMass[i] <= 0.0f)
			continue;
		Vec3 d = mProjectionDelta[i];
		mPositions[i] += d;
		mVelocities[i] += d / inDt;
	}
}

void FEMBody::RebuildAdjacency()
{
	mAdjacentPairs.clear();
	mAdjacentPairs.reserve(mTets.size() * 6);
	for (const Tet &tet : mTets)
		for (int a = 0; a < 4; ++a)
			for (int b = a + 1; b < 4; ++b)
			{
				uint32 lo = std::min(tet.mIndices[a], tet.mIndices[b]);
				uint32 hi = std::max(tet.mIndices[a], tet.mIndices[b]);
				mAdjacentPairs.push_back((uint64(lo) << 32) | uint64(hi));
			}
	std::sort(mAdjacentPairs.begin(), mAdjacentPairs.end());
	mAdjacentPairs.erase(std::unique(mAdjacentPairs.begin(), mAdjacentPairs.end()), mAdjacentPairs.end());
	mAdjacencyDirty = false;
}

bool FEMBody::AreAdjacent(uint inA, uint inB) const
{
	uint32 lo = std::min(inA, inB);
	uint32 hi = std::max(inA, inB);
	uint64 key = (uint64(lo) << 32) | uint64(hi);
	return std::binary_search(mAdjacentPairs.begin(), mAdjacentPairs.end(), key);
}

void FEMBody::ResolveSelfCollisions(float inDt)
{
	const float thickness = mSettings.mSelfCollisionThickness;
	const uint n = uint(mPositions.size());
	if (!(thickness > 0.0f) || inDt <= 0.0f || n == 0 || mTets.empty())
		return;
	if (mAdjacencyDirty)
		RebuildAdjacency();
	if (mProjectionDelta.size() != n)
		mProjectionDelta.resize(n, Vec3::sZero());
	for (auto &d : mProjectionDelta)
		d = Vec3::sZero();

	// Grid over the current positions (SoA scratch for SpatialHashGrid).
	mGridPosX.resize(n);
	mGridPosY.resize(n);
	mGridPosZ.resize(n);
	for (uint i = 0; i < n; ++i)
	{
		mGridPosX[i] = mPositions[i].GetX();
		mGridPosY[i] = mPositions[i].GetY();
		mGridPosZ[i] = mPositions[i].GetZ();
	}
	mSelfGrid.Build(mGridPosX, mGridPosY, mGridPosZ, thickness);

	uint pairCount = 0;
	for (uint i = 0; i < n; ++i)
	{
		const float wi = (mPins[i].mPinned || mInvMass[i] <= 0.0f) ? 0.0f : mInvMass[i];
		if (wi <= 0.0f)
			continue;
		Vec3 pi(mGridPosX[i], mGridPosY[i], mGridPosZ[i]);
		mSelfGrid.ForEachNeighbor(i, pi, thickness, [&](uint j, Vec3Arg inPj, float inDistSq) {
			if (j <= i || AreAdjacent(i, j))
				return;
			const float wj = (mPins[j].mPinned || mInvMass[j] <= 0.0f) ? 0.0f : mInvMass[j];
			const float wSum = wi + wj;
			if (wSum <= 0.0f)
				return;
			float dist = std::sqrt(inDistSq);
			Vec3 delta = pi - inPj;
			Vec3 normal = dist > 1e-9f ? delta / dist : Vec3::sAxisX();
			float penetration = thickness - dist;
			if (penetration <= 0.0f)
				return;
			float corr = penetration / wSum;
			mProjectionDelta[i] += normal * (corr * wi);
			mProjectionDelta[j] -= normal * (corr * wj);
			++pairCount;
		});
	}

	for (uint i = 0; i < n; ++i)
	{
		if (mPins[i].mPinned || mInvMass[i] <= 0.0f)
			continue;
		Vec3 d = mProjectionDelta[i];
		mPositions[i] += d;
		mVelocities[i] += d / inDt;
	}
	mLastSelfCollisionCount += pairCount;
}

void FEMBody::RecoverInvertedElements()
{
	Array<uint8> bad(mPositions.size(), uint8(0));
	uint count = 0;
	for (uint tIdx = 0; tIdx < mTets.size(); ++tIdx)
	{
		if (ComputeDeformationGradient(tIdx).GetDeterminant3x3() < 0.0f)
		{
			++count;
			const Tet &tet = mTets[tIdx];
			for (int k = 0; k < 4; ++k)
				bad[tet.mIndices[k]] = uint8(1);
		}
	}
	mLastInvertedCount += count;
	if (count == 0)
		return;
	// Restore vertices of inverted elements to their previous-substep positions
	// and damp their velocities. Shared vertices are restored once (flagged).
	for (uint i = 0; i < mPositions.size(); ++i)
	{
		if (!bad[i] || mPins[i].mPinned || mInvMass[i] <= 0.0f)
			continue;
		mPositions[i] = mPrevSubstepPositions[i];
		mVelocities[i] *= 0.25f;
	}
}

void FEMBody::CollideNodesWithBodies(float inDt)
{
	if (!mPhysicsSystem)
		return;
	if (!mQuerySphere)
		mQuerySphere = new SphereShape(1.0f);
	mBodyAccums.clear();

	const NarrowPhaseQuery &query = mPhysicsSystem->GetNarrowPhaseQuery();
	const BodyLockInterface &lockInterface = mPhysicsSystem->GetBodyLockInterface();
	BodyInterface &bodyInterface = mPhysicsSystem->GetBodyInterface();
	const BroadPhaseLayerFilter defaultBPFilter;
	const ObjectLayerFilter defaultObjectFilter;
	const BodyFilter defaultBodyFilter;
	const ShapeFilter defaultShapeFilter;
	const BroadPhaseLayerFilter &bpFilter = mBroadPhaseLayerFilter ? *mBroadPhaseLayerFilter : defaultBPFilter;
	const ObjectLayerFilter &objectFilter = mObjectLayerFilter ? *mObjectLayerFilter : defaultObjectFilter;
	const BodyFilter &bodyFilter = mBodyFilter ? *mBodyFilter : defaultBodyFilter;
	const ShapeFilter &shapeFilter = mShapeFilter ? *mShapeFilter : defaultShapeFilter;

	CollideShapeSettings collideSettings;
	collideSettings.mMaxSeparationDistance = 0.0f;
	collideSettings.mCollectFacesMode = ECollectFacesMode::CollectFaces;

	float radius = std::max(mSettings.mNodeCollisionRadius, 1e-4f);
	Vec3 scale = Vec3::sReplicate(radius);
	AllHitCollisionCollector<CollideShapeCollector> collector;

	auto findOrAddBody = [&](const BodyID &inBodyID) -> int {
		for (uint i = 0; i < mBodyAccums.size(); ++i)
			if (mBodyAccums[i].mBodyID == inBodyID)
				return int(i);
		BodyAccum accum;
		accum.mBodyID = inBodyID;
		{
			BodyLockRead lock(lockInterface, inBodyID);
			const Body *body = &lock.GetBody();
			if (!body || body->IsSensor())
				return -1; // sensors are ignored by the coupler
			accum.mIsDynamic = body->GetMotionType() == EMotionType::Dynamic;
			accum.mRotation = body->GetRotation();
			accum.mCenterOfMass = Vec3(body->GetCenterOfMassPosition());
			accum.mFriction = body->GetFriction();
			accum.mRestitution = body->GetRestitution();
			const MotionProperties *mp = body->GetMotionPropertiesUnchecked();
			if (mp && body->GetMotionType() != EMotionType::Static)
			{
				accum.mLinearVelocity = mp->GetLinearVelocity();
				accum.mAngularVelocity = mp->GetAngularVelocity();
				accum.mInvMass = accum.mIsDynamic ? mp->GetInverseMassUnchecked() : 0.0f;
			}
		}
		mBodyAccums.push_back(accum);
		return int(mBodyAccums.size() - 1);
	};

	for (uint i = 0; i < mPositions.size(); ++i)
	{
		if (mPins[i].mPinned || mInvMass[i] <= 0.0f)
			continue;
		Vec3 nodeVel = mVelocities[i];
		collector.Reset();
		query.CollideShape(mQuerySphere, scale, RMat44::sTranslation(RVec3(mPositions[i])), collideSettings, RVec3::sZero(), collector, bpFilter, objectFilter, bodyFilter, shapeFilter);
		for (const CollideShapeResult &hit : collector.mHits)
		{
			if (hit.mPenetrationDepth <= 0.0f)
				continue;
			// Penetration axis is not guaranteed normalized by all handlers.
			Vec3 axis = hit.mPenetrationAxis;
			float axisLength = axis.Length();
			if (axisLength < 1e-8f)
				continue;
			Vec3 normal = -axis / axisLength; // from body toward the node
			int bodyIndex = findOrAddBody(hit.mBodyID2);
			if (bodyIndex < 0)
				continue;
			BodyAccum &accum = mBodyAccums[uint(bodyIndex)];
			Vec3 r = hit.mContactPointOn2 - accum.mCenterOfMass;
			Vec3 bodyPointVel = accum.mLinearVelocity + accum.mAngularVelocity.Cross(r);
			Vec3 relVel = nodeVel - bodyPointVel;
			float invMn = mInvMass[i];

			float friction = mSettings.mUseBodyMaterial ? std::sqrt(std::max(0.0f, mSettings.mBodyFriction * accum.mFriction)) : mSettings.mBodyFriction;
			float restitution = mSettings.mUseBodyMaterial ? std::max(mSettings.mBodyRestitution, accum.mRestitution) : mSettings.mBodyRestitution;

			Vec3 arbitrary = std::fabs(normal.GetY()) < 0.9f ? Vec3::sAxisY() : Vec3::sAxisX();
			Vec3 tangent1 = (arbitrary - normal * arbitrary.Dot(normal)).NormalizedOr(Vec3::sAxisX());
			Vec3 tangent2 = normal.Cross(tangent1);

			auto effectiveMass = [&](Vec3Arg inDir) -> float {
				float k = invMn + accum.mInvMass;
				if (accum.mIsDynamic)
				{
					BodyLockRead lock(lockInterface, accum.mBodyID);
					const Body *body = &lock.GetBody();
					const MotionProperties *mp = body ? body->GetMotionPropertiesUnchecked() : nullptr;
					if (mp)
					{
						Vec3 ang = mp->MultiplyWorldSpaceInverseInertiaByVector(accum.mRotation, r.Cross(inDir));
						k += inDir.Dot(ang.Cross(r));
					}
				}
				return std::max(k, 1e-12f);
			};

			float bias = mSettings.mBodyBaumgarte * std::max(0.0f, hit.mPenetrationDepth - mSettings.mBodyPenetrationSlop) / std::max(inDt, 1e-6f);
			if (mSettings.mBodyMaxRecoveryVelocity >= 0.0f)
				bias = std::min(bias, mSettings.mBodyMaxRecoveryVelocity);
			float vn = relVel.Dot(normal);
			float target = bias;
			if (vn < -1.0f)
				target = std::max(target, -restitution * vn);

			Vec3 impulse = Vec3::sZero();
			float dLambdaN = -(vn - target) / effectiveMass(normal);
			if (dLambdaN > 0.0f)
			{
				impulse += normal * dLambdaN;
				float maxFriction = friction * dLambdaN;
				if (maxFriction > 0.0f)
				{
					float dLambdaT1 = Clamp(-relVel.Dot(tangent1) / effectiveMass(tangent1), -maxFriction, maxFriction);
					float dLambdaT2 = Clamp(-relVel.Dot(tangent2) / effectiveMass(tangent2), -maxFriction, maxFriction);
					impulse += tangent1 * dLambdaT1 + tangent2 * dLambdaT2;
				}
			}
			nodeVel += impulse * invMn;
			accum.mImpulse -= impulse;
			accum.mAngularImpulse -= r.Cross(impulse);
			++mLastBodyContactCount;

			// Positional projection (weighted by inverse masses).
			float weight = invMn / (invMn + accum.mInvMass);
			float corr = std::max(0.0f, hit.mPenetrationDepth - mSettings.mBodyPenetrationSlop) * 0.5f * weight;
			mPositions[i] += normal * corr;
		}
		mVelocities[i] = nodeVel;
	}

	for (const BodyAccum &accum : mBodyAccums)
	{
		if (!accum.mIsDynamic)
			continue;
		if (accum.mImpulse != Vec3::sZero())
			bodyInterface.AddImpulse(accum.mBodyID, accum.mImpulse);
		if (accum.mAngularImpulse != Vec3::sZero())
			bodyInterface.AddAngularImpulse(accum.mBodyID, accum.mAngularImpulse);
	}
}


JPH_NAMESPACE_END
