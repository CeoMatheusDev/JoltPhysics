// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/Core/JobSystem.h>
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
	mWarmRotValid.clear(); // tet indices remapped: warm rotations no longer aligned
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
	// Scalar column-major 3x3 helpers (Phase 4.2 optimisation). The
	// corotational polar iteration and the Neo-Hookean inverse-transpose
	// previously went through Mat44::Inversed3x3 (which recomputes the
	// determinant that callers also need) plus Vec3 column copies per
	// check. These helpers work on flat float[9] (column-major:
	// index = col*3+row) and compute det/inverse-transpose in one pass.
	// Math is identical; only the evaluation order of float ops differs
	// from the SIMD Mat44 path at rounding level.

	inline float sDet3(const float *m)
	{
		return m[0] * (m[4] * m[8] - m[5] * m[7])
		     - m[3] * (m[1] * m[8] - m[2] * m[7])
		     + m[6] * (m[1] * m[5] - m[2] * m[4]);
	}

	inline void sInvTranspose3(const float *m, float det, float *outInvT)
	{
		const float invDet = 1.0f / det;
		float inv[9];
		inv[0] = (m[4] * m[8] - m[5] * m[7]) * invDet;
		inv[1] = (m[2] * m[7] - m[1] * m[8]) * invDet;
		inv[2] = (m[1] * m[5] - m[2] * m[4]) * invDet;
		inv[3] = (m[5] * m[6] - m[3] * m[8]) * invDet;
		inv[4] = (m[0] * m[8] - m[2] * m[6]) * invDet;
		inv[5] = (m[2] * m[3] - m[0] * m[5]) * invDet;
		inv[6] = (m[3] * m[7] - m[4] * m[6]) * invDet;
		inv[7] = (m[1] * m[6] - m[0] * m[7]) * invDet;
		inv[8] = (m[0] * m[4] - m[1] * m[3]) * invDet;
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 3; ++c)
				outInvT[r + 3 * c] = inv[c + 3 * r];
	}

	inline bool sFinite9(const float *m)
	{
		for (int i = 0; i < 9; ++i)
			if (!std::isfinite(m[i]))
				return false;
		return true;
	}

	inline float sFrob3(const float *m)
	{
		float s = 0.0f;
		for (int i = 0; i < 9; ++i)
			s += m[i] * m[i];
		return std::sqrt(s);
	}

	inline void sMul3(const float *a, const float *b, float *out)
	{
		for (int col = 0; col < 3; ++col)
			for (int row = 0; row < 3; ++row)
			{
				float s = 0.0f;
				for (int k = 0; k < 3; ++k)
					s += a[row + 3 * k] * b[k + 3 * col];
				out[row + 3 * col] = s;
			}
	}

	inline void sMat44To9(const Mat44 &inM, float *out)
	{
		for (int c = 0; c < 3; ++c)
		{
			Vec3 col = inM.GetColumn3(c);
			out[3 * c + 0] = col.GetX();
			out[3 * c + 1] = col.GetY();
			out[3 * c + 2] = col.GetZ();
		}
	}

	inline Mat44 s9ToMat44(const float *m)
	{
		return Mat44(Vec4(m[0], m[1], m[2], 0.0f), Vec4(m[3], m[4], m[5], 0.0f), Vec4(m[6], m[7], m[8], 0.0f), Vec4(0.0f, 0.0f, 0.0f, 1.0f));
	}

	/// Polar decomposition F = R·U (R orthogonal, U symmetric stretch) via
	/// Higham's scaled Newton iteration. Returns false for singular/
	/// non-finite F or non-convergence (callers fall back to Neo-Hookean).
	bool sPolarDecomposition(const Mat44 &inF, const float *inWarmR, Mat44 &outR, Mat44 &outU, uint64 *ioIterationCount)
	{
		float F[9];
		sMat44To9(inF, F);
		if (!sFinite9(F))
			return false;
		const float det = sDet3(F);
		if (!std::isfinite(det) || std::fabs(det) < 1e-14f)
			return false;
		float FinvT[9];
		sInvTranspose3(F, det, FinvT);
		if (!sFinite9(FinvT))
			return false;
		const float nF = sFrob3(F);
		const float nFinvT = sFrob3(FinvT);
		if (!(nF > 0.0f) || !(nFinvT > 0.0f) || !std::isfinite(nF) || !std::isfinite(nFinvT))
			return false;
		// Seed X0 for the scaled Newton iteration. Any seed of the form
		// gamma * F * S with S symmetric positive-definite has polar
		// factor exactly R(F) (right-multiplication by an SPD matrix does
		// not change the polar factor), and the iteration limit depends
		// only on the seed's singular vectors - but the iteration *count*
		// depends on its singular values. Cold start (S = I) carries F's
		// full singular-value spread. Warm start (Phase 5.1) uses the
		// previous tet rotation R_prev: S = sym(R_prev^T F)^-1 whitens the
		// seed towards orthogonality (S ~ U^-1 when R_prev ~ R(F)), so the
		// iteration typically converges in 1-3 steps. A poor R_prev only
		// costs iterations, never correctness: the limit is R(F) for any
		// SPD S, the same orthogonality validation applies, and a
		// non-SPD estimate falls back to the cold seed.
		float X[9];
		bool seeded = false;
		if (inWarmR != nullptr)
		{
			// G = R_prev^T F, S_hat = sym(G)
			float Rt[9], G[9], Shat[9];
			for (int r = 0; r < 3; ++r)
				for (int c = 0; c < 3; ++c)
					Rt[r + 3 * c] = inWarmR[c + 3 * r];
			sMul3(Rt, F, G);
			if (sFinite9(G))
			{
				for (int r = 0; r < 3; ++r)
					for (int c = 0; c < 3; ++c)
						Shat[r + 3 * c] = 0.5f * (G[r + 3 * c] + G[c + 3 * r]);
				const float detS = sDet3(Shat);
				// Sylvester criterion for symmetric positive-definiteness.
				if (std::isfinite(detS) && Shat[0] > 0.0f
					&& Shat[0] * Shat[4] - Shat[3] * Shat[3] > 0.0f && detS > 0.0f)
				{
					float SinvT[9], Sinv[9], Xraw[9];
					sInvTranspose3(Shat, detS, SinvT);
					for (int r = 0; r < 3; ++r)
						for (int c = 0; c < 3; ++c)
							Sinv[r + 3 * c] = SinvT[c + 3 * r];
					sMul3(F, Sinv, Xraw);
					if (sFinite9(Xraw))
					{
						// Use the seed unscaled when it is already
						// near-orthogonal: the Frobenius-optimal gamma
						// would rescale an (almost) orthogonal seed away
						// from the solution (sigma = 1 -> gamma = 1/3 ->
						// reconverge from scratch), destroying the warm
						// start. ||X^T X - I||_F < 1 bounds singular
						// values to roughly [0.4, 1.6], where plain Newton
						// converges quadratically in 2-3 iterations.
						float Xt9[9], XtX[9];
						for (int r = 0; r < 3; ++r)
							for (int c = 0; c < 3; ++c)
								Xt9[r + 3 * c] = Xraw[c + 3 * r];
						sMul3(Xt9, Xraw, XtX);
						float orthoErrSq = 0.0f;
						for (int i = 0; i < 9; ++i)
						{
							const float expect = (i == 0 || i == 4 || i == 8) ? 1.0f : 0.0f;
							const float d = XtX[i] - expect;
							orthoErrSq += d * d;
						}
						if (orthoErrSq < 1.0f)
						{
							for (int i = 0; i < 9; ++i)
								X[i] = Xraw[i];
							seeded = true;
						}
					}
				}
			}
		}
		if (!seeded)
		{
			// Positive scaling does not change the polar factor.
			const float scale = 1.0f / std::sqrt(nF * nFinvT);
			for (int i = 0; i < 9; ++i)
				X[i] = F[i] * scale;
		}
		for (int iter = 0; iter < 24; ++iter)
		{
			if (ioIterationCount != nullptr)
				++(*ioIterationCount);
			const float detX = sDet3(X);
			if (detX == 0.0f || !std::isfinite(detX))
				return false;
			float Xt[9];
			sInvTranspose3(X, detX, Xt);
			if (!sFinite9(Xt))
				return false;
			float diffSq = 0.0f;
			for (int i = 0; i < 9; ++i)
			{
				const float nv = 0.5f * (X[i] + Xt[i]);
				const float d = nv - X[i];
				diffSq += d * d;
				X[i] = nv;
			}
			if (std::sqrt(diffSq) < 1e-6f)
				break;
		}
		// Validate orthogonality of the result (X^T X ~ I).
		float Xt2[9], XtX[9];
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 3; ++c)
				Xt2[r + 3 * c] = X[c + 3 * r];
		sMul3(Xt2, X, XtX);
		float orthoErrSq = 0.0f;
		for (int i = 0; i < 9; ++i)
		{
			const float expect = (i == 0 || i == 4 || i == 8) ? 1.0f : 0.0f;
			const float d = XtX[i] - expect;
			orthoErrSq += d * d;
		}
		if (std::sqrt(orthoErrSq) > 1e-3f)
			return false;
		outR = s9ToMat44(X);
		// U = R^T F, symmetrized.
		float U[9];
		sMul3(Xt2, F, U);
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 3; ++c)
			{
				const float sym = 0.5f * (U[r + 3 * c] + U[c + 3 * r]);
				U[r + 3 * c] = sym;
			}
		if (!sFinite9(U))
			return false;
		outU = s9ToMat44(U);
		return true;
	}

	/// Corotational linear-elasticity stress: P = R·(λ tr(ε) I + 2μ ε) with
	/// Biot strain ε = U − I from the polar decomposition F = R·U.
	bool sCorotationalStress(const Mat44 &inF, float inMu, float inLambda, const float *inWarmR, Mat44 &outP, Mat44 *outR, uint64 *ioIterationCount)
	{
		Mat44 R, U;
		if (!sPolarDecomposition(inF, inWarmR, R, U, ioIterationCount))
			return false;
		Mat44 I = Mat44::sIdentity();
		Mat44 eps = U - I;
		float tr = eps.GetColumn3(0).GetX() + eps.GetColumn3(1).GetY() + eps.GetColumn3(2).GetZ();
		Mat44 Phat = eps * (2.0f * inMu) + I * (inLambda * tr);
		outP = R.Multiply3x3(Phat);
		if (outR != nullptr)
			*outR = R;
		return true;
	}
}

void FEMBody::EnsureWarmRotCache() const
{
	const uint32 numTets = uint32(mTets.size());
	if (uint32(mWarmRotValid.size()) != numTets)
	{
		mWarmRot.resize(size_t(numTets) * 9, 0.0f);
		mWarmRotValid.resize(numTets, uint8(0));
	}
}

Mat44 FEMBody::ComputeStress(uint inTetIndex) const
{
	const Tet &tet = mTets[inTetIndex];
	Mat44 F = ComputeDeformationGradient(inTetIndex);
	if (mSettings.mCorotational)
	{
		Mat44 P;
			EnsureWarmRotCache();
		const bool hasWarm = inTetIndex < mWarmRotValid.size() && mWarmRotValid[inTetIndex] != 0;
		Mat44 warmRMat;
		if (sCorotationalStress(F, tet.mMu, tet.mLambda, hasWarm ? &mWarmRot[inTetIndex * 9] : nullptr, P, &warmRMat, &mPolarIterationCount))
		{
			sMat44To9(warmRMat, &mWarmRot[inTetIndex * 9]);
			mWarmRotValid[inTetIndex] = 1;
			return P;
		}
		if (inTetIndex < mWarmRotValid.size())
			mWarmRotValid[inTetIndex] = 0; // stale seed after failure: cold next time
		// Polar decomposition failed (singular F): fall through to Neo-Hookean.
	}
	float f[9];
	sMat44To9(F, f);
	const float J = sDet3(f);
	float finvT[9];
	if (std::isfinite(J) && std::fabs(J) > 1e-20f)
		sInvTranspose3(f, J, finvT);
	else
		for (int i = 0; i < 9; ++i)
			finvT[i] = 0.0f;
	// Sanitize non-finite entries (singular F): a NaN here would poison every
	// attached vertex force in one assembly. Zero columns are clamped below.
	for (int c = 0; c < 3; ++c)
	{
		if (!std::isfinite(finvT[0 + 3 * c]) || !std::isfinite(finvT[1 + 3 * c]) || !std::isfinite(finvT[2 + 3 * c]))
		{
			finvT[0 + 3 * c] = 0.0f;
			finvT[1 + 3 * c] = 0.0f;
			finvT[2 + 3 * c] = 0.0f;
		}
	}
	// Inversion safeguard: when an element is inverted or nearly degenerate (e.g. during
	// ground impact) F^{-T} explodes and explicit integration diverges. Clamp its column
	// norms and the ln(J) term - a standard practical regularisation that keeps the
	// simulation bounded while elements recover; it does not affect well-posed states (J~1).
	if (J < 0.05f)
	{
		for (int c = 0; c < 3; ++c)
		{
			const float len = std::sqrt(finvT[0 + 3 * c] * finvT[0 + 3 * c] + finvT[1 + 3 * c] * finvT[1 + 3 * c] + finvT[2 + 3 * c] * finvT[2 + 3 * c]);
			if (len > 20.0f)
			{
				const float s = 20.0f / len;
				finvT[0 + 3 * c] *= s;
				finvT[1 + 3 * c] *= s;
				finvT[2 + 3 * c] *= s;
			}
		}
	}
	const float lnJ = J > 0.05f ? std::log(J) : std::log(0.05f);
	const float lambdaLnJ = tet.mLambda * lnJ;
	float p[9];
	for (int i = 0; i < 9; ++i)
		p[i] = (f[i] - finvT[i]) * tet.mMu + finvT[i] * lambdaLnJ;
	return s9ToMat44(p);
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

void FEMBody::AssembleForces(Array<Vec3> &outForces, JobSystem *inJobSystem)
{
	const uint numVerts = uint(mPositions.size());
	const uint numTets = uint(mTets.size());
	outForces.resize(numVerts);
	std::fill(outForces.begin(), outForces.end(), Vec3::sZero());

	auto assembleRange = [&](uint begin, uint end, Array<Vec3> &target) {
		for (uint t = begin; t < end; ++t)
		{
			const Tet &tet = mTets[t];
			Mat44 P = ComputeStress(t);
			// Nodal forces: f_a = -V * P * grad(phi_a), grad(phi_{1..3}) are the rows of DmInv,
			// i.e. columns of DmInv^T. f_0 = -(f_1+f_2+f_3) since the shape gradients sum to zero.
			Mat44 H = P.Multiply3x3(tet.mDmInv.Transposed3x3()) * tet.mVolume;
			Vec3 f1 = -H.GetColumn3(0), f2 = -H.GetColumn3(1), f3 = -H.GetColumn3(2);
			target[tet.mIndices[1]] += f1;
			target[tet.mIndices[2]] += f2;
			target[tet.mIndices[3]] += f3;
			target[tet.mIndices[0]] -= (f1 + f2 + f3); // sum of nodal forces must vanish (translation invariance)
		}
	};

	// Work-estimate gate: corotational stress costs ~5x Neo-Hookean per
	// element, so dispatch overhead is only amortised above ~8192
	// weighted elements (measured: 6000-tet NH assembly is faster
	// sequential, 6000-tet corotational is 1.5x faster parallel).
	const uint workEstimate = numTets * (mSettings.mCorotational ? 5u : 1u);
	const uint numJobs = (inJobSystem && workEstimate >= 8192) ? std::min<uint>(uint(inJobSystem->GetMaxConcurrency()), 32) : 1;
	if (numJobs <= 1)
	{
		assembleRange(0, numTets, outForces);
		return;
	}
	// Parallel: contiguous tet chunks accumulate into per-chunk buffers
	// (race-free), then reduced in chunk order. Deterministic for a fixed
	// job count; differs from sequential summation only at rounding level.
	if (mAssemblyBuffers.size() != numJobs)
		mAssemblyBuffers.resize(numJobs);
	for (Array<Vec3> &buf : mAssemblyBuffers)
	{
		buf.resize(numVerts);
		std::fill(buf.begin(), buf.end(), Vec3::sZero());
	}
	const uint chunk = (numTets + numJobs - 1) / numJobs;
	JobSystem::Barrier *barrier = inJobSystem->CreateBarrier();
	Array<JobSystem::JobHandle> jobs;
	for (uint j = 0; j < numJobs; ++j)
	{
		const uint begin = j * chunk;
		const uint end = std::min(begin + chunk, numTets);
		if (begin >= end)
			continue;
		jobs.push_back(inJobSystem->CreateJob("FEM_Assemble", Color::sOrange, [&, begin, end, j]() { assembleRange(begin, end, mAssemblyBuffers[j]); }, 0));
	}
	for (auto &h : jobs)
		barrier->AddJob(h);
	inJobSystem->WaitForJobs(barrier);
	inJobSystem->DestroyBarrier(barrier);
	for (uint j = 0; j < numJobs; ++j)
		for (uint i = 0; i < numVerts; ++i)
			outForces[i] += mAssemblyBuffers[j][i];
}

void FEMBody::ApplyGroundAndSDFCollisions()
{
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
}

void FEMBody::Substep(float inDt, JobSystem *inJobSystem)
{
	if (mPositions.empty() || mTets.empty())
		return;
	mPrevSubstepPositions = mPositions; // for inverted-element recovery
	AssembleForces(mElasticForcesScratch, inJobSystem);
	Array<Vec3> &elasticForces = mElasticForcesScratch;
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
	ApplyGroundAndSDFCollisions();
	// Hybrid XPBD volumetric projection, then rigid-body coupling
	// (two-way impulses) and inverted-element recovery.
	ProjectVolumesXPBD(inDt);
	ResolveSelfCollisions(inDt);
	// Re-project ground/SDF after XPBD + self-collision moved positions:
	// XPBD volume projection alone can pull vertices back inside the
	// ground/SDF (its rest-volume manifold includes penetrating states
	// when a mesh spawns overlapping), which would defeat the collision
	// constraint at the end of the substep.
	ApplyGroundAndSDFCollisions();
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
	// Final ground/SDF projection: inversion recovery restores
	// previous-substep positions, which re-penetrates colliders when a
	// mesh spawns overlapping (recovered vertices return inside). The
	// collision constraint is hard, so it is enforced last.
	ApplyGroundAndSDFCollisions();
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

void FEMBody::Step(float inDeltaTime, JobSystem *inJobSystem)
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
		Substep(h, inJobSystem);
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
	mSelfCheckedPositions.clear(); // topology changed: force a full pass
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

	// Phase 4.3 zero-contact optimisation: a pair can only newly reach
	// penetration if an endpoint moved. If every vertex is still within
	// slack = thickness/16 of its position at the last full pass, any
	// pair's distance changed by < 2*slack = thickness/8, so missed
	// penetration is bounded by thickness/8 and is corrected at the next
	// triggered pass (sustained contact keeps vertices moving, so passes
	// stay frequent exactly when contacts are active). This skips the
	// 27-cell neighbourhood probing on the many substeps where a settled
	// or rigidly-moving body has no new contacts.
	const float slack = thickness * (1.0f / 16.0f);
	bool needResolve = true;
	if (mSelfCheckedPositions.size() == n && mSelfCheckedThickness == thickness)
	{
		const float slackSq = slack * slack;
		needResolve = false;
		for (uint i = 0; i < n; ++i)
			if ((mPositions[i] - mSelfCheckedPositions[i]).LengthSq() > slackSq)
			{
				needResolve = true;
				break;
			}
	}
	if (!needResolve)
		return;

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
	mSelfCheckedPositions = mPositions;
	mSelfCheckedThickness = thickness;
	++mSelfCollisionResolutionCount;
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
