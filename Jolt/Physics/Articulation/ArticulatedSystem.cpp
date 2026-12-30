// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Articulation/ArticulatedSystem.h>
#include <cmath>
#include <algorithm>

JPH_NAMESPACE_BEGIN

namespace
{
	inline Mat44 sRotMat(Vec3Arg inAxis, float inAngle)
	{
		return Mat44::sRotation(inAxis, inAngle);
	}
	inline Vec3 sApplyMat(Vec3Arg inMatCol0, Vec3Arg inMatCol1, Vec3Arg inMatCol2, Vec3Arg inV)
	{
		return inMatCol0 * inV.GetX() + inMatCol1 * inV.GetY() + inMatCol2 * inV.GetZ();
	}
	// Multiply 3x3 part of A * B (both Mat44 rotation-like)
	inline Mat44 sMul3(Mat44Arg inA, Mat44Arg inB)
	{
		return inA.Multiply3x3(inB);
	}
	inline Vec3 sInertiaTimes(const ArticulatedLink &inLink, Mat44Arg inR, Vec3Arg inW)
	{
		// I_world * w = R * (I_diag . (R^T w))
		Vec3 local = inR.Multiply3x3Transposed(inW);
		Vec3 scaled(inLink.mInertiaDiagonal.GetX() * local.GetX(),
			inLink.mInertiaDiagonal.GetY() * local.GetY(),
			inLink.mInertiaDiagonal.GetZ() * local.GetZ());
		return inR.Multiply3x3(scaled);
	}
	// Solve A x = b (dense, Gaussian elimination with partial pivoting). A is n x n row-major, destroyed.
	bool sSolveLinear(Array<float> &ioA, Array<float> &ioB, uint inN)
	{
		for (uint col = 0; col < inN; ++col)
		{
			uint pivot = col;
			float best = std::fabs(ioA[col * inN + col]);
			for (uint row = col + 1; row < inN; ++row)
			{
				float v = std::fabs(ioA[row * inN + col]);
				if (v > best) { best = v; pivot = row; }
			}
			if (best < 1e-12f)
				return false;
			if (pivot != col)
			{
				for (uint j = 0; j < inN; ++j)
					std::swap(ioA[col * inN + j], ioA[pivot * inN + j]);
				std::swap(ioB[col], ioB[pivot]);
			}
			float invPivot = 1.0f / ioA[col * inN + col];
			for (uint row = col + 1; row < inN; ++row)
			{
				float factor = ioA[row * inN + col] * invPivot;
				if (factor == 0.0f)
					continue;
				for (uint j = col; j < inN; ++j)
					ioA[row * inN + j] -= factor * ioA[col * inN + j];
				ioB[row] -= factor * ioB[col];
			}
		}
		for (uint k = inN; k-- > 0;)
		{
			float sum = ioB[k];
			for (uint j = k + 1; j < inN; ++j)
				sum -= ioA[k * inN + j] * ioB[j];
			float diag = ioA[k * inN + k];
			ioB[k] = std::fabs(diag) > 1e-20f ? sum / diag : 0.0f;
		}
		return true;
	}
}

uint ArticulatedSystem::AddLink(const ArticulatedLink &inLink)
{
	uint idx = uint(mLinks.size());
	mLinks.push_back(inLink);
	LinkState state;
	mStates.push_back(state);
	if (inLink.mParent < 0)
	{
		mLinkDOFStart.push_back(-1);
		mNumLinks = uint(mLinks.size());
		return idx;
	}
	JPH_ASSERT(inLink.mParent < int(idx), "Parent must be added before child");
	uint dofCount = 0;
	if (inLink.mJointType == EArticulationJointType::Revolute || inLink.mJointType == EArticulationJointType::Prismatic)
		dofCount = 1;
	else if (inLink.mJointType == EArticulationJointType::Spherical)
		dofCount = 3;
	mLinkDOFStart.push_back(dofCount > 0 ? int(mNumDOFs) : -1);
	for (uint d = 0; d < dofCount; ++d)
	{
		DOFInfo info;
		info.mLink = idx;
		info.mJointDOFIndex = d;
		info.mIsPrismatic = inLink.mJointType == EArticulationJointType::Prismatic;
		if (inLink.mJointType == EArticulationJointType::Spherical)
			info.mLocalAxis = d == 0 ? Vec3::sAxisX() : (d == 1 ? Vec3::sAxisY() : Vec3::sAxisZ());
		else
			info.mLocalAxis = inLink.mAxis;
		mDOFs.push_back(info);
		mQ.push_back(0.0f);
		mQd.push_back(0.0f);
		mMotors.push_back(ArticulationMotor());
		mGeneralizedForces.push_back(0.0f);
	}
	mNumDOFs = uint(mDOFs.size());
	mNumLinks = uint(mLinks.size());
	UpdateKinematics();
	return idx;
}

int ArticulatedSystem::GetLinkDOFStart(uint inLink) const
{
	return inLink < mLinkDOFStart.size() ? mLinkDOFStart[inLink] : -1;
}

void ArticulatedSystem::SetPosition(uint inDOF, float inValue)
{
	if (inDOF < mQ.size())
		mQ[inDOF] = inValue;
}

void ArticulatedSystem::SetVelocity(uint inDOF, float inValue)
{
	if (inDOF < mQd.size())
		mQd[inDOF] = inValue;
}

void ArticulatedSystem::SetMotor(uint inDOF, const ArticulationMotor &inMotor)
{
	if (inDOF < mMotors.size())
		mMotors[inDOF] = inMotor;
}

void ArticulatedSystem::AddGeneralizedForce(uint inDOF, float inForce)
{
	if (inDOF < mGeneralizedForces.size())
		mGeneralizedForces[inDOF] += inForce;
}

uint ArticulatedSystem::DescendantOrSelf(uint inLink, uint inAncestor) const
{
	// Returns non-zero if inAncestor == inLink or is an ancestor of inLink.
	int cur = int(inLink);
	while (cur >= 0)
	{
		if (uint(cur) == inAncestor)
			return 1;
		cur = mLinks[cur].mParent;
	}
	return 0;
}

void ArticulatedSystem::AddExternalForce(uint inLink, Vec3Arg inWorldPoint, Vec3Arg inForce)
{
	// Map through Jacobians (requires current kinematics; refresh cheaply).
	UpdateKinematics();
	Vec3 com = GetLinkCenterOfMassPosition(inLink);
	for (uint k = 0; k < mNumDOFs; ++k)
	{
		const DOFInfo &dof = mDOFs[k];
		if (!DescendantOrSelf(inLink, dof.mLink))
			continue;
		Vec3 axisWorld = mStates[dof.mLink].mWorld.Multiply3x3Transposed(Vec3::sZero()); // placeholder, computed below properly
		(void)axisWorld;
		// Recompute axis/joint point from stored state: joint point is in child state.
		Vec3 jointWorld = mStates[dof.mLink].mJointPointWorld;
		Vec3 jv;
		if (dof.mIsPrismatic)
		{
			// Axis world stored via link rotation * local axis (prismatic: parent frame == child frame rotation)
			jv = jointWorld; // replaced below
			jv = GetLinkWorldTransform(dof.mLink).Multiply3x3(dof.mLocalAxis);
			mGeneralizedForces[k] += jv.Dot(inForce);
		}
		else
		{
			Vec3 ax = mStates[dof.mLink].mWorld.Multiply3x3(dof.mLocalAxis);
			// For multi-axis joints this is an approximation using the final frame;
			// exact per-sub-axis axes are used internally in Step via ForwardKinematics caches.
			jv = ax.Cross(inWorldPoint - jointWorld);
			mGeneralizedForces[k] += jv.Dot(inForce);
			(void)com;
		}
	}
}

void ArticulatedSystem::AddExternalTorque(uint inLink, Vec3Arg inTorque)
{
	UpdateKinematics();
	for (uint k = 0; k < mNumDOFs; ++k)
	{
		const DOFInfo &dof = mDOFs[k];
		if (dof.mIsPrismatic || !DescendantOrSelf(inLink, dof.mLink))
			continue;
		Vec3 ax = mStates[dof.mLink].mWorld.Multiply3x3(dof.mLocalAxis);
		mGeneralizedForces[k] += ax.Dot(inTorque);
	}
}

Mat44 ArticulatedSystem::GetLinkWorldTransform(uint inLink) const
{
	if (inLink >= mStates.size())
		return Mat44::sIdentity();
	return mStates[inLink].mWorld;
}

Vec3 ArticulatedSystem::GetLinkCenterOfMassPosition(uint inLink) const
{
	if (inLink >= mLinks.size())
		return Vec3::sZero();
	Mat44 w = GetLinkWorldTransform(inLink);
	// Link frame origin is at the COM by construction in FK below.
	return w.GetColumn3(3);
}

void ArticulatedSystem::UpdateKinematics()
{
	ForwardKinematics(false);
}

// Internal FK + bias propagation. Fills mStates, and (when inComputeBias) also
// the per-DOF world axes / joint points used by Step via thread-local-ish members
// recomputed there. To keep the header API stable, Step performs its own full
// propagation using the same math; ForwardKinematics only needs transforms and
// angular velocities for the public queries.
void ArticulatedSystem::ForwardKinematics(bool inComputeBias)
{
	(void)inComputeBias;
	if (mLinks.empty())
		return;
	mStates.resize(mLinks.size(), LinkState());
	// Base link 0: identity at origin (fixed base).
	mStates[0].mWorld = Mat44::sRotationTranslation(Quat::sIdentity(), Vec3::sZero());
	mStates[0].mAngularVelocity = Vec3::sZero();
	mStates[0].mJointPointWorld = Vec3::sZero();

	for (uint i = 1; i < mLinks.size(); ++i)
	{
		const ArticulatedLink &link = mLinks[i];
		int parent = link.mParent;
		if (parent < 0)
			continue;
		Mat44 parentWorld = mStates[parent].mWorld;
		Vec3 parentPos = parentWorld.GetColumn3(3);
		Mat44 parentRot; // rotation only
		{
			Vec3 c0 = parentWorld.GetColumn3(0), c1 = parentWorld.GetColumn3(1), c2 = parentWorld.GetColumn3(2);
			parentRot = Mat44(Vec4(c0, 0), Vec4(c1, 0), Vec4(c2, 0), Vec4(0, 0, 0, 1));
		}
		Vec3 jointParentWorld = parentPos + parentRot.Multiply3x3(link.mParentAnchor);
		// Joint rotation in joint frame.
		int dofStart = mLinkDOFStart[i];
		Mat44 jointRot = Mat44::sIdentity();
		Vec3 jointTranslation = Vec3::sZero();
		if (link.mJointType == EArticulationJointType::Revolute && dofStart >= 0)
		{
			jointRot = sRotMat(link.mAxis, mQ[dofStart]);
		}
		else if (link.mJointType == EArticulationJointType::Prismatic && dofStart >= 0)
		{
			jointTranslation = link.mAxis * mQ[dofStart];
		}
		else if (link.mJointType == EArticulationJointType::Spherical && dofStart >= 0)
		{
			jointRot = sRotMat(Vec3::sAxisX(), mQ[dofStart])
				.Multiply3x3(sRotMat(Vec3::sAxisY(), mQ[dofStart + 1]))
				.Multiply3x3(sRotMat(Vec3::sAxisZ(), mQ[dofStart + 2]));
		}
		Mat44 childRot = sMul3(parentRot, jointRot);
		Vec3 jointChildWorld = jointParentWorld + parentRot.Multiply3x3(jointTranslation);
		Vec3 comWorld = jointChildWorld - childRot.Multiply3x3(link.mChildAnchor);
		// Store rotation + COM translation.
		Vec3 cc0 = childRot.GetColumn3(0), cc1 = childRot.GetColumn3(1), cc2 = childRot.GetColumn3(2);
		mStates[i].mWorld = Mat44(Vec4(cc0, 0), Vec4(cc1, 0), Vec4(cc2, 0), Vec4(comWorld, 1));
		mStates[i].mJointPointWorld = jointChildWorld;
		// Angular velocity: w_parent + sum axisWorld * qd (approximated with axes in parent frame for ASpherical sub-axes use sequential composition)
		Vec3 w = mStates[parent].mAngularVelocity;
		if (dofStart >= 0 && link.mJointType == EArticulationJointType::Revolute)
		{
			Vec3 axw = parentRot.Multiply3x3(link.mAxis);
			w += axw * mQd[dofStart];
		}
		else if (dofStart >= 0 && link.mJointType == EArticulationJointType::Spherical)
		{
			Mat44 r = parentRot;
			Vec3 axes[3] = { Vec3::sAxisX(), Vec3::sAxisY(), Vec3::sAxisZ() };
			for (int s = 0; s < 3; ++s)
			{
				Vec3 axw = r.Multiply3x3(axes[s]);
				w += axw * mQd[dofStart + s];
				r = sMul3(r, sRotMat(axes[s], mQ[dofStart + s]));
			}
		}
		mStates[i].mAngularVelocity = w;
	}
}

float ArticulatedSystem::GetKineticEnergy() const
{
	Array<float> m;
	ComputeMassMatrix(m);
	float ke = 0.0f;
	for (uint k = 0; k < mNumDOFs; ++k)
		for (uint l = 0; l < mNumDOFs; ++l)
			ke += mQd[k] * m[k * mNumDOFs + l] * mQd[l];
	return 0.5f * ke;
}

void ArticulatedSystem::Step(float inDeltaTime)
{
	if (inDeltaTime <= 0.0f || mNumDOFs == 0)
		return;
	const uint n = mNumDOFs;
	// --- Full propagation: FK, per-DOF world axes, bias accelerations ---
	struct LinkDyn
	{
		Mat44				mRot = Mat44::sIdentity();
		Vec3				mCom = Vec3::sZero();
		Vec3				mJC = Vec3::sZero();		///< Child-side joint point (world)
		Vec3				mW = Vec3::sZero();			///< Angular velocity
		Vec3				mAlphaBias = Vec3::sZero();	///< Bias angular acceleration (qdd = 0)
		Vec3				mVelCom = Vec3::sZero();
		Vec3				mAccBiasCom = Vec3::sZero();
	};
	Array<LinkDyn> dyn(mLinks.size());
	Array<Vec3> dofAxisWorld(n, Vec3::sZero());
	Array<Vec3> dofJointWorld(n, Vec3::sZero());

	// Link 0 (base).
	dyn[0].mRot = Mat44::sIdentity();
	dyn[0].mCom = Vec3::sZero();

	for (uint i = 1; i < mLinks.size(); ++i)
	{
		const ArticulatedLink &link = mLinks[i];
		int parent = link.mParent;
		if (parent < 0)
			continue;
		const LinkDyn &pd = dyn[parent];
		Vec3 jointParentW = pd.mCom + pd.mRot.Multiply3x3(link.mParentAnchor);
		int dofStart = mLinkDOFStart[i];
		bool isPrismatic = link.mJointType == EArticulationJointType::Prismatic;
		bool isSpherical = link.mJointType == EArticulationJointType::Spherical;

		// Build joint rotation sequentially, recording per-sub-axis world axes.
		Mat44 frameRot = pd.mRot;
		Vec3 wBeforeJoint = pd.mW;
		Vec3 alphaBefore = pd.mAlphaBias;
		Vec3 w = pd.mW;
		Vec3 alphaBias = pd.mAlphaBias;
		Mat44 jointRot = Mat44::sIdentity();
		if (dofStart >= 0 && !isPrismatic)
		{
			int subCount = isSpherical ? 3 : 1;
			Vec3 wFrame = pd.mW;
			for (int s = 0; s < subCount; ++s)
			{
				uint dofIdx = uint(dofStart + s);
				Vec3 localAxis = isSpherical ? (s == 0 ? Vec3::sAxisX() : (s == 1 ? Vec3::sAxisY() : Vec3::sAxisZ())) : link.mAxis;
				Vec3 axisW = frameRot.Multiply3x3(localAxis);
				dofAxisWorld[dofIdx] = axisW;
				dofJointWorld[dofIdx] = jointParentW; // revolute joint point (child-side computed below, same point)
				float qd = mQd[dofIdx];
				// alpha contribution: wFrame x (axis qd)
				alphaBias += wFrame.Cross(axisW * qd);
				w += axisW * qd;
				wFrame = w;
				Mat44 subRot = sRotMat(localAxis, mQ[dofIdx]);
				jointRot = jointRot.Multiply3x3(subRot);
				frameRot = sMul3(frameRot, subRot);
			}
		}
		else if (dofStart >= 0 && isPrismatic)
		{
			uint dofIdx = uint(dofStart);
			dofAxisWorld[dofIdx] = pd.mRot.Multiply3x3(link.mAxis);
			dofJointWorld[dofIdx] = jointParentW;
			// w unchanged; alphaBias unchanged (axis rotation handled in acceleration of joint point)
		}
		(void)wBeforeJoint; (void)alphaBefore;

		Mat44 childRot = sMul3(pd.mRot, jointRot);
		Vec3 axialOffset = Vec3::sZero();
		if (isPrismatic && dofStart >= 0)
			axialOffset = dofAxisWorld[dofStart] * mQ[dofStart];
		Vec3 jc = jointParentW + axialOffset; // child-side joint point (world)
		// For revolute/spherical JC == jointParentW; patch dofJointWorld for Jacobian use.
		if (dofStart >= 0 && !isPrismatic)
		{
			int subCount = isSpherical ? 3 : 1;
			for (int s = 0; s < subCount; ++s)
				dofJointWorld[dofStart + s] = jc;
		}
		Vec3 com = jc - childRot.Multiply3x3(link.mChildAnchor);

		dyn[i].mRot = childRot;
		dyn[i].mCom = com;
		dyn[i].mJC = jc;
		dyn[i].mW = w;
		dyn[i].mAlphaBias = alphaBias;

		// Velocities.
		Vec3 velJointParent = pd.mVelCom + pd.mW.Cross(jointParentW - pd.mCom);
		Vec3 velJC = velJointParent;
		if (isPrismatic && dofStart >= 0)
			velJC += dofAxisWorld[dofStart] * mQd[dofStart];
		dyn[i].mVelCom = velJC + w.Cross(com - jc);

		// Bias accelerations (qdd = 0).
		Vec3 rPJ = jointParentW - pd.mCom;
		Vec3 accJointParent = pd.mAccBiasCom + pd.mAlphaBias.Cross(rPJ) + pd.mW.Cross(pd.mW.Cross(rPJ));
		Vec3 accJC = accJointParent;
		if (isPrismatic && dofStart >= 0)
			accJC += pd.mW.Cross(dofAxisWorld[dofStart] * mQd[dofStart]);
		Vec3 rJC = com - jc;
		dyn[i].mAccBiasCom = accJC + alphaBias.Cross(rJC) + w.Cross(w.Cross(rJC));
	}

	// Refresh public states.
	UpdateKinematics();

	// --- Jacobians, mass matrix, bias force ---
	Array<float> M(n * n, 0.0f);
	Array<float> h(n, 0.0f);
	// Precompute per-body, per-DOF Jacobians on the fly in loops (n small).
	for (uint i = 1; i < mLinks.size(); ++i)
	{
		const ArticulatedLink &link = mLinks[i];
		Vec3 com = dyn[i].mCom;
		Vec3 w = dyn[i].mW;
		Vec3 Iw = sInertiaTimes(link, dyn[i].mRot, w);
		Vec3 coriolisAng = w.Cross(Iw);
		Vec3 linBias = link.mMass * (dyn[i].mAccBiasCom - mGravity);
		for (uint k = 0; k < n; ++k)
		{
			const DOFInfo &dofK = mDOFs[k];
			if (!DescendantOrSelf(i, dofK.mLink))
				continue;
			Vec3 jwK, jvK;
			if (dofK.mIsPrismatic) { jwK = Vec3::sZero(); jvK = dofAxisWorld[k]; }
			else { jwK = dofAxisWorld[k]; jvK = dofAxisWorld[k].Cross(com - dofJointWorld[k]); }
			h[k] += jwK.Dot(coriolisAng) + jvK.Dot(linBias);
			for (uint l = 0; l < n; ++l)
			{
				const DOFInfo &dofL = mDOFs[l];
				if (!DescendantOrSelf(i, dofL.mLink))
					continue;
				Vec3 jwL, jvL;
				if (dofL.mIsPrismatic) { jwL = Vec3::sZero(); jvL = dofAxisWorld[l]; }
				else { jwL = dofAxisWorld[l]; jvL = dofAxisWorld[l].Cross(com - dofJointWorld[l]); }
				M[k * n + l] += jvK.Dot(link.mMass * jvL) + jwK.Dot(sInertiaTimes(link, dyn[i].mRot, jwL));
			}
		}
	}

	// --- Generalized forces: motors + friction + queued ---
	Array<float> tau = mGeneralizedForces;
	for (uint k = 0; k < n; ++k)
	{
		const ArticulationMotor &motor = mMotors[k];
		if (motor.mEnabled)
		{
			float tq = motor.mStiffness * (motor.mTarget - mQ[k]) - motor.mDamping * mQd[k];
			tq = Clamp(tq, -motor.mMaxForce, motor.mMaxForce);
			tau[k] += tq;
		}
		tau[k] -= motor.mFriction * mQd[k];
	}
	// RHS = tau - h
	Array<float> rhs(n);
	for (uint k = 0; k < n; ++k)
		rhs[k] = tau[k] - h[k];
	// Solve M qdd = rhs (copy M since solver destroys it)
	Array<float> Mwork = M;
	Array<float> qdd = rhs;
	bool ok = sSolveLinear(Mwork, qdd, n);
	if (!ok)
	{
		for (uint k = 0; k < n; ++k)
			qdd[k] = 0.0f;
	}
	// Semi-implicit integration + joint limits.
	for (uint k = 0; k < n; ++k)
	{
		mQd[k] += qdd[k] * inDeltaTime;
		mQ[k] += mQd[k] * inDeltaTime;
		const DOFInfo &dof = mDOFs[k];
		const ArticulatedLink &link = mLinks[dof.mLink];
		if (link.mHasLimits)
		{
			float lo = link.mMinAngle, hi = link.mMaxAngle;
			if (dof.mJointDOFIndex == 1 && dof.mJointDOFIndex > 0)
			{
				// Spherical per-axis limits are not separately stored; first-axis limits apply to sub-axis 0 only.
				lo = -FLT_MAX; hi = FLT_MAX;
			}
			if (mQ[k] < lo) { mQ[k] = lo; if (mQd[k] < 0.0f) mQd[k] = 0.0f; }
			if (mQ[k] > hi) { mQ[k] = hi; if (mQd[k] > 0.0f) mQd[k] = 0.0f; }
		}
	}
	for (auto &f : mGeneralizedForces)
		f = 0.0f;
	UpdateKinematics();
}

void ArticulatedSystem::ComputeMassMatrix(Array<float> &outMatrix) const
{
	const uint n = mNumDOFs;
	outMatrix.resize(n * n, 0.0f);
	if (n == 0)
		return;
	// Recompute Jacobians via a zero-velocity FK pass (mass matrix is velocity-independent).
	// We reuse Step's propagation logic in miniature: temporarily this duplicates FK axis computation.
	// Simpler and exact: numeric assembly from link transforms + per-DOF axes.
	// Build axes/joint points:
	Array<Vec3> dofAxisWorld(n, Vec3::sZero());
	Array<Vec3> dofJointWorld(n, Vec3::sZero());
	Array<Mat44> linkRot(mLinks.size(), Mat44::sIdentity());
	Array<Vec3> linkCom(mLinks.size(), Vec3::sZero());
	if (!mLinks.empty())
	{
		linkRot[0] = Mat44::sIdentity();
		for (uint i = 1; i < mLinks.size(); ++i)
		{
			const ArticulatedLink &link = mLinks[i];
			int parent = link.mParent;
			if (parent < 0)
				continue;
			Mat44 parentRot = linkRot[parent];
			Vec3 jointParentW = linkCom[parent] + parentRot.Multiply3x3(link.mParentAnchor);
			int dofStart = mLinkDOFStart[i];
			Mat44 jointRot = Mat44::sIdentity();
			Mat44 frameRot = parentRot;
			if (dofStart >= 0 && link.mJointType != EArticulationJointType::Prismatic)
			{
				int subCount = link.mJointType == EArticulationJointType::Spherical ? 3 : 1;
				for (int s = 0; s < subCount; ++s)
				{
					uint dofIdx = uint(dofStart + s);
					Vec3 localAxis = link.mJointType == EArticulationJointType::Spherical
						? (s == 0 ? Vec3::sAxisX() : (s == 1 ? Vec3::sAxisY() : Vec3::sAxisZ())) : link.mAxis;
					dofAxisWorld[dofIdx] = frameRot.Multiply3x3(localAxis);
					dofJointWorld[dofIdx] = jointParentW;
					Mat44 subRot = sRotMat(localAxis, mQ[dofIdx]);
					jointRot = jointRot.Multiply3x3(subRot);
					frameRot = sMul3(frameRot, subRot);
				}
			}
			else if (dofStart >= 0 && link.mJointType == EArticulationJointType::Prismatic)
			{
				uint dofIdx = uint(dofStart);
				dofAxisWorld[dofIdx] = parentRot.Multiply3x3(link.mAxis);
			}
			Mat44 childRot = sMul3(parentRot, jointRot);
			Vec3 axialOffset = Vec3::sZero();
			if (link.mJointType == EArticulationJointType::Prismatic && dofStart >= 0)
				axialOffset = dofAxisWorld[dofStart] * mQ[dofStart];
			Vec3 jc = jointParentW + axialOffset;
			if (dofStart >= 0 && link.mJointType != EArticulationJointType::Prismatic)
			{
				int subCount = link.mJointType == EArticulationJointType::Spherical ? 3 : 1;
				for (int s = 0; s < subCount; ++s)
					dofJointWorld[dofStart + s] = jc;
			}
			else if (dofStart >= 0)
				dofJointWorld[dofStart] = jc;
			linkRot[i] = childRot;
			linkCom[i] = jc - childRot.Multiply3x3(link.mChildAnchor);
		}
	}
	for (uint i = 1; i < mLinks.size(); ++i)
	{
		const ArticulatedLink &link = mLinks[i];
		Vec3 com = linkCom[i];
		for (uint k = 0; k < n; ++k)
		{
			const DOFInfo &dofK = mDOFs[k];
			if (!DescendantOrSelf(i, dofK.mLink))
				continue;
			Vec3 jwK, jvK;
			if (dofK.mIsPrismatic) { jwK = Vec3::sZero(); jvK = dofAxisWorld[k]; }
			else { jwK = dofAxisWorld[k]; jvK = dofAxisWorld[k].Cross(com - dofJointWorld[k]); }
			for (uint l = 0; l < n; ++l)
			{
				const DOFInfo &dofL = mDOFs[l];
				if (!DescendantOrSelf(i, dofL.mLink))
					continue;
				Vec3 jwL, jvL;
				if (dofL.mIsPrismatic) { jwL = Vec3::sZero(); jvL = dofAxisWorld[l]; }
				else { jwL = dofAxisWorld[l]; jvL = dofAxisWorld[l].Cross(com - dofJointWorld[l]); }
				outMatrix[k * n + l] += jvK.Dot(link.mMass * jvL) + jwK.Dot(sInertiaTimes(link, linkRot[i], jwL));
			}
		}
	}
}

JPH_NAMESPACE_END
