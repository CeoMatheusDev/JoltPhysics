// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/ObjectStream/TypeDeclarations.h>
#include <Jolt/Physics/Articulation/ArticulatedSystem.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/BodyLockInterface.h>
#include <Jolt/Physics/Body/MotionProperties.h>
#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <cmath>
#include <algorithm>

JPH_NAMESPACE_BEGIN

JPH_IMPLEMENT_SERIALIZABLE_OUTSIDE_CLASS(ArticulatedLink)
{
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mMass)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mInertiaDiagonal)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mCenterOfMass)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mParent)
	JPH_ADD_ENUM_ATTRIBUTE(ArticulatedLink, mJointType)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mAxis)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mParentAnchor)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mChildAnchor)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mMinAngle)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mMaxAngle)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mHasLimits)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mLimitRestitution)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mCollisionSphereCenter)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mCollisionRadius)
	JPH_ADD_ATTRIBUTE(ArticulatedLink, mGravityBiasScale)
}

JPH_IMPLEMENT_SERIALIZABLE_OUTSIDE_CLASS(ArticulationMotor)
{
	JPH_ADD_ATTRIBUTE(ArticulationMotor, mEnabled)
	JPH_ADD_ATTRIBUTE(ArticulationMotor, mTarget)
	JPH_ADD_ATTRIBUTE(ArticulationMotor, mStiffness)
	JPH_ADD_ATTRIBUTE(ArticulationMotor, mDamping)
	JPH_ADD_ATTRIBUTE(ArticulationMotor, mMaxForce)
	JPH_ADD_ATTRIBUTE(ArticulationMotor, mFriction)
}

JPH_IMPLEMENT_SERIALIZABLE_VIRTUAL(ArticulatedSystem)
{
	JPH_ADD_BASE_CLASS(ArticulatedSystem, SerializableObject)

	JPH_ADD_ATTRIBUTE(ArticulatedSystem, mGravity)
	JPH_ADD_ATTRIBUTE(ArticulatedSystem, mLinks)
	JPH_ADD_ATTRIBUTE(ArticulatedSystem, mQ)
	JPH_ADD_ATTRIBUTE(ArticulatedSystem, mQd)
	JPH_ADD_ATTRIBUTE(ArticulatedSystem, mMotors)
	JPH_ADD_ATTRIBUTE(ArticulatedSystem, mNumDOFs)
	JPH_ADD_ATTRIBUTE(ArticulatedSystem, mNumLinks)
	JPH_ADD_ENUM_ATTRIBUTE(ArticulatedSystem, mSolver)
	JPH_ADD_ATTRIBUTE(ArticulatedSystem, mLinkCollisionRestitution)
	JPH_ADD_ATTRIBUTE(ArticulatedSystem, mLinkCollisionFriction)
	// Not serialized: mDOFs/mLinkDOFStart/mStates (rebuilt by
	// EnsureStructure), mGeneralizedForces (transient queued forces),
	// collision filters / PhysicsSystem pointer (live objects; re-attach
	// with SetPhysicsSystem after load).
}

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

	// LU factorization with partial pivoting (LAPACK-style row interchanges).
	// ioA (n x n row-major) is overwritten with L (unit diagonal, multipliers
	// below diagonal) and U. outPivots[col] = row swapped with col at step col.
	// Returns false if a pivot is numerically zero (singular matrix).
	bool sFactorizeLU(Array<float> &ioA, uint inN, Array<int> &outPivots)
	{
		outPivots.resize(inN);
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
			outPivots[col] = int(pivot);
			if (pivot != col)
				for (uint j = 0; j < inN; ++j)
					std::swap(ioA[col * inN + j], ioA[pivot * inN + j]);
			float diag = ioA[col * inN + col];
			for (uint row = col + 1; row < inN; ++row)
			{
				float f = ioA[row * inN + col] / diag;
				ioA[row * inN + col] = f;
				if (f != 0.0f)
					for (uint j = col + 1; j < inN; ++j)
						ioA[row * inN + j] -= f * ioA[col * inN + j];
			}
		}
		return true;
	}

	// Solve A x = b given the factorization from sFactorizeLU. ioB holds b on
	// entry and x on exit.
	void sSolveLU(const Array<float> &inLU, const Array<int> &inPivots, uint inN, float *ioB)
	{
		for (uint col = 0; col < inN; ++col)
		{
			uint pivot = uint(inPivots[col]);
			if (pivot != col)
				std::swap(ioB[col], ioB[pivot]);
		}
		for (uint row = 0; row < inN; ++row)
		{
			float s = ioB[row];
			for (uint j = 0; j < row; ++j)
				s -= inLU[row * inN + j] * ioB[j];
			ioB[row] = s;
		}
		for (uint k = inN; k-- > 0;)
		{
			float s = ioB[k];
			for (uint j = k + 1; j < inN; ++j)
				s -= inLU[k * inN + j] * ioB[j];
			float diag = inLU[k * inN + k];
			ioB[k] = std::fabs(diag) > 1e-20f ? s / diag : 0.0f;
		}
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
	UpdateKinematics(); // ensures derived structure (DOF table, force buffer)
	if (inLink >= mLinks.size())
		return;
	// Exact generalized force tau = J^T F with per-DOF world axes/joint
	// points from the same FK used by the mass matrix and the point
	// helpers. (Phase 5.2: previously spherical sub-axes all used the
	// final child frame axis - an approximation that is only exact for
	// single-axis revolute joints; the sequentially composed sub-axis
	// frames from ComputeDOFWorldFK are exact for every joint type.)
	Array<Vec3> axisWorld, jointWorld, linkCom;
	Array<Mat44> linkRot;
	ComputeDOFWorldFK(axisWorld, jointWorld, linkRot, linkCom);
	for (uint k = 0; k < mNumDOFs; ++k)
	{
		const DOFInfo &dof = mDOFs[k];
		if (!DescendantOrSelf(inLink, dof.mLink))
			continue;
		const Vec3 jv = dof.mIsPrismatic ? axisWorld[k] : axisWorld[k].Cross(inWorldPoint - jointWorld[k]);
		mGeneralizedForces[k] += jv.Dot(inForce);
	}
}

void ArticulatedSystem::AddExternalTorque(uint inLink, Vec3Arg inTorque)
{
	UpdateKinematics(); // ensures derived structure (DOF table, force buffer)
	if (inLink >= mLinks.size())
		return;
	// tau_k = axis_k . T for rotational DOFs (angular Jacobian rows are
	// the per-sub-axis world axes; prismatic DOFs are unaffected by a
	// pure torque). Exact per-sub-axis axes via ComputeDOFWorldFK
	// (Phase 5.2, see AddExternalForce).
	Array<Vec3> axisWorld, jointWorld, linkCom;
	Array<Mat44> linkRot;
	ComputeDOFWorldFK(axisWorld, jointWorld, linkRot, linkCom);
	for (uint k = 0; k < mNumDOFs; ++k)
	{
		const DOFInfo &dof = mDOFs[k];
		if (dof.mIsPrismatic || !DescendantOrSelf(inLink, dof.mLink))
			continue;
		mGeneralizedForces[k] += axisWorld[k].Dot(inTorque);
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
	EnsureStructure();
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

void ArticulatedSystem::PropagateDynamics(Array<DynLink> &outDyn, Array<Vec3> &outDofAxisWorld, Array<Vec3> &outDofJointWorld) const
{
	outDyn.clear();
	outDyn.resize(mLinks.size());
	outDofAxisWorld.resize(mNumDOFs); std::fill(outDofAxisWorld.begin(), outDofAxisWorld.end(), Vec3::sZero());
	outDofJointWorld.resize(mNumDOFs); std::fill(outDofJointWorld.begin(), outDofJointWorld.end(), Vec3::sZero());
	const uint n = mNumDOFs;
	(void)n;

	// Link 0 (base).
	outDyn[0].mRot = Mat44::sIdentity();
	outDyn[0].mCom = Vec3::sZero();

	for (uint i = 1; i < mLinks.size(); ++i)
	{
		const ArticulatedLink &link = mLinks[i];
		int parent = link.mParent;
		if (parent < 0)
			continue;
		const DynLink &pd = outDyn[parent];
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
				outDofAxisWorld[dofIdx] = axisW;
				outDofJointWorld[dofIdx] = jointParentW; // revolute joint point (child-side computed below, same point)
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
			outDofAxisWorld[dofIdx] = pd.mRot.Multiply3x3(link.mAxis);
			outDofJointWorld[dofIdx] = jointParentW;
			// w unchanged; alphaBias unchanged (axis rotation handled in acceleration of joint point)
		}
		(void)wBeforeJoint; (void)alphaBefore;

		Mat44 childRot = sMul3(pd.mRot, jointRot);
		Vec3 axialOffset = Vec3::sZero();
		if (isPrismatic && dofStart >= 0)
			axialOffset = outDofAxisWorld[dofStart] * mQ[dofStart];
		Vec3 jc = jointParentW + axialOffset; // child-side joint point (world)
		// For revolute/spherical JC == jointParentW; patch dofJointWorld for Jacobian use.
		if (dofStart >= 0 && !isPrismatic)
		{
			int subCount = isSpherical ? 3 : 1;
			for (int s = 0; s < subCount; ++s)
				outDofJointWorld[dofStart + s] = jc;
		}
		Vec3 com = jc - childRot.Multiply3x3(link.mChildAnchor);

		outDyn[i].mRot = childRot;
		outDyn[i].mCom = com;
		outDyn[i].mJC = jc;
		outDyn[i].mW = w;
		outDyn[i].mAlphaBias = alphaBias;

		// Velocities.
		Vec3 velJointParent = pd.mVelCom + pd.mW.Cross(jointParentW - pd.mCom);
		Vec3 velJC = velJointParent;
		if (isPrismatic && dofStart >= 0)
			velJC += outDofAxisWorld[dofStart] * mQd[dofStart];
		outDyn[i].mVelCom = velJC + w.Cross(com - jc);

		// Bias accelerations (qdd = 0).
		Vec3 rPJ = jointParentW - pd.mCom;
		Vec3 accJointParent = pd.mAccBiasCom + pd.mAlphaBias.Cross(rPJ) + pd.mW.Cross(pd.mW.Cross(rPJ));
		Vec3 accJC = accJointParent;
		if (isPrismatic && dofStart >= 0)
			accJC += pd.mW.Cross(outDofAxisWorld[dofStart] * mQd[dofStart]);
		Vec3 rJC = com - jc;
		outDyn[i].mAccBiasCom = accJC + alphaBias.Cross(rJC) + w.Cross(w.Cross(rJC));
	}


}

void ArticulatedSystem::ComputeGeneralizedForces(Array<float> &outTau) const
{
	const uint n = mNumDOFs;
	outTau = mGeneralizedForces;
	for (uint k = 0; k < n; ++k)
	{
		const ArticulationMotor &motor = mMotors[k];
		if (motor.mEnabled)
		{
			float tq = motor.mStiffness * (motor.mTarget - mQ[k]) - motor.mDamping * mQd[k];
			tq = Clamp(tq, -motor.mMaxForce, motor.mMaxForce);
			outTau[k] += tq;
		}
		outTau[k] -= motor.mFriction * mQd[k];
	}
}

void ArticulatedSystem::EnsureStructure()
{
	// Fast path: derived structures already consistent with primary state.
	if (mLinkDOFStart.size() == mLinks.size() && mStates.size() == mLinks.size()
		&& uint(mDOFs.size()) == mNumDOFs)
		return;
	// Rebuild the DOF table exactly as AddLink would have derived it.
	mDOFs.clear();
	mLinkDOFStart.clear();
	mStates.clear();
	uint running = 0;
	for (uint idx = 0; idx < uint(mLinks.size()); ++idx)
	{
		const ArticulatedLink &link = mLinks[idx];
		mStates.push_back(LinkState());
		if (link.mParent < 0)
		{
			mLinkDOFStart.push_back(-1);
			continue;
		}
		uint dofCount = 0;
		if (link.mJointType == EArticulationJointType::Revolute || link.mJointType == EArticulationJointType::Prismatic)
			dofCount = 1;
		else if (link.mJointType == EArticulationJointType::Spherical)
			dofCount = 3;
		mLinkDOFStart.push_back(dofCount > 0 ? int(running) : -1);
		for (uint d = 0; d < dofCount; ++d)
		{
			DOFInfo info;
			info.mLink = idx;
			info.mJointDOFIndex = d;
			info.mIsPrismatic = link.mJointType == EArticulationJointType::Prismatic;
			if (link.mJointType == EArticulationJointType::Spherical)
				info.mLocalAxis = d == 0 ? Vec3::sAxisX() : (d == 1 ? Vec3::sAxisY() : Vec3::sAxisZ());
			else
				info.mLocalAxis = link.mAxis;
			mDOFs.push_back(info);
			++running;
		}
	}
	mNumDOFs = running;
	mNumLinks = uint(mLinks.size());
	if (mQ.size() != mNumDOFs)
		mQ.resize(mNumDOFs, 0.0f);
	if (mQd.size() != mNumDOFs)
		mQd.resize(mNumDOFs, 0.0f);
	if (mMotors.size() != mNumDOFs)
		mMotors.resize(mNumDOFs, ArticulationMotor());
	if (mGeneralizedForces.size() != mNumDOFs)
		mGeneralizedForces.resize(mNumDOFs, 0.0f);
}

void ArticulatedSystem::Step(float inDeltaTime)
{
	EnsureStructure();
	if (inDeltaTime <= 0.0f || mNumDOFs == 0)
		return;
	const uint n = mNumDOFs;

	// --- Forward propagation shared by both solvers ---
	Array<DynLink> dyn;
	Array<Vec3> dofAxisWorld;
	Array<Vec3> dofJointWorld;
	PropagateDynamics(dyn, dofAxisWorld, dofJointWorld);
	UpdateKinematics();

	Array<float> tau;
	ComputeGeneralizedForces(tau);

	Array<float> qdd;
	if (mSolver == EArticulationSolver::FeatherstoneABA)
	{
		SolveAccelerationsABA(dyn, tau, qdd);
	}
	else
	{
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
		// Rotational bias force about COM: I*alpha_bias + w x (I w). (The
		// I*alpha_bias term was previously missing here, which made the
		// dense solver disagree with Featherstone ABA whenever a joint's
		// bias angular acceleration is non-zero, e.g. spherical joints.)
		Vec3 rotBias = coriolisAng + sInertiaTimes(link, dyn[i].mRot, dyn[i].mAlphaBias);
		Vec3 linBias = link.mMass * (dyn[i].mAccBiasCom - mGravity);
		for (uint k = 0; k < n; ++k)
		{
			const DOFInfo &dofK = mDOFs[k];
			if (!DescendantOrSelf(i, dofK.mLink))
				continue;
			Vec3 jwK, jvK;
			if (dofK.mIsPrismatic) { jwK = Vec3::sZero(); jvK = dofAxisWorld[k]; }
			else { jwK = dofAxisWorld[k]; jvK = dofAxisWorld[k].Cross(com - dofJointWorld[k]); }
			h[k] += jwK.Dot(rotBias) + jvK.Dot(linBias);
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

	// RHS = tau - h
	Array<float> rhs(n);
	for (uint k = 0; k < n; ++k)
		rhs[k] = tau[k] - h[k];
	// Solve M qdd = rhs (copy M since solver destroys it)
	Array<float> Mwork = M;
	qdd = rhs;
	bool ok = sSolveLinear(Mwork, qdd, n);
	if (!ok)
	{
		for (uint k = 0; k < n; ++k)
			qdd[k] = 0.0f;
	}
	}

	IntegrateAndClampLimits(qdd, inDeltaTime);
	for (auto &f : mGeneralizedForces)
		f = 0.0f;
	mLastLinkContactCount = 0;
	if (mPhysicsSystem)
		CollideLinksWithBodies(dyn, dofAxisWorld, dofJointWorld, inDeltaTime);
	UpdateKinematics();
}

void ArticulatedSystem::IntegrateAndClampLimits(const Array<float> &inQdd, float inDeltaTime)
{
	const uint n = mNumDOFs;
	// Semi-implicit integration + joint limits.
	for (uint k = 0; k < n; ++k)
	{
		// Finiteness guard (both solvers): a singular/degenerate model can
		// produce non-finite accelerations; zero them rather than poisoning
		// the state. Caller errors (zero mass/inertia) degrade gracefully.
		float qdd = std::isfinite(inQdd[k]) ? inQdd[k] : 0.0f;
		mQd[k] += qdd * inDeltaTime;
		mQ[k] += mQd[k] * inDeltaTime;
		if (!std::isfinite(mQd[k]))
			mQd[k] = 0.0f;
		if (!std::isfinite(mQ[k]))
			mQ[k] = 0.0f;
		const DOFInfo &dof = mDOFs[k];
		const ArticulatedLink &link = mLinks[dof.mLink];
		if (link.mHasLimits)
		{
			float lo = link.mMinAngle, hi = link.mMaxAngle;
			if (dof.mJointDOFIndex > 0)
			{
				// Spherical per-axis limits are not separately stored; first-axis limits apply to sub-axis 0 only.
				lo = -FLT_MAX; hi = FLT_MAX;
			}
			if (mQ[k] < lo) { mQ[k] = lo; if (mQd[k] < 0.0f) mQd[k] = -mQd[k] * link.mLimitRestitution; }
			if (mQ[k] > hi) { mQ[k] = hi; if (mQd[k] > 0.0f) mQd[k] = -mQd[k] * link.mLimitRestitution; }
		}
	}
}

void ArticulatedSystem::ComputeDOFWorldFK(Array<Vec3> &outAxisWorld, Array<Vec3> &outJointWorld, Array<Mat44> &outLinkRot, Array<Vec3> &outLinkCom) const
{
	const uint n = mNumDOFs;
	outAxisWorld.resize(n, Vec3::sZero());
	outJointWorld.resize(n, Vec3::sZero());
	outLinkRot.resize(mLinks.size(), Mat44::sIdentity());
	outLinkCom.resize(mLinks.size(), Vec3::sZero());
	Array<Vec3> &dofAxisWorld = outAxisWorld;
	Array<Vec3> &dofJointWorld = outJointWorld;
	Array<Mat44> &linkRot = outLinkRot;
	Array<Vec3> &linkCom = outLinkCom;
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
	}}

void ArticulatedSystem::ComputeMassMatrix(Array<float> &outMatrix) const
{
	const uint n = mNumDOFs;
	outMatrix.resize(n * n, 0.0f);
	if (n == 0)
		return;
	// Recompute Jacobians via a zero-velocity FK pass (mass matrix is velocity-independent).
	// (FK axes/joint points come from ComputeDOFWorldFK, shared with the point-impulse helpers below.)
	// Simpler and exact: numeric assembly from link transforms + per-DOF axes.
	// Build axes/joint points:
	Array<Vec3> dofAxisWorld, dofJointWorld, linkCom;
	Array<Mat44> linkRot;
	ComputeDOFWorldFK(dofAxisWorld, dofJointWorld, linkRot, linkCom);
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

bool ArticulatedSystem::EnsurePointImpulseLU() const
{
	if (mNumDOFs == 0 || mNumDOFs > 256)
		return false;
	if (mPointImpulseLUValid && mPointImpulseLUQ.size() == mQ.size())
	{
		bool same = true;
		for (size_t i = 0; i < mQ.size(); ++i)
			if (mPointImpulseLUQ[i] != mQ[i])
			{
				same = false;
				break;
			}
		if (same)
			return true;
	}
	Array<float> massMatrix;
	ComputeMassMatrix(massMatrix);
	mPointImpulseLU = massMatrix;
	mPointImpulsePivots.clear();
	mPointImpulseLUValid = sFactorizeLU(mPointImpulseLU, mNumDOFs, mPointImpulsePivots);
	if (mPointImpulseLUValid)
		mPointImpulseLUQ = mQ;
	return mPointImpulseLUValid;
}

Vec3 ArticulatedSystem::GetLinkPointVelocity(uint inLink, Vec3Arg inWorldPoint) const
{
	Vec3 v = Vec3::sZero();
	if (inLink >= mLinks.size() || mNumDOFs == 0)
		return v;
	Array<Vec3> axisWorld, jointWorld, linkCom;
	Array<Mat44> linkRot;
	ComputeDOFWorldFK(axisWorld, jointWorld, linkRot, linkCom);
	for (uint k = 0; k < mNumDOFs; ++k)
	{
		if (mQd[k] == 0.0f)
			continue;
		const DOFInfo &dof = mDOFs[k];
		if (!DescendantOrSelf(inLink, dof.mLink))
			continue;
		Vec3 jv = dof.mIsPrismatic ? axisWorld[k] : axisWorld[k].Cross(inWorldPoint - jointWorld[k]);
		v += jv * mQd[k];
	}
	return v;
}

float ArticulatedSystem::GetLinkPointInverseMass(uint inLink, Vec3Arg inWorldPoint, Vec3Arg inDirection) const
{
	if (inLink >= mLinks.size() || mNumDOFs == 0 || !EnsurePointImpulseLU())
		return 0.0f;
	const float dirLen = inDirection.Length();
	if (!(dirLen > 0.0f) || !std::isfinite(dirLen))
		return 0.0f;
	const Vec3 dir = inDirection / dirLen;
	Array<Vec3> axisWorld, jointWorld, linkCom;
	Array<Mat44> linkRot;
	ComputeDOFWorldFK(axisWorld, jointWorld, linkRot, linkCom);
	Array<float> rhs(mNumDOFs, 0.0f);
	for (uint k = 0; k < mNumDOFs; ++k)
	{
		const DOFInfo &dof = mDOFs[k];
		if (!DescendantOrSelf(inLink, dof.mLink))
			continue;
		Vec3 jv = dof.mIsPrismatic ? axisWorld[k] : axisWorld[k].Cross(inWorldPoint - jointWorld[k]);
		rhs[k] = dir.Dot(jv);
	}
	Array<float> x = rhs;
	sSolveLU(mPointImpulseLU, mPointImpulsePivots, mNumDOFs, x.data());
	float sum = 0.0f;
	for (uint k = 0; k < mNumDOFs; ++k)
		sum += rhs[k] * x[k];
	return (sum > 0.0f && std::isfinite(sum)) ? sum : 0.0f;
}

bool ArticulatedSystem::ApplyLinkImpulse(uint inLink, Vec3Arg inWorldPoint, Vec3Arg inImpulse)
{
	if (inLink >= mLinks.size() || mNumDOFs == 0 || !EnsurePointImpulseLU())
		return false;
	if (!std::isfinite(inImpulse.GetX()) || !std::isfinite(inImpulse.GetY()) || !std::isfinite(inImpulse.GetZ()))
		return false;
	Array<Vec3> axisWorld, jointWorld, linkCom;
	Array<Mat44> linkRot;
	ComputeDOFWorldFK(axisWorld, jointWorld, linkRot, linkCom);
	Array<float> rhs(mNumDOFs, 0.0f);
	for (uint k = 0; k < mNumDOFs; ++k)
	{
		const DOFInfo &dof = mDOFs[k];
		if (!DescendantOrSelf(inLink, dof.mLink))
			continue;
		Vec3 jv = dof.mIsPrismatic ? axisWorld[k] : axisWorld[k].Cross(inWorldPoint - jointWorld[k]);
		rhs[k] = inImpulse.Dot(jv);
	}
	sSolveLU(mPointImpulseLU, mPointImpulsePivots, mNumDOFs, rhs.data());
	for (uint k = 0; k < mNumDOFs; ++k)
		mQd[k] += rhs[k];
	return true;
}

namespace
{
	// ----- Small dense 6x6 spatial helpers for Featherstone ABA -----
	// Spatial vectors are (angular, linear) about each link's COM, expressed in world axes.
	using SpatialMat6 = Array<float>; // row-major 6x6

	inline float &sAt(SpatialMat6 &m, int r, int c) { return m[size_t(r) * 6 + size_t(c)]; }
	inline float sAt(const SpatialMat6 &m, int r, int c) { return m[size_t(r) * 6 + size_t(c)]; }

	SpatialMat6 sMul6(const SpatialMat6 &a, const SpatialMat6 &b)
	{
		SpatialMat6 c(36, 0.0f);
		for (int i = 0; i < 6; ++i)
			for (int k = 0; k < 6; ++k)
			{
				float aik = sAt(a, i, k);
				if (aik == 0.0f)
					continue;
				for (int j = 0; j < 6; ++j)
					c[size_t(i) * 6 + size_t(j)] += aik * sAt(b, k, j);
			}
		return c;
	}

	SpatialMat6 sTranspose6(const SpatialMat6 &a)
	{
		SpatialMat6 c(36, 0.0f);
		for (int i = 0; i < 6; ++i)
			for (int j = 0; j < 6; ++j)
				sAt(c, j, i) = sAt(a, i, j);
		return c;
	}

	// Rigid motion transfer T_{i->c}: maps spatial motion about COM_i to the motion
	// about COM_c of a point rigidly attached to link i. d = com_c - com_i.
	// (w, v_i) -> (w, v_i + w x d) = (w, v_i - skew(d) w)
	SpatialMat6 sTransferMatrix(Vec3Arg inD)
	{
		SpatialMat6 t(36, 0.0f);
		for (int i = 0; i < 3; ++i)
		{
			sAt(t, i, i) = 1.0f;
			sAt(t, i + 3, i + 3) = 1.0f;
		}
		// -skew(d) rows 3..5, cols 0..2: skew(d) = [[0,-dz,dy],[dz,0,-dx],[-dy,dx,0]]
		float dx = inD.GetX(), dy = inD.GetY(), dz = inD.GetZ();
		sAt(t, 3, 1) = dz;  sAt(t, 3, 2) = -dy;
		sAt(t, 4, 0) = -dz; sAt(t, 4, 2) = dx;
		sAt(t, 5, 0) = dy;  sAt(t, 5, 1) = -dx;
		return t;
	}

	// Body spatial inertia about COM in world axes: blkdiag(R diag(I) R^T, m I).
	SpatialMat6 sBodyInertia(const ArticulatedLink &inLink, Mat44Arg inRot)
	{
		SpatialMat6 m(36, 0.0f);
		float cols[3][3];
		for (int a = 0; a < 3; ++a)
		{
			Vec3 c = inRot.GetColumn3(a);
			cols[a][0] = c.GetX(); cols[a][1] = c.GetY(); cols[a][2] = c.GetZ();
		}
		float diag[3] = { inLink.mInertiaDiagonal.GetX(), inLink.mInertiaDiagonal.GetY(), inLink.mInertiaDiagonal.GetZ() };
		for (int a = 0; a < 3; ++a)
			for (int i = 0; i < 3; ++i)
				for (int j = 0; j < 3; ++j)
					sAt(m, i, j) += diag[a] * cols[a][i] * cols[a][j];
		for (int i = 0; i < 3; ++i)
			sAt(m, i + 3, i + 3) = inLink.mMass;
		return m;
	}
}

void ArticulatedSystem::SolveAccelerationsABA(const Array<DynLink> &inDyn, const Array<float> &inTau, Array<float> &outQdd) const
{
	const uint numLinks = uint(mLinks.size());
	const uint n = mNumDOFs;
	outQdd.resize(n); std::fill(outQdd.begin(), outQdd.end(), 0.0f);
	if (numLinks == 0 || n == 0)
		return;

	// Children lists (links are added parent-before-child, so indices are topological).
	Array<Array<uint>> children(numLinks);
	for (uint i = 1; i < numLinks; ++i)
		if (mLinks[i].mParent >= 0)
			children[uint(mLinks[i].mParent)].push_back(i);

	// Spatial motion subspace S_i per link: 6 x ndof (row-major [row * ndof + col]), filled below.
	Array<Array<float>> subspace(numLinks);
	Array<uint> dofCount(numLinks, 0);
	for (uint i = 1; i < numLinks; ++i)
	{
		if (mLinkDOFStart[i] < 0)
			continue;
		dofCount[i] = (mLinks[i].mJointType == EArticulationJointType::Spherical) ? 3 : 1;
	}
	// NOTE: per-DOF world axes/joint points are not stored in DynLink; the caller
	// (Step) computed them in PropagateDynamics. To keep this solver self-contained
	// and const-correct we recompute them here with a zero-velocity FK pass, exactly
	// like ComputeMassMatrix does (axes depend only on q, not on qd).
	Array<Vec3> dofAxisWorld(n, Vec3::sZero());
	Array<Vec3> dofJointWorld(n, Vec3::sZero());
	{
		Array<Mat44> linkRot(numLinks, Mat44::sIdentity());
		Array<Vec3> linkCom(numLinks, Vec3::sZero());
		for (uint i = 1; i < numLinks; ++i)
		{
			const ArticulatedLink &link = mLinks[i];
			int parent = link.mParent;
			if (parent < 0)
				continue;
			Mat44 parentRot = linkRot[uint(parent)];
			Vec3 jointParentW = linkCom[uint(parent)] + parentRot.Multiply3x3(link.mParentAnchor);
			int dofStart = mLinkDOFStart[i];
			Mat44 jointRot = Mat44::sIdentity();
			Mat44 frameRot = parentRot;
			if (dofStart >= 0 && link.mJointType != EArticulationJointType::Prismatic)
			{
				uint subCount = link.mJointType == EArticulationJointType::Spherical ? 3 : 1;
				for (uint s = 0; s < subCount; ++s)
				{
					uint dofIdx = uint(dofStart) + s;
					Vec3 localAxis = link.mJointType == EArticulationJointType::Spherical
						? (s == 0 ? Vec3::sAxisX() : (s == 1 ? Vec3::sAxisY() : Vec3::sAxisZ())) : link.mAxis;
					dofAxisWorld[dofIdx] = frameRot.Multiply3x3(localAxis);
					dofJointWorld[dofIdx] = jointParentW;
					Mat44 subRot = Mat44::sRotation(localAxis, mQ[dofIdx]);
					jointRot = jointRot.Multiply3x3(subRot);
					frameRot = frameRot.Multiply3x3(subRot);
				}
			}
			else if (dofStart >= 0 && link.mJointType == EArticulationJointType::Prismatic)
			{
				dofAxisWorld[uint(dofStart)] = parentRot.Multiply3x3(link.mAxis);
			}
			Mat44 childRot = parentRot.Multiply3x3(jointRot);
			Vec3 axialOffset = Vec3::sZero();
			if (link.mJointType == EArticulationJointType::Prismatic && dofStart >= 0)
				axialOffset = dofAxisWorld[uint(dofStart)] * mQ[uint(dofStart)];
			Vec3 jc = jointParentW + axialOffset;
			if (dofStart >= 0)
			{
				uint subCount = link.mJointType == EArticulationJointType::Spherical ? 3 : 1;
				for (uint s = 0; s < subCount; ++s)
					dofJointWorld[uint(dofStart) + s] = jc;
			}
			linkRot[i] = childRot;
			linkCom[i] = jc - childRot.Multiply3x3(link.mChildAnchor);
		}
		// Fill motion subspaces now that axes are known.
		for (uint i = 1; i < numLinks; ++i)
		{
			uint nd = dofCount[i];
			if (nd == 0)
				continue;
			int start = mLinkDOFStart[i];
			subspace[i].resize(6 * nd, 0.0f);
			for (uint k = 0; k < nd; ++k)
			{
				uint dofIdx = uint(start) + k;
				Vec3 ang = Vec3::sZero();
				Vec3 lin = Vec3::sZero();
				if (mDOFs[dofIdx].mIsPrismatic)
				{
					lin = dofAxisWorld[dofIdx];
				}
				else
				{
					ang = dofAxisWorld[dofIdx];
					lin = ang.Cross(inDyn[i].mCom - dofJointWorld[dofIdx]);
				}
				subspace[i][size_t(0) * nd + k] = ang.GetX();
				subspace[i][size_t(1) * nd + k] = ang.GetY();
				subspace[i][size_t(2) * nd + k] = ang.GetZ();
				subspace[i][size_t(3) * nd + k] = lin.GetX();
				subspace[i][size_t(4) * nd + k] = lin.GetY();
				subspace[i][size_t(5) * nd + k] = lin.GetZ();
			}
		}
	}

	auto mulMatVec6 = [](const SpatialMat6 &m, const float *v, float *out) {
		for (int i = 0; i < 6; ++i)
		{
			float s = 0.0f;
			for (int j = 0; j < 6; ++j)
				s += sAt(m, i, j) * v[j];
			out[i] = s;
		}
	};

	// --- Backward pass: articulated inertias IA_i and bias forces pA_i ---
	// Condensed subtree equation: IA_i * (a_i - a_i^bias) + pA_i = F_i^above,
	// with pA_i^(0) = I_i a_i^bias + (w x I w, 0)_i - (0, m_i g).
	Array<SpatialMat6> articulatedInertia(numLinks);
	Array<Array<float>> biasForce(numLinks); // 6-vectors
	// Per-link forward-pass data computed in backward pass.
	Array<Array<float>> jointD(numLinks);     // D_c = S^T IA S (nd x nd), empty for fixed links
	Array<Array<float>> jointStIA(numLinks);  // W_c = S^T IA_c (nd x 6)
	Array<Array<float>> jointStP(numLinks);   // S^T pA_c (nd)

	for (uint i = 0; i < numLinks; ++i)
	{
		articulatedInertia[i].resize(36); std::fill(articulatedInertia[i].begin(), articulatedInertia[i].end(), 0.0f);
		biasForce[i].resize(6); std::fill(biasForce[i].begin(), biasForce[i].end(), 0.0f);
		if (i == 0)
			continue; // fixed base: no own inertia/bias
		const ArticulatedLink &link = mLinks[i];
		articulatedInertia[i] = sBodyInertia(link, inDyn[i].mRot);
		// I_i * a_i^bias
		float aBias[6] = { inDyn[i].mAlphaBias.GetX(), inDyn[i].mAlphaBias.GetY(), inDyn[i].mAlphaBias.GetZ(),
			inDyn[i].mAccBiasCom.GetX(), inDyn[i].mAccBiasCom.GetY(), inDyn[i].mAccBiasCom.GetZ() };
		float ia[6];
		mulMatVec6(articulatedInertia[i], aBias, ia);
		Vec3 iw = sInertiaTimes(link, inDyn[i].mRot, inDyn[i].mW);
		Vec3 coriolis = inDyn[i].mW.Cross(iw);
		biasForce[i][0] = ia[0] + coriolis.GetX();
		biasForce[i][1] = ia[1] + coriolis.GetY();
		biasForce[i][2] = ia[2] + coriolis.GetZ();
		biasForce[i][3] = ia[3] - link.mMass * mGravity.GetX();
		biasForce[i][4] = ia[4] - link.mMass * mGravity.GetY();
		biasForce[i][5] = ia[5] - link.mMass * mGravity.GetZ();
	}

	for (uint ii = numLinks; ii-- > 0;)
	{
		uint i = ii;
		for (uint c : children[i])
		{
			Vec3 d = inDyn[c].mCom - inDyn[i].mCom;
			SpatialMat6 t = sTransferMatrix(d);          // T_{i->c}
			SpatialMat6 tTransposed = sTranspose6(t);    // G = T^T (force transfer c -> i)
			SpatialMat6 &iaC = articulatedInertia[c];
			const Array<float> &pC = biasForce[c];
			uint nd = dofCount[c];

			if (nd == 0)
			{
				// Fixed joint: rigidly merge child subtree.
				SpatialMat6 merged = sMul6(sMul6(tTransposed, iaC), t);
				for (int k = 0; k < 36; ++k)
					articulatedInertia[i][size_t(k)] += merged[size_t(k)];
				for (int r = 0; r < 6; ++r)
				{
					float s = 0.0f;
					for (int col = 0; col < 6; ++col)
						s += sAt(tTransposed, r, col) * pC[size_t(col)];
					biasForce[i][size_t(r)] += s;
				}
				continue;
			}

			const Array<float> &S = subspace[c];
			auto sAtS = [&](int r, uint col) { return S[size_t(r) * nd + col]; };
			// U = IA_c S (6 x nd), D = S^T U (nd x nd), W = S^T IA_c (nd x 6)
			Array<float> U(6 * nd, 0.0f);
			for (uint col = 0; col < nd; ++col)
				for (int r = 0; r < 6; ++r)
				{
					float s = 0.0f;
					for (int k = 0; k < 6; ++k)
						s += sAt(iaC, r, k) * sAtS(k, col);
					U[size_t(r) * nd + col] = s;
				}
			Array<float> Dmat(nd * nd, 0.0f);
			for (uint a = 0; a < nd; ++a)
				for (uint b = 0; b < nd; ++b)
				{
					float s = 0.0f;
					for (int r = 0; r < 6; ++r)
						s += sAtS(r, a) * U[size_t(r) * nd + b];
					Dmat[a * nd + b] = s;
				}
			Array<float> W(nd * 6, 0.0f);
			for (uint a = 0; a < nd; ++a)
				for (int col = 0; col < 6; ++col)
				{
					float s = 0.0f;
					for (int r = 0; r < 6; ++r)
						s += sAtS(r, a) * sAt(iaC, r, col);
					W[a * 6 + size_t(col)] = s;
				}
			// StP = S^T pA_c
			Array<float> StP(nd, 0.0f);
			for (uint a = 0; a < nd; ++a)
			{
				float s = 0.0f;
				for (int r = 0; r < 6; ++r)
					s += sAtS(r, a) * pC[size_t(r)];
				StP[a] = s;
			}
			jointD[c] = Dmat;
			jointStIA[c] = W;
			jointStP[c] = StP;

			// Solve D * X = U^T (nd x 6) and D * tvec = tau_c - StP.
			int start = mLinkDOFStart[c];
			Array<float> rhsT(nd);
			for (uint a = 0; a < nd; ++a)
				rhsT[a] = inTau[uint(start) + a] - StP[a];
			Array<float> Dwork = Dmat;
			Array<float> tvec = rhsT;
			bool okT = sSolveLinear(Dwork, tvec, nd);
			if (!okT)
			{
				tvec.resize(nd);
				std::fill(tvec.begin(), tvec.end(), 0.0f);
			}
			// X stored as nd x 6 row-major: solve per column of U^T.
			Array<float> X(nd * 6, 0.0f);
			for (int col = 0; col < 6; ++col)
			{
				Array<float> Dw = Dmat;
				Array<float> rhs(nd);
				for (uint a = 0; a < nd; ++a)
					rhs[a] = U[size_t(col) * nd + a]; // (U^T)[a][col] = U[col][a]
				if (!sSolveLinear(Dw, rhs, nd))
				{
					// Singular D (e.g. massless link): no elimination
					// correction for this column; rhs holds partially
					// eliminated garbage after a failed solve, so zero it.
					rhs.resize(nd);
					std::fill(rhs.begin(), rhs.end(), 0.0f);
				}
				for (uint a = 0; a < nd; ++a)
					X[a * 6 + size_t(col)] = rhs[a];
			}
			// Correction = IA_c - U * X  (6x6). Note U*D^{-1}*U^T = U * X since X = D^{-1} U^T.
			SpatialMat6 correction = iaC;
			for (int r = 0; r < 6; ++r)
				for (int col = 0; col < 6; ++col)
				{
					float s = 0.0f;
					for (uint a = 0; a < nd; ++a)
						s += U[size_t(r) * nd + a] * X[a * 6 + size_t(col)];
					sAt(correction, r, col) -= s;
				}
			SpatialMat6 merged = sMul6(sMul6(tTransposed, correction), t);
			for (int k = 0; k < 36; ++k)
				articulatedInertia[i][size_t(k)] += merged[size_t(k)];

			// pA_i += G * (pA_c + U * tvec)
			float adjustment[6];
			for (int r = 0; r < 6; ++r)
			{
				float s = pC[size_t(r)];
				for (uint a = 0; a < nd; ++a)
					s += U[size_t(r) * nd + a] * tvec[a];
				adjustment[r] = s;
			}
			for (int r = 0; r < 6; ++r)
			{
				float s = 0.0f;
				for (int col = 0; col < 6; ++col)
					s += sAt(tTransposed, r, col) * adjustment[col];
				biasForce[i][size_t(r)] += s;
			}
		}
	}

	// --- Forward pass: qdd by substitution, top-down (parents have smaller indices) ---
	Array<Array<float>> deltaA(numLinks); // per link: a_i - a_i^bias (6-vectors)
	for (uint i = 0; i < numLinks; ++i)
	{
		deltaA[i].resize(6);
		std::fill(deltaA[i].begin(), deltaA[i].end(), 0.0f);
	}
	for (uint i = 1; i < numLinks; ++i)
	{
		int parent = mLinks[i].mParent;
		if (parent < 0)
			continue;
		Vec3 d = inDyn[i].mCom - inDyn[uint(parent)].mCom;
		SpatialMat6 t = sTransferMatrix(d);
		float parentDelta[6];
		for (int r = 0; r < 6; ++r)
			parentDelta[r] = deltaA[uint(parent)][size_t(r)];
		float tDelta[6];
		mulMatVec6(t, parentDelta, tDelta);
		uint nd = dofCount[i];
		float qddLink[3] = { 0.0f, 0.0f, 0.0f };
		if (nd > 0)
		{
			int start = mLinkDOFStart[i];
			Array<float> rhs(nd);
			for (uint a = 0; a < nd; ++a)
			{
				float s = 0.0f;
				for (int col = 0; col < 6; ++col)
					s += jointStIA[i][a * 6 + size_t(col)] * tDelta[col];
				rhs[a] = inTau[uint(start) + a] - jointStP[i][a] - s;
			}
			Array<float> Dw = jointD[i];
			bool ok = sSolveLinear(Dw, rhs, nd);
			if (!ok)
			{
				rhs.resize(nd);
				std::fill(rhs.begin(), rhs.end(), 0.0f);
			}
			for (uint a = 0; a < nd; ++a)
			{
				qddLink[a] = rhs[a];
				outQdd[uint(start) + a] = rhs[a];
			}
		}
		// deltaA_i = T * deltaA_parent + S * qdd_i
		for (int r = 0; r < 6; ++r)
			deltaA[i][size_t(r)] = tDelta[r];
		if (nd > 0)
		{
			const Array<float> &S = subspace[i];
			for (uint a = 0; a < nd; ++a)
				for (int r = 0; r < 6; ++r)
					deltaA[i][size_t(r)] += S[size_t(r) * nd + a] * qddLink[a];
		}
	}
}

void ArticulatedSystem::CollideLinksWithBodies(const Array<DynLink> &inDyn, const Array<Vec3> &inDofAxisWorld, const Array<Vec3> &inDofJointWorld, float inDeltaTime)
{
	if (!mPhysicsSystem || mLinks.empty())
		return;
	if (!mLinkQuerySphere)
		mLinkQuerySphere = new SphereShape(1.0f);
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
	AllHitCollisionCollector<CollideShapeCollector> collector;

	// ---- Contact detection (unchanged): per-link sphere queries. ----
	struct Contact
	{
		uint			mLink = 0;
		Vec3			mPoint = Vec3::sZero();		///< Contact point on the link (world)
		Vec3			mNormal = Vec3::sZero();	///< From body toward link point (world)
		float			mDepth = 0.0f;
		BodyID			mBodyID;
		int				mSnapIndex = -1;
		// Solver preparation (two-way path)
		Array<Vec3>		mJacV;						///< Per-DOF point Jacobian vectors (world)
		Array<float>	mRowN, mMinvN;				///< Normal row and M^-1 * row
		Array<float>	mRowT, mMinvT;				///< Tangent row and M^-1 * row
		Vec3			mR = Vec3::sZero();			///< Point relative to body COM
		Vec3			mTangent = Vec3::sZero();
		bool			mHasFriction = false;
		float			mKnLink = 0.0f, mKnBody = 0.0f, mKn = 0.0f;
		float			mKt = 0.0f;
		float			mBiasVel = 0.0f, mRestVel = 0.0f;
		bool			mHasRestitution = false;
		float			mFrictionMu = 0.0f;
		float			mLambdaN = 0.0f;			///< Accumulated normal impulse on link (>= 0)
		float			mLambdaT = 0.0f;			///< Accumulated friction impulse on link along -tangent
		bool			mActive = false;
	};
	Array<Contact> contacts;
	for (uint i = 1; i < mLinks.size(); ++i)
	{
		const ArticulatedLink &link = mLinks[i];
		if (link.mCollisionRadius <= 0.0f)
			continue;
		Vec3 center = inDyn[i].mCom + inDyn[i].mRot.Multiply3x3(link.mCollisionSphereCenter);
		collector.Reset();
		query.CollideShape(mLinkQuerySphere, Vec3::sReplicate(link.mCollisionRadius), RMat44::sTranslation(RVec3(center)), collideSettings, RVec3::sZero(), collector, bpFilter, objectFilter, bodyFilter, shapeFilter);
		for (const CollideShapeResult &hit : collector.mHits)
		{
			if (hit.mPenetrationDepth <= 0.0f || hit.mBodyID2 == BodyID())
				continue;
			Vec3 axis = hit.mPenetrationAxis;
			float axisLength = axis.Length();
			if (axisLength < 1e-8f)
				continue;
			Contact c;
			c.mLink = i;
			c.mPoint = hit.mContactPointOn1;
			c.mNormal = -axis / axisLength; // from body toward the link point
			c.mDepth = hit.mPenetrationDepth;
			c.mBodyID = hit.mBodyID2;
			contacts.push_back(c);
		}
	}
	if (contacts.empty())
		return;

	// ---- Body snapshots (sensors dropped). Working velocities are updated
	// analytically as impulses are applied; totals applied at the end. ----
	struct BodySnap
	{
		BodyID			mBodyID;
		bool			mIsDynamic = false;
		Quat			mRotation = Quat::sIdentity();
		RVec3			mPosition = RVec3::sZero();
		Vec3			mCenterOfMass = Vec3::sZero();
		Mat44			mInvInertiaWorld = Mat44::sZero();
		float			mInvMass = 0.0f;
		float			mFriction = 0.0f;
		float			mRestitution = 0.0f;
		Vec3			mLinVel = Vec3::sZero();	///< Working velocity (updated during solve)
		Vec3			mAngVel = Vec3::sZero();
		Vec3			mAccumLinImpulse = Vec3::sZero();
		Vec3			mAccumAngImpulse = Vec3::sZero();
	};
	Array<BodySnap> snaps;
	auto findOrAddSnap = [&](BodyID inBodyID) -> int
	{
		for (uint s = 0; s < snaps.size(); ++s)
			if (snaps[s].mBodyID == inBodyID)
				return int(s);
		BodySnap snap;
		snap.mBodyID = inBodyID;
		{
			BodyLockRead lock(lockInterface, inBodyID);
			const Body *body = &lock.GetBody();
			if (!body || body->IsSensor())
				return -1; // sensors are ignored
			snap.mIsDynamic = body->GetMotionType() == EMotionType::Dynamic;
			snap.mRotation = body->GetRotation();
			snap.mPosition = body->GetPosition();
			snap.mCenterOfMass = Vec3(body->GetCenterOfMassPosition());
			snap.mFriction = body->GetFriction();
			snap.mRestitution = body->GetRestitution();
			const MotionProperties *mp = body->GetMotionPropertiesUnchecked();
			if (mp && body->GetMotionType() != EMotionType::Static)
			{
				snap.mLinVel = mp->GetLinearVelocity();
				snap.mAngVel = mp->GetAngularVelocity();
				snap.mInvMass = snap.mIsDynamic ? mp->GetInverseMassUnchecked() : 0.0f;
				if (snap.mIsDynamic)
					snap.mInvInertiaWorld = mp->GetInverseInertiaForRotation(Mat44::sRotation(snap.mRotation));
			}
		}
		snaps.push_back(snap);
		return int(snaps.size() - 1);
	};
	uint writeIndex = 0;
	for (uint i = 0; i < contacts.size(); ++i)
	{
		Contact &c = contacts[i];
		int snapIndex = findOrAddSnap(c.mBodyID);
		if (snapIndex < 0)
			continue;
		c.mSnapIndex = snapIndex;
		contacts[writeIndex++] = c;
	}
	contacts.resize(writeIndex);
	if (contacts.empty())
		return;
	mLastLinkContactCount = uint(contacts.size());

	const uint n = mNumDOFs;

	// ---- Two-way path preparation: dense mass matrix (factorized once).
	// Accelerations still come from the selected solver; the factorization
	// is only used for contact effective masses and generalized impulses.
	Array<float> lu;
	Array<int> pivots;
	bool twoWay = false;
	if (n > 0 && n <= 256)
	{
		Array<float> massMatrix;
		ComputeMassMatrix(massMatrix);
		lu = massMatrix;
		twoWay = sFactorizeLU(lu, n, pivots);
	}

	if (!twoWay)
	{
		// Legacy one-way projection (very large systems or singular mass
		// matrix): bodies are not pushed. Kept from the original Phase-2.4
		// implementation so link collision never regresses to nothing.
		for (const Contact &c : contacts)
		{
			Array<float> row(n, 0.0f);
			float jjT = 0.0f;
			float jacNormSq = 0.0f;
			for (uint k = 0; k < n; ++k)
			{
				const DOFInfo &dof = mDOFs[k];
				if (!DescendantOrSelf(c.mLink, dof.mLink))
					continue;
				Vec3 jv = dof.mIsPrismatic ? inDofAxisWorld[k] : inDofAxisWorld[k].Cross(c.mPoint - inDofJointWorld[k]);
				row[k] = c.mNormal.Dot(jv);
				jjT += row[k] * row[k];
				jacNormSq += jv.LengthSq();
			}
			if (jjT < 1e-12f)
				continue;
			// Graze guard: if the contact normal is nearly perpendicular to
			// every achievable point velocity (e.g. sphere pole on a revolute
			// link), the generalized correction is ill-conditioned and would
			// inject energy; skip this contact (geometry rotates out of the
			// graze naturally).
			if (std::sqrt(jjT) < 0.1f * std::sqrt(jacNormSq))
				continue;
			float corr = c.mDepth * 0.5f / jjT;
			for (uint k = 0; k < n; ++k)
				mQ[k] += row[k] * corr;
			float vn = 0.0f;
			for (uint k = 0; k < n; ++k)
				vn += row[k] * mQd[k];
			if (vn < 0.0f)
			{
				float impulse = -vn * (1.0f + mLinkCollisionRestitution) / jjT;
				for (uint k = 0; k < n; ++k)
					mQd[k] += row[k] * impulse;
			}
		}
		return;
	}

	// Coupler-consistent solver constants.
	constexpr float cSlop = 0.001f;
	constexpr float cBaumgarte = 0.2f;
	// Lower than the particle coupler's 10 m/s: generalized coordinates can
	// amplify a separation-velocity target (delta_qd ~ target / J_n), so a
	// deep spawn overlap must not fling the articulation.
	constexpr float cMaxBiasVel = 3.0f;
	constexpr float cRestitutionThreshold = 1.0f;
	constexpr float cPositionCorrection = 0.5f;
	const float invDt = inDeltaTime > 0.0f ? 1.0f / inDeltaTime : 0.0f;

	auto solveMinv = [&](const Array<float> &inRow) -> Array<float>
	{
		Array<float> x = inRow;
		sSolveLU(lu, pivots, n, x.data());
		return x;
	};
	auto bodyInvEffMass = [](const BodySnap &inSnap, Vec3Arg inR, Vec3Arg inDir) -> float
	{
		if (!inSnap.mIsDynamic)
			return 0.0f;
		Vec3 ang = inSnap.mInvInertiaWorld.Multiply3x3(inR.Cross(inDir));
		return inSnap.mInvMass + inDir.Dot(ang.Cross(inR));
	};

	for (Contact &c : contacts)
	{
		const BodySnap &snap = snaps[c.mSnapIndex];
		c.mJacV.resize(n, Vec3::sZero());
		c.mRowN.resize(n, 0.0f);
		for (uint k = 0; k < n; ++k)
		{
			const DOFInfo &dof = mDOFs[k];
			if (!DescendantOrSelf(c.mLink, dof.mLink))
				continue;
			Vec3 jv = dof.mIsPrismatic ? inDofAxisWorld[k] : inDofAxisWorld[k].Cross(c.mPoint - inDofJointWorld[k]);
			c.mJacV[k] = jv;
			c.mRowN[k] = c.mNormal.Dot(jv);
		}
		c.mMinvN = solveMinv(c.mRowN);
		c.mKnLink = 0.0f;
		for (uint k = 0; k < n; ++k)
			c.mKnLink += c.mRowN[k] * c.mMinvN[k];
		c.mR = c.mPoint - snap.mCenterOfMass;
		c.mKnBody = bodyInvEffMass(snap, c.mR, c.mNormal);
		c.mKn = c.mKnLink + c.mKnBody;
		if (!std::isfinite(c.mKn) || c.mKn < 1e-12f)
			continue; // cannot move along the normal; leave unresolved
		// Graze guard: if neither side has meaningful inverse effective mass
		// along the normal (static body + link geometry insensitive to qd,
		// e.g. sphere pole on a revolute link), the generalized response is
		// ill-conditioned (corrections scale as 1/|J_n|) and would inject
		// energy; skip the contact. When only the link side is insensitive
		// (knLink ~ 0, e.g. prismatic axis perpendicular to the normal) the
		// body-side response is still well-posed and proceeds.
		if (c.mKnLink < 1e-3f && c.mKnBody < 1e-3f)
			continue;

		Vec3 vBodyPoint = snap.mLinVel + snap.mAngVel.Cross(c.mR);
		Vec3 vLinkPoint = Vec3::sZero();
		for (uint k = 0; k < n; ++k)
			vLinkPoint += c.mJacV[k] * mQd[k];
		Vec3 vRel = vLinkPoint - vBodyPoint;
		float vn0 = c.mNormal.Dot(vRel);

		float e = std::max(mLinkCollisionRestitution, snap.mRestitution);
		if (vn0 < -cRestitutionThreshold && e > 0.0f)
		{
			c.mHasRestitution = true;
			c.mRestVel = -e * vn0;
		}
		float pen = std::max(0.0f, c.mDepth - cSlop);
		c.mBiasVel = std::min(pen * cBaumgarte * invDt, cMaxBiasVel);

		// Friction tangent: direction of relative tangential motion.
		Vec3 vtVec = vRel - c.mNormal * vn0;
		float vtLen = vtVec.Length();
		c.mFrictionMu = std::sqrt(std::max(0.0f, mLinkCollisionFriction) * std::max(0.0f, snap.mFriction));
		if (vtLen > 1e-9f && c.mFrictionMu > 0.0f)
		{
			c.mTangent = vtVec / vtLen;
			c.mRowT.resize(n, 0.0f);
			for (uint k = 0; k < n; ++k)
				c.mRowT[k] = c.mTangent.Dot(c.mJacV[k]);
			c.mMinvT = solveMinv(c.mRowT);
			float ktLink = 0.0f;
			for (uint k = 0; k < n; ++k)
				ktLink += c.mRowT[k] * c.mMinvT[k];
			float ktBody = bodyInvEffMass(snap, c.mR, c.mTangent);
			// Same graze criterion as the normal direction.
			if (ktLink >= 1e-3f || ktBody >= 1e-3f)
			{
				float kt = ktLink + ktBody;
				if (kt > 1e-12f && std::isfinite(kt))
			{
					c.mKt = kt;
					c.mHasFriction = true;
				}
			}
		}
		c.mActive = true;
	}

	// Positional correction, split by inverse-effective-mass shares.
	for (const Contact &c : contacts)
	{
		if (!c.mActive)
			continue;
		const BodySnap &snap = snaps[c.mSnapIndex];
		float corrTotal = std::max(0.0f, c.mDepth - cSlop) * cPositionCorrection;
		if (corrTotal <= 0.0f)
			continue;
		if (c.mKnLink > 1e-12f)
		{
			float alpha = corrTotal * (c.mKnLink / c.mKn) / c.mKnLink;
			for (uint k = 0; k < n; ++k)
				mQ[k] += c.mMinvN[k] * alpha;
		}
		if (snap.mIsDynamic && c.mKnBody > 0.0f)
		{
			float corrBody = corrTotal * (c.mKnBody / c.mKn);
			RVec3 newPos = snap.mPosition - RVec3(c.mNormal * corrBody);
			bodyInterface.SetPosition(snap.mBodyID, newPos, EActivation::Activate);
		}
	}

	auto linkPointVelocity = [&](const Contact &inC) -> Vec3
	{
		Vec3 v = Vec3::sZero();
		for (uint k = 0; k < n; ++k)
			if (mQd[k] != 0.0f)
				v += inC.mJacV[k] * mQd[k];
		return v;
	};
	auto applyBodyImpulse = [&](BodySnap &inSnap, const Contact &inC, Vec3Arg inImpulseOnBody)
	{
		if (!inSnap.mIsDynamic)
			return;
		inSnap.mAccumLinImpulse += inImpulseOnBody;
		Vec3 angImpulse = inC.mR.Cross(inImpulseOnBody);
		inSnap.mAccumAngImpulse += angImpulse;
		inSnap.mLinVel += inImpulseOnBody * inSnap.mInvMass;
		inSnap.mAngVel += inSnap.mInvInertiaWorld.Multiply3x3(angImpulse);
	};

	// Sequential impulses (normal + friction). Link receives +lambdaN along
	// the normal row and -lambdaT along the tangent row; the body receives
	// exactly the opposite impulses.
	constexpr int cNumIterations = 3;
	for (int iter = 0; iter < cNumIterations; ++iter)
	{
		for (Contact &c : contacts)
		{
			if (!c.mActive)
				continue;
			BodySnap &snap = snaps[c.mSnapIndex];
			Vec3 vBody = snap.mLinVel + snap.mAngVel.Cross(c.mR);
			Vec3 vRel = linkPointVelocity(c) - vBody;
			float vn = c.mNormal.Dot(vRel);
			float target = c.mBiasVel;
			if (c.mHasRestitution)
				target = std::max(target, c.mRestVel);
			float dLambda = (target - vn) / c.mKn;
			float newLambda = std::max(0.0f, c.mLambdaN + dLambda);
			dLambda = newLambda - c.mLambdaN;
			c.mLambdaN = newLambda;
			if (dLambda != 0.0f)
			{
				for (uint k = 0; k < n; ++k)
					mQd[k] += c.mMinvN[k] * dLambda;
				applyBodyImpulse(snap, c, -c.mNormal * dLambda);
			}

			if (c.mHasFriction && c.mLambdaN > 0.0f)
			{
				vBody = snap.mLinVel + snap.mAngVel.Cross(c.mR);
				vRel = linkPointVelocity(c) - vBody;
				float vt = c.mTangent.Dot(vRel);
				float maxFriction = c.mFrictionMu * c.mLambdaN;
				float dLambdaT = vt / c.mKt;
				float newLambdaT = Clamp(c.mLambdaT + dLambdaT, -maxFriction, maxFriction);
				dLambdaT = newLambdaT - c.mLambdaT;
				c.mLambdaT = newLambdaT;
				if (dLambdaT != 0.0f)
				{
					for (uint k = 0; k < n; ++k)
						mQd[k] -= c.mMinvT[k] * dLambdaT;
					applyBodyImpulse(snap, c, c.mTangent * dLambdaT);
				}
			}
		}
	}

	// Apply accumulated body impulses once.
	for (const BodySnap &snap : snaps)
	{
		if (!snap.mIsDynamic)
			continue;
		if (snap.mAccumLinImpulse != Vec3::sZero())
			bodyInterface.AddImpulse(snap.mBodyID, snap.mAccumLinImpulse);
		if (snap.mAccumAngImpulse != Vec3::sZero())
			bodyInterface.AddAngularImpulse(snap.mBodyID, snap.mAccumAngImpulse);
	}
}

JPH_NAMESPACE_END
