// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/Shape/SDFShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/CollisionDispatch.h>
#include <Jolt/Physics/Collision/TransformedShape.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/CollidePointResult.h>
#include <Jolt/Physics/Collision/CollideSoftBodyVertexIterator.h>
#include <Jolt/ObjectStream/TypeDeclarations.h>
#include <Jolt/Core/StreamIn.h>
#include <Jolt/Core/StreamOut.h>
#include <Jolt/Core/Profiler.h>
#include <cmath>

#ifdef JPH_DEBUG_RENDERER
	#include <Jolt/Renderer/DebugRenderer.h>
#endif

JPH_NAMESPACE_BEGIN

// ------------------------------------------------------------------ Settings

JPH_IMPLEMENT_SERIALIZABLE_VIRTUAL(SDFShapeSettings)
{
	JPH_ADD_BASE_CLASS(SDFShapeSettings, ShapeSettings)

	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mBoundsMin)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mBoundsMax)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mCellSize)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mDimX)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mDimY)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mDimZ)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mValues)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mCenterOfMass)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mDensity)
}

SDFShapeSettings::SDFShapeSettings(const SignedDistanceField *inField, float inDensity) : mDensity(inDensity)
{
	SetField(inField);
}

void SDFShapeSettings::SetField(const SignedDistanceField *inField)
{
	mValues.clear();
	mDimX = mDimY = mDimZ = 0;
	mCellSize = 0.0f;
	mBoundsMin = Vec3::sZero();
	mBoundsMax = Vec3::sZero();
	if (!inField || !inField->IsValid())
		return;
	mBoundsMin = inField->GetBounds().mMin;
	mBoundsMax = inField->GetBounds().mMax;
	mCellSize = inField->GetCellSize();
	mDimX = inField->GetDimension(0);
	mDimY = inField->GetDimension(1);
	mDimZ = inField->GetDimension(2);
	mValues = inField->GetValues();
	mCenterOfMass = inField->GetBounds().GetCenter();
}

Ref<SignedDistanceField> SDFShapeSettings::GetField() const
{
	if (mValues.empty() || mCellSize <= 0.0f || mDimX == 0 || mDimY == 0 || mDimZ == 0)
		return nullptr;
	Ref<SignedDistanceField> field = new SignedDistanceField;
	uint32 dims[3] = { mDimX, mDimY, mDimZ };
	if (!field->SetRawData(AABox(mBoundsMin, mBoundsMax), mCellSize, dims, mValues.data(), mValues.size()))
		return nullptr;
	return field;
}

ShapeSettings::ShapeResult SDFShapeSettings::Create() const
{
	if (mCachedResult.IsEmpty())
	{
		// If the caller assigned a field via the convenience constructor the raw
		// attributes are already populated; GetField() reconstructs from them.
		Ref<Shape> shape = new SDFShape(*this, mCachedResult);
		if (mCachedResult.HasError())
			return mCachedResult;
	}
	return mCachedResult;
}

// ------------------------------------------------------------------ SDFShape

SDFShape::SDFShape(const SDFShapeSettings &inSettings, ShapeResult &outResult) :
	Shape(EShapeType::Mesh, EShapeSubType::User1, inSettings, outResult)
{
	mField = inSettings.GetField();
	mCenterOfMass = inSettings.mCenterOfMass;
	ComputeCachedProperties(inSettings.mDensity);
	outResult.Set(this);
}

SDFShape::SDFShape(const SignedDistanceField *inField, float inDensity) :
	Shape(EShapeType::Mesh, EShapeSubType::User1)
{
	if (inField)
		mField = Ref<SignedDistanceField>(const_cast<SignedDistanceField *>(inField));
	mCenterOfMass = mField ? mField->GetBounds().GetCenter() : Vec3::sZero();
	ComputeCachedProperties(inDensity);
}

void SDFShape::ComputeCachedProperties(float inDensity)
{
	mVolume = 0.0f;
	mInnerRadius = 0.0f;
	mMassProperties = MassProperties();
	mMassProperties.mMass = 1.0f;
	mMassProperties.mInertia = Mat44::sIdentity();
	if (!mField || !mField->IsValid())
		return;
	const Array<float> &values = mField->GetValues();
	uint32 dx = mField->GetDimension(0), dy = mField->GetDimension(1), dz = mField->GetDimension(2);
	float cell = mField->GetCellSize();
	float cellVol = cell * cell * cell;
	Vec3 origin = mField->GetBounds().mMin;
	double totalMass = 0.0;
	double cxx = 0, cyy = 0, czz = 0, cxy = 0, cxz = 0, cyz = 0;
	float minValue = FLT_MAX;
	uint64 insideCount = 0;
	for (uint z = 0; z < dz; ++z)
		for (uint y = 0; y < dy; ++y)
			for (uint x = 0; x < dx; ++x)
			{
				float v = values[x + dx * (y + dy * z)];
				if (v < minValue)
					minValue = v;
				if (v >= 0.0f)
					continue;
				++insideCount;
				Vec3 p(origin.GetX() + cell * float(x), origin.GetY() + cell * float(y), origin.GetZ() + cell * float(z));
				Vec3 r = p - mCenterOfMass;
				double m = double(inDensity) * cellVol;
				totalMass += m;
				cxx += m * r.GetY() * r.GetY(); cyy += m * r.GetX() * r.GetX(); czz += m * r.GetZ() * r.GetZ();
				// Note: cxx accumulates y^2 etc; mapped to inertia below (Ixx = sum m(y^2+z^2)).
				cxy += m * r.GetX() * r.GetY();
				cxz += m * r.GetX() * r.GetZ();
				cyz += m * r.GetY() * r.GetZ();
			}
	mVolume = float(insideCount) * cellVol;
	mInnerRadius = minValue < 0.0f ? -minValue : 0.0f;
	if (totalMass > 0.0)
	{
		mMassProperties.mMass = float(totalMass);
		// cxx = sum m*y^2, cyy = sum m*x^2, czz = sum m*z^2 (naming above)
		float ixx = float(cxx + czz);
		float iyy = float(cyy + cxx);
		float izz = float(cyy + czz);
		float ixy = float(-cxy), ixz = float(-cxz), iyz = float(-cyz);
		mMassProperties.mInertia = Mat44(Vec4(ixx, ixy, ixz, 0.0f), Vec4(ixy, iyy, iyz, 0.0f), Vec4(ixz, iyz, izz, 0.0f), Vec4(0, 0, 0, 1));
	}
}

AABox SDFShape::GetLocalBounds() const
{
	if (!mField || !mField->IsValid())
		return AABox(Vec3::sZero(), Vec3::sZero());
	AABox b = mField->GetBounds();
	return AABox(b.mMin - mCenterOfMass, b.mMax - mCenterOfMass);
}

Vec3 SDFShape::GetSurfaceNormal([[maybe_unused]] const SubShapeID &inSubShapeID, Vec3Arg inLocalSurfacePosition) const
{
	if (!mField || !mField->IsValid())
		return Vec3::sAxisY();
	return mField->SampleGradient(LocalToField(inLocalSurfacePosition));
}

void SDFShape::GetSubmergedVolume(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale, const Plane &inSurface, float &outTotalVolume, float &outSubmergedVolume, Vec3 &outCenterOfBuoyancy
#ifdef JPH_DEBUG_RENDERER
	, [[maybe_unused]] RVec3Arg inBaseOffset
#endif
	) const
{
	outTotalVolume = 0.0f;
	outSubmergedVolume = 0.0f;
	outCenterOfBuoyancy = Vec3::sZero();
	if (!mField || !mField->IsValid() || mVolume <= 0.0f)
		return;
	float scaleVol = std::fabs(inScale.GetX() * inScale.GetY() * inScale.GetZ());
	outTotalVolume = mVolume * scaleVol;
	const Array<float> &values = mField->GetValues();
	uint32 dx = mField->GetDimension(0), dy = mField->GetDimension(1), dz = mField->GetDimension(2);
	float cell = mField->GetCellSize();
	float cellVol = cell * cell * cell * scaleVol;
	Vec3 origin = mField->GetBounds().mMin;
	// Stride to bound the work to ~250k samples on very large grids.
	uint64 totalNodes = uint64(dx) * dy * dz;
	uint stride = 1;
	(void)totalNodes;
	while ((uint64(dx) / stride + 1) * (uint64(dy) / stride + 1) * (uint64(dz) / stride + 1) > 250000 && stride < 64)
		++stride;
	float submerged = 0.0f;
	DVec3 acc(0, 0, 0);
	for (uint z = 0; z < dz; z += stride)
		for (uint y = 0; y < dy; y += stride)
			for (uint x = 0; x < dx; x += stride)
			{
				float v = values[x + dx * (y + dy * z)];
				if (v >= 0.0f)
					continue;
				Vec3 fieldP(origin.GetX() + cell * float(x), origin.GetY() + cell * float(y), origin.GetZ() + cell * float(z));
				Vec3 localP = fieldP - mCenterOfMass;
				Vec3 worldP = inCenterOfMassTransform * (inScale * localP);
				float dist = inSurface.GetNormal().Dot(worldP) + inSurface.GetConstant();
				if (dist < 0.0f)
				{
					float w = cellVol * float(stride * stride * stride);
					submerged += w;
					acc += DVec3(worldP) * double(w);
				}
			}
	outSubmergedVolume = submerged;
	if (submerged > 0.0f)
		outCenterOfBuoyancy = Vec3(acc / double(submerged));
}

namespace
{
	/// Sphere-marching ray cast against the field in field space.
	/// Returns hit fraction in [0,1] along (origin, direction), or FLT_MAX on miss.
	/// outHitPointField receives the surface point in field space.
	inline float sMarchRay(const SignedDistanceField &inField, Vec3Arg inOriginField, Vec3Arg inDirectionField, float &outTField)
	{
		float length = inDirectionField.Length();
		if (length <= 0.0f || !inField.IsValid())
			return FLT_MAX;
		Vec3 u = inDirectionField / length;
		float cell = inField.GetCellSize();
		float t = 0.0f;
		float prevT = 0.0f;
		for (int iter = 0; iter < 2048; ++iter)
		{
			Vec3 p = inOriginField + u * t;
			float d = inField.Sample(p);
			if (d <= 0.0f)
			{
				if (iter == 0)
				{
					outTField = 0.0f;
					return 0.0f; // starting inside
				}
				// Bisection between prevT (outside) and t (inside)
				float lo = prevT, hi = t;
				for (int b = 0; b < 40; ++b)
				{
					float mid = 0.5f * (lo + hi);
					if (inField.Sample(inOriginField + u * mid) <= 0.0f)
						hi = mid;
					else
						lo = mid;
				}
				outTField = lo;
				return lo / length;
			}
			if (d > length - t)
				return FLT_MAX; // surface further than remaining ray (Lipschitz-1 bound)
			float step = std::max(d * 0.95f, cell * 0.05f);
			prevT = t;
			t += step;
			if (t > length)
				return FLT_MAX;
		}
		return FLT_MAX;
	}

	inline Vec3 sDivideComponents(Vec3Arg inV, Vec3Arg inScale)
	{
		return Vec3(inV.GetX() / inScale.GetX(), inV.GetY() / inScale.GetY(), inV.GetZ() / inScale.GetZ());
	}

	/// World point -> SDF field space (given SDF COM transform + scale + center of mass offset).
	inline Vec3 sWorldToField(Mat44Arg inCOM, Vec3Arg inScale, Vec3Arg inCenterOfMass, Vec3Arg inWorldPoint, Mat44Arg inInvCOM)
	{
		Vec3 localScaled = inInvCOM * inWorldPoint;
		return sDivideComponents(localScaled, inScale) + inCenterOfMass;
	}
	inline Vec3 sFieldToWorld(Mat44Arg inCOM, Vec3Arg inScale, Vec3Arg inCenterOfMass, Vec3Arg inFieldPoint)
	{
		Vec3 local = inFieldPoint - inCenterOfMass;
		return inCOM * (inScale * local);
	}
	inline Vec3 sFieldDirToWorld(Mat44Arg inCOM, Vec3Arg inScale, Vec3Arg inFieldDir)
	{
		return inCOM.Multiply3x3(inScale * inFieldDir).NormalizedOr(Vec3::sAxisY());
	}

	/// Deepest point of a convex shape (given by its support function in world
	/// directions) inside the SDF, found by support/gradient iteration.
	/// Returns the minimum SDF value found and the field-space point achieving it.
	inline float sFindDeepestPoint(const SignedDistanceField &inField, const ConvexShape::Support *inSupport, Mat44Arg inCOMConvex, Vec3Arg inScaleConvex, Mat44Arg inCOMSDF, Vec3Arg inScaleSDF, Vec3Arg inCenterOfMassSDF, Vec3 &outPointField)
	{
		Mat44 invSDF = inCOMSDF.InversedRotationTranslation();
		auto worldToField = [&](Vec3Arg w) { return sWorldToField(inCOMSDF, inScaleSDF, inCenterOfMassSDF, w, invSDF); };
		auto supportField = [&](Vec3Arg dirWorld) -> Vec3 {
			Vec3 dLocal = sDivideComponents(inCOMConvex.Multiply3x3Transposed(dirWorld), inScaleConvex);
			Vec3 supLocal = inSupport->GetSupport(dLocal);
			Vec3 supWorld = inCOMConvex.GetTranslation() + inCOMConvex.Multiply3x3(inScaleConvex * supLocal);
			return worldToField(supWorld);
		};
		Vec3 p = worldToField(inCOMConvex.GetTranslation());
		float bestD = inField.Sample(p);
		outPointField = p;
		for (int iter = 0; iter < 32; ++iter)
		{
			Vec3 g = inField.SampleGradient(p);
			Vec3 dirWorld = sFieldDirToWorld(inCOMSDF, inScaleSDF, g);
			Vec3 pNew = supportField(-dirWorld);
			float dNew = inField.Sample(pNew);
			if (dNew < bestD)
			{
				bestD = dNew;
				outPointField = pNew;
			}
			if ((pNew - p).LengthSq() < 1e-12f)
				break;
			p = pNew;
		}
		return bestD;
	}

	void sCollideConvexVsSDF(const Shape *inShape1, const Shape *inShape2, Vec3Arg inScale1, Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform1, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector, [[maybe_unused]] const ShapeFilter &inShapeFilter)
	{
		JPH_ASSERT(inShape2->GetSubType() == EShapeSubType::User1);
		const SDFShape *sdfShape = static_cast<const SDFShape *>(inShape2);
		const SignedDistanceField *field = sdfShape->GetField();
		if (!field || !field->IsValid())
			return;
		const ConvexShape *convex = static_cast<const ConvexShape *>(inShape1);
		ConvexShape::SupportBuffer supportBuffer;
		const ConvexShape::Support *support = convex->GetSupportFunction(ConvexShape::ESupportMode::IncludeConvexRadius, supportBuffer, inScale1);

		Vec3 deepestField;
		float d = sFindDeepestPoint(*field, support, inCenterOfMassTransform1, inScale1, inCenterOfMassTransform2, inScale2, sdfShape->GetCenterOfMass(), deepestField);
		float maxSep = inCollideShapeSettings.mMaxSeparationDistance;
		if (d > maxSep)
			return; // separated beyond tolerance (d<0 always reports)

		Vec3 gradField = field->SampleGradient(deepestField);
		Vec3 normalWorld = sFieldDirToWorld(inCenterOfMassTransform2, inScale2, gradField); // from SDF toward convex
		Vec3 surfaceField = deepestField - gradField * d;
		Vec3 cp1 = sFieldToWorld(inCenterOfMassTransform2, inScale2, sdfShape->GetCenterOfMass(), deepestField);
		Vec3 cp2 = sFieldToWorld(inCenterOfMassTransform2, inScale2, sdfShape->GetCenterOfMass(), surfaceField);
		// Penetration axis points from shape1 (convex) to shape2 (SDF): direction to move shape2 out.
		Vec3 penetrationAxis = -normalWorld;
		ioCollector.AddHit(CollideShapeResult(cp1, cp2, penetrationAxis, -d, inSubShapeIDCreator1.GetID(), inSubShapeIDCreator2.GetID(), TransformedShape::sGetBodyID(ioCollector.GetContext())));
	}

	/// Bounding-sphere contact fallback for non-convex partners.
	void sCollideSphereApprox(const Shape *inShape1, const Shape *inShape2, [[maybe_unused]] Vec3Arg inScale1, [[maybe_unused]] Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform1, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector, [[maybe_unused]] const ShapeFilter &inShapeFilter)
	{
		Vec3 c1 = inCenterOfMassTransform1.GetTranslation();
		Vec3 c2 = inCenterOfMassTransform2.GetTranslation();
		auto boundsRadius = [](const Shape *inShape, Vec3Arg inScale) {
			AABox b = inShape->GetLocalBounds();
			float r = b.GetExtent().Length();
			float s = std::max({ std::fabs(inScale.GetX()), std::fabs(inScale.GetY()), std::fabs(inScale.GetZ()) });
			return r * s;
		};
		float r1 = boundsRadius(inShape1, inScale1);
		float r2 = boundsRadius(inShape2, inScale2);
		Vec3 delta = c2 - c1;
		float dist = delta.Length();
		float depth = (r1 + r2) - dist;
		if (depth < -inCollideShapeSettings.mMaxSeparationDistance)
			return;
		Vec3 axis = dist > 1e-12f ? delta / dist : Vec3::sAxisY(); // move shape2 along +axis
		Vec3 cp1 = c1 + axis * r1;
		Vec3 cp2 = c2 - axis * r2;
		if (depth < 0.0f)
		{
			// Separated: closest points on the axis
			cp1 = c1 + axis * r1;
			cp2 = c2 - axis * r2;
		}
		ioCollector.AddHit(CollideShapeResult(cp1, cp2, axis, depth, inSubShapeIDCreator1.GetID(), inSubShapeIDCreator2.GetID(), TransformedShape::sGetBodyID(ioCollector.GetContext())));
	}

	void sCastVsSDF(const ShapeCast &inShapeCast, const ShapeCastSettings &inShapeCastSettings, const Shape *inShape, Vec3Arg inScale, [[maybe_unused]] const ShapeFilter &inShapeFilter, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, CastShapeCollector &ioCollector)
	{
		JPH_ASSERT(inShape->GetSubType() == EShapeSubType::User1);
		const SDFShape *sdfShape = static_cast<const SDFShape *>(inShape);
		const SignedDistanceField *field = sdfShape->GetField();
		if (!field || !field->IsValid())
			return;
		// Bounding sphere radius of the cast shape (exact for spheres).
		AABox castBounds = inShapeCast.mShape->GetLocalBounds();
		float r0 = castBounds.GetExtent().Length();
		float smax = std::max({ std::fabs(inShapeCast.mScale.GetX()), std::fabs(inShapeCast.mScale.GetY()), std::fabs(inShapeCast.mScale.GetZ()) });
		float radiusWorld = r0 * smax + inShapeCastSettings.mExtraConvexRadius;
		// Radius in field space (conservative for non-uniform SDF scale).
		float smin = std::min({ std::fabs(inScale.GetX()), std::fabs(inScale.GetY()), std::fabs(inScale.GetZ()) });
		float radiusField = smin > 0.0f ? radiusWorld / smin : radiusWorld;

		Mat44 invCOM2 = inCenterOfMassTransform2.InversedRotationTranslation();
		Vec3 startWorld = inShapeCast.mCenterOfMassStart.GetTranslation();
		Vec3 startField = sWorldToField(inCenterOfMassTransform2, inScale, sdfShape->GetCenterOfMass(), startWorld, invCOM2);
		Vec3 dirLocal = sDivideComponents(inCenterOfMassTransform2.Multiply3x3Transposed(inShapeCast.mDirection), inScale);

		auto effectiveDist = [&](Vec3Arg p) { return field->Sample(p) - radiusField; };
		float fraction = FLT_MAX;
		Vec3 hitField = startField;
		if (effectiveDist(startField) <= 0.0f)
		{
			fraction = 0.0f;
			hitField = startField;
		}
		else
		{
			float length = dirLocal.Length();
			if (length <= 0.0f)
				return;
			Vec3 u = dirLocal / length;
			float t = 0.0f, prevT = 0.0f;
			float cell = field->GetCellSize();
			for (int iter = 0; iter < 2048; ++iter)
			{
				Vec3 p = startField + u * t;
				float d = effectiveDist(p);
				if (d <= 0.0f)
				{
					float lo = prevT, hi = t;
					for (int b = 0; b < 40; ++b)
					{
						float mid = 0.5f * (lo + hi);
						if (effectiveDist(startField + u * mid) <= 0.0f)
							hi = mid;
						else
							lo = mid;
					}
					fraction = lo / length;
					hitField = startField + u * lo;
					break;
				}
				if (d > length - t)
					return;
				prevT = t;
				t += std::max(d * 0.95f, cell * 0.05f);
				if (t > length)
					return;
			}
			if (fraction == FLT_MAX)
				return;
		}
		if (fraction >= ioCollector.GetEarlyOutFraction())
			return;
		Vec3 gradField = field->SampleGradient(hitField);
		Vec3 normalWorld = sFieldDirToWorld(inCenterOfMassTransform2, inScale, gradField);
		Vec3 surfaceField = hitField - gradField * field->Sample(hitField);
		Vec3 cp2 = sFieldToWorld(inCenterOfMassTransform2, inScale, sdfShape->GetCenterOfMass(), surfaceField);
		Vec3 centerWorld = startWorld + inShapeCast.mDirection * fraction;
		Vec3 cp1 = centerWorld - normalWorld * radiusWorld;
		ShapeCastResult result(fraction, cp1, cp2, normalWorld, false, inSubShapeIDCreator1.GetID(), inSubShapeIDCreator2.GetID(), TransformedShape::sGetBodyID(ioCollector.GetContext()));
		ioCollector.AddHit(result);
	}
}

bool SDFShape::CastRay(const RayCast &inRay, const SubShapeIDCreator &inSubShapeIDCreator, RayCastResult &ioHit) const
{
	if (!mField || !mField->IsValid())
		return false;
	float tField = 0.0f;
	float fraction = sMarchRay(*mField, LocalToField(inRay.mOrigin), inRay.mDirection, tField);
	if (fraction < ioHit.mFraction && fraction != FLT_MAX)
	{
		ioHit.mFraction = fraction;
		ioHit.mSubShapeID2 = inSubShapeIDCreator.GetID();
		return true;
	}
	return false;
}

void SDFShape::CastRay(const RayCast &inRay, const RayCastSettings &inRayCastSettings, const SubShapeIDCreator &inSubShapeIDCreator, CastRayCollector &ioCollector, const ShapeFilter &inShapeFilter) const
{
	if (!mField || !mField->IsValid())
		return;
	if (!inShapeFilter.ShouldCollide(this, inSubShapeIDCreator.GetID()))
		return;
	Vec3 originField = LocalToField(inRay.mOrigin);
	bool startsInside = mField->Sample(originField) < 0.0f;
	float tField = 0.0f;
	float fraction = sMarchRay(*mField, originField, inRay.mDirection, tField);
	if (fraction == FLT_MAX)
		return;
	if (startsInside && !inRayCastSettings.mTreatConvexAsSolid && inRayCastSettings.mBackFaceModeTriangles == EBackFaceMode::IgnoreBackFaces)
		return; // starting inside: no front-face hit (mesh-like default)
	if (fraction >= ioCollector.GetEarlyOutFraction())
		return;
	RayCastResult hit;
	hit.mBodyID = TransformedShape::sGetBodyID(ioCollector.GetContext());
	hit.mFraction = fraction;
	hit.mSubShapeID2 = inSubShapeIDCreator.GetID();
	ioCollector.AddHit(hit);
}

void SDFShape::CollidePoint(Vec3Arg inPoint, const SubShapeIDCreator &inSubShapeIDCreator, CollidePointCollector &ioCollector, const ShapeFilter &inShapeFilter) const
{
	if (!mField || !mField->IsValid())
		return;
	if (!inShapeFilter.ShouldCollide(this, inSubShapeIDCreator.GetID()))
		return;
	if (mField->Sample(LocalToField(inPoint)) < 0.0f)
		ioCollector.AddHit({ TransformedShape::sGetBodyID(ioCollector.GetContext()), inSubShapeIDCreator.GetID() });
}

void SDFShape::CollideSoftBodyVertices(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale, const CollideSoftBodyVertexIterator &inVertices, uint inNumVertices, int inCollidingShapeIndex) const
{
	if (!mField || !mField->IsValid())
		return;
	Mat44 invTransform = inCenterOfMassTransform.InversedRotationTranslation();
	for (CollideSoftBodyVertexIterator v = inVertices, sbv_end = inVertices + inNumVertices; v != sbv_end; ++v)
	{
		if (v.GetInvMass() <= 0.0f)
			continue;
		Vec3 localScaled = invTransform * v.GetPosition(); // scaled COM-relative space
		Vec3 local = sDivideComponents(localScaled, inScale);
		Vec3 fieldP = local + mCenterOfMass;
		float d = mField->Sample(fieldP);
		if (d >= 0.0f)
		{
			// Separated: still report negative penetration for proximity ordering (like box shape)
			Vec3 gradField = mField->SampleGradient(fieldP);
			float penWorld = -d * (gradField * Vec3(std::fabs(inScale.GetX()), std::fabs(inScale.GetY()), std::fabs(inScale.GetZ()))).Length();
			if (v.UpdatePenetration(penWorld))
			{
				Vec3 nWorld = sFieldDirToWorld(inCenterOfMassTransform, inScale, gradField);
				v.SetCollision(Plane::sFromPointAndNormal(v.GetPosition(), nWorld), inCollidingShapeIndex);
			}
			continue;
		}
		Vec3 gradField = mField->SampleGradient(fieldP);
		float penWorld = -d * (gradField * Vec3(std::fabs(inScale.GetX()), std::fabs(inScale.GetY()), std::fabs(inScale.GetZ()))).Length();
		if (v.UpdatePenetration(penWorld))
		{
			Vec3 surfaceField = fieldP - gradField * d;
			Vec3 surfWorld = sFieldToWorld(inCenterOfMassTransform, inScale, mCenterOfMass, surfaceField);
			Vec3 nWorld = sFieldDirToWorld(inCenterOfMassTransform, inScale, gradField);
			v.SetCollision(Plane::sFromPointAndNormal(surfWorld, nWorld), inCollidingShapeIndex);
		}
	}
}

void SDFShape::SaveBinaryState(StreamOut &inStream) const
{
	Shape::SaveBinaryState(inStream);
	inStream.Write(mCenterOfMass);
	float density = 1000.0f;
	if (mMassProperties.mMass > 0.0f && mVolume > 0.0f)
		density = mMassProperties.mMass / mVolume;
	inStream.Write(density);
	if (mField)
		mField->SaveBinaryState(inStream);
	else
	{
		// Write an empty field marker (version + zero cell size) for symmetry
		SignedDistanceField empty;
		empty.SaveBinaryState(inStream);
	}
}

void SDFShape::RestoreBinaryState(StreamIn &inStream)
{
	Shape::RestoreBinaryState(inStream);
	inStream.Read(mCenterOfMass);
	float density = 1000.0f;
	inStream.Read(density);
	mField = new SignedDistanceField;
	if (!mField->RestoreBinaryState(inStream))
		Trace("SDFShape::RestoreBinaryState: invalid SDF data");
	ComputeCachedProperties(density);
}

#ifdef JPH_DEBUG_RENDERER
void SDFShape::Draw(DebugRenderer *inRenderer, RMat44Arg inCenterOfMassTransform, [[maybe_unused]] Vec3Arg inScale, ColorArg inColor, [[maybe_unused]] bool inUseMaterialColors, [[maybe_unused]] bool inDrawWireframe) const
{
	inRenderer->DrawMarker(inCenterOfMassTransform.GetTranslation(), inColor, 0.1f);
}
#endif

void SDFShape::sRegister()
{
	ShapeFunctions &f = ShapeFunctions::sGet(EShapeSubType::User1);
	f.mConstruct = []() -> Shape * { return new SDFShape; };
	f.mColor = Color::sOrange;

	// Convex vs SDF (exact-ish deepest point) + reversed
	for (EShapeSubType s : sConvexSubShapeTypes)
	{
		CollisionDispatch::sRegisterCollideShape(s, EShapeSubType::User1, sCollideConvexVsSDF);
		CollisionDispatch::sRegisterCollideShape(EShapeSubType::User1, s, CollisionDispatch::sReversedCollideShape);
	}
	// Non-convex partners: bounding-sphere approximation in both orders
	for (EShapeSubType s : sAllSubShapeTypes)
	{
		if (s == EShapeSubType::User1)
			continue;
		bool isConvex = false;
		for (EShapeSubType c : sConvexSubShapeTypes)
			if (c == s)
				isConvex = true;
		if (!isConvex)
		{
			CollisionDispatch::sRegisterCollideShape(s, EShapeSubType::User1, sCollideSphereApprox);
			CollisionDispatch::sRegisterCollideShape(EShapeSubType::User1, s, sCollideSphereApprox);
		}
	}
	// SDF vs SDF: bounding sphere approximation
	CollisionDispatch::sRegisterCollideShape(EShapeSubType::User1, EShapeSubType::User1, sCollideSphereApprox);

	// Casts: anything vs SDF (marching, exact for sphere casters) + reversed
	for (EShapeSubType s : sAllSubShapeTypes)
	{
		if (s == EShapeSubType::User1)
			continue;
		CollisionDispatch::sRegisterCastShape(s, EShapeSubType::User1, sCastVsSDF);
		CollisionDispatch::sRegisterCastShape(EShapeSubType::User1, s, CollisionDispatch::sReversedCastShape);
	}
	CollisionDispatch::sRegisterCastShape(EShapeSubType::User1, EShapeSubType::User1, sCastVsSDF);
}

JPH_NAMESPACE_END
