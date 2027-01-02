// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/Shape/SDFShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/CollisionDispatch.h>
#include <Jolt/Physics/Collision/CollideShapeVsShapePerLeaf.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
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
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mBandWidth)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mBlockDimX)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mBlockDimY)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mBlockDimZ)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mBlockStates)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mBlockOffsets)
	JPH_ADD_ATTRIBUTE(SDFShapeSettings, mBandValues)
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
	mBandWidth = 0.0f;
	mBlockDimX = mBlockDimY = mBlockDimZ = 0;
	mBlockStates.clear();
	mBlockOffsets.clear();
	mBandValues.clear();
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
	if (inField->IsNarrowBand())
	{
		mBandWidth = inField->GetBandWidth();
		mBlockDimX = inField->GetBlockDimension(0);
		mBlockDimY = inField->GetBlockDimension(1);
		mBlockDimZ = inField->GetBlockDimension(2);
		mBlockStates = inField->GetBlockStates();
		mBlockOffsets = inField->GetBlockOffsets();
		mBandValues = inField->GetBandValues();
	}
	else
	{
		mValues = inField->GetValues();
	}
	mCenterOfMass = inField->GetBounds().GetCenter();
}

Ref<SignedDistanceField> SDFShapeSettings::GetField() const
{
	if (mCellSize <= 0.0f || mDimX == 0 || mDimY == 0 || mDimZ == 0)
		return nullptr;
	Ref<SignedDistanceField> field = new SignedDistanceField;
	uint32 dims[3] = { mDimX, mDimY, mDimZ };
	if (mBandWidth > 0.0f)
	{
		uint32 blockDims[3] = { mBlockDimX, mBlockDimY, mBlockDimZ };
		if (!field->SetBandData(AABox(mBoundsMin, mBoundsMax), mCellSize, dims, mBandWidth, blockDims, mBlockStates.data(), mBlockOffsets.data(), mBandValues.data(), mBlockStates.size(), mBandValues.size()))
			return nullptr;
	}
	else
	{
		if (mValues.empty())
			return nullptr;
		if (!field->SetRawData(AABox(mBoundsMin, mBoundsMax), mCellSize, dims, mValues.data(), mValues.size()))
			return nullptr;
	}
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
				float v = mField->GetNodeValue(x, y, z);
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
				float v = mField->GetNodeValue(x, y, z);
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
		Vec3 pCOM = worldToField(inCOMConvex.GetTranslation());
		float bestD = inField.Sample(pCOM);
		outPointField = pCOM;
		// Multi-start support/gradient iteration. A single start can get stuck
		// at a corner of a box-like shape when the (trilinear) field gradient
		// has tiny off-axis components that flip the support point away from
		// the deepest face centre, so evaluate diverse seeds (shape COM,
		// support toward the SDF COM, and support along the world axes) and
		// descend from each, keeping the best point found.
		auto descend = [&](Vec3 p, int inIterations)
		{
			// Frank-Wolfe iteration with line search: move from p toward the
			// support point in the -gradient direction, minimising the field
			// along the segment. The segment lies inside the convex shape, and
			// crossing between support points reaches face centres that pure
			// support jumps (which only return extreme points) would miss.
			for (int iter = 0; iter < inIterations; ++iter)
			{
				Vec3 g = inField.SampleGradient(p);
				Vec3 dirWorld = sFieldDirToWorld(inCOMSDF, inScaleSDF, g);
				Vec3 s = supportField(-dirWorld);
				Vec3 dir = s - p;
				if (dir.LengthSq() < 1e-14f)
					break;
				float bestT = 1.0f;
				float bestAlongD = inField.Sample(s);
				for (float tt : { 0.5f, 0.25f, 0.75f })
				{
					Vec3 q = p + dir * tt;
					float dq = inField.Sample(q);
					if (dq < bestAlongD)
					{
						bestAlongD = dq;
						bestT = tt;
					}
				}
				if (bestAlongD < bestD)
				{
					bestD = bestAlongD;
					outPointField = p + dir * bestT;
				}
				p = p + dir * bestT;
			}
		};
		descend(pCOM, 16);
		Vec3 toSDF = inCOMSDF.GetTranslation() - inCOMConvex.GetTranslation();
		if (toSDF.LengthSq() > 1e-12f)
		{
			Vec3 seed = supportField(toSDF.Normalized());
			descend(seed, 12);
		}
		for (Vec3 axis : { Vec3::sAxisX(), -Vec3::sAxisX(), Vec3::sAxisY(), -Vec3::sAxisY(), Vec3::sAxisZ(), -Vec3::sAxisZ() })
		{
			Vec3 seed = supportField(axis);
			float dSeed = inField.Sample(seed);
			if (dSeed < bestD)
			{
				bestD = dSeed;
				outPointField = seed;
			}
			descend(seed, 8);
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

	/// No-op handler (empty shapes never collide).
	void sCollideNothing(const Shape *inShape1, const Shape *inShape2, Vec3Arg inScale1, Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform1, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector, const ShapeFilter &inShapeFilter)
	{
	}

	/// Compound/decorated vs SDF: decompose into leaf shapes with Jolt's
	/// generic CollideShapeVsShapePerLeaf and dispatch each leaf pair through
	/// the CollisionDispatcher (convex leaves take the exact support-based
	/// path, mesh leaves the triangle path below). Materials and sub-shape
	/// IDs are preserved exactly by the creators.
	void sCollideNonConvexVsSDF(const Shape *inShape1, const Shape *inShape2, Vec3Arg inScale1, Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform1, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector, const ShapeFilter &inShapeFilter)
	{
		CollideShapeVsShapePerLeaf<ClosestHitCollisionCollector<CollideShapeCollector>>(inShape1, inShape2, inScale1, inScale2, inCenterOfMassTransform1, inCenterOfMassTransform2, inSubShapeIDCreator1, inSubShapeIDCreator2, inCollideShapeSettings, ioCollector, inShapeFilter);
	}

	/// Triangle-soup shapes (Mesh, HeightField, SoftBody, Plane and user
	/// non-convex shapes) vs SDF: iterate the shape1 triangles overlapping
	/// the SDF bounds and emit a contact per surface sample point inside
	/// the field. Sampling density follows the field cell size (edges
	/// subdivided to <= 2 cells, capped). A MeshShape partner uses the
	/// exact per-triangle sub shape IDs (so per-triangle materials resolve
	/// through MeshShape::GetMaterial); other partners use the whole-shape
	/// sub shape ID of shape 1.
	inline void sEmitSDFTriangleContacts(Vec3Arg inF0, Vec3Arg inF1, Vec3Arg inF2, const SubShapeID &inSubShapeID1, const SignedDistanceField *inField, float inMaxSep, float inSampleStep, Mat44Arg inCOM2, Vec3Arg inScale2, Vec3Arg inCenterOfMass2, const SubShapeID &inSubShapeID2, BodyID inBodyID, CollideShapeCollector &ioCollector)
	{
		float maxEdge = std::max({ (inF1 - inF0).Length(), (inF2 - inF1).Length(), (inF0 - inF2).Length() });
		int subdiv = int(std::ceil(maxEdge / inSampleStep));
		subdiv = Clamp(subdiv, 1, 12);
		for (int i = 0; i <= subdiv; ++i)
		{
			for (int j = 0; j <= subdiv - i; ++j)
			{
				int k = subdiv - i - j;
				Vec3 p = (inF0 * float(i) + inF1 * float(j) + inF2 * float(k)) / float(subdiv);
				float d = inField->Sample(p);
				if (d > inMaxSep)
					continue;
				Vec3 grad = inField->SampleGradient(p);
				Vec3 normalWorld = sFieldDirToWorld(inCOM2, inScale2, grad); // from SDF toward shape1
				Vec3 cp1 = sFieldToWorld(inCOM2, inScale2, inCenterOfMass2, p);
				Vec3 cp2 = sFieldToWorld(inCOM2, inScale2, inCenterOfMass2, p - grad * d);
				ioCollector.AddHit(CollideShapeResult(cp1, cp2, -normalWorld, -d, inSubShapeID1, inSubShapeID2, inBodyID));
				if (ioCollector.ShouldEarlyOut())
					return;
			}
		}
	}

	void sCollideTrianglesVsSDF(const Shape *inShape1, const Shape *inShape2, Vec3Arg inScale1, Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform1, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector, const ShapeFilter &inShapeFilter)
	{
		JPH_ASSERT(inShape2->GetSubType() == EShapeSubType::User1);
		const SDFShape *sdfShape = static_cast<const SDFShape *>(inShape2);
		const SignedDistanceField *field = sdfShape->GetField();
		if (!field || !field->IsValid())
			return;
		if (!inShapeFilter.ShouldCollide(inShape1, inSubShapeIDCreator1.GetID()))
			return;

		const float maxSep = inCollideShapeSettings.mMaxSeparationDistance;
		AABox queryBox = inShape2->GetWorldSpaceBounds(inCenterOfMassTransform2, inScale2);
		queryBox.ExpandBy(Vec3::sReplicate(maxSep));

		Mat44 invCOM2 = inCenterOfMassTransform2.InversedRotationTranslation();
		const float cell = std::max(field->GetCellSize(), 1e-6f);
		const float sampleStep = 2.0f * cell;
		const BodyID bodyID = TransformedShape::sGetBodyID(ioCollector.GetContext());
		const Vec3 fieldCOM = sdfShape->GetCenterOfMass();

		// MeshShape partner: walk the tree emitting exact per-triangle IDs.
		if (inShape1->GetSubType() == EShapeSubType::Mesh)
		{
			struct MeshVisitor : public MeshShape::TriangleVisitor
			{
				MeshVisitor(const Shape *inShape, const SignedDistanceField *inField, float inMaxSep, float inSampleStep, Mat44Arg inCOM1, Vec3Arg inScale1, Mat44Arg inCOM2, Vec3Arg inScale2, Vec3Arg inFieldCOM, Mat44Arg inInvCOM2, const SubShapeID &inSubShapeID2, BodyID inBodyID, CollideShapeCollector &ioCollector, const ShapeFilter &inShapeFilter) :
					mShape(inShape),
					mField(inField),
					mMaxSep(inMaxSep),
					mSampleStep(inSampleStep),
					mCOM1(inCOM1),
					mScale1(inScale1),
					mCOM2(inCOM2),
					mScale2(inScale2),
					mFieldCOM(inFieldCOM),
					mInvCOM2(inInvCOM2),
					mSubShapeID2(inSubShapeID2),
					mBodyID(inBodyID),
					mCollector(ioCollector),
					mShapeFilter(inShapeFilter)
				{
				}

				virtual bool ShouldAbort() const override
				{
					return mCollector.ShouldEarlyOut();
				}

				virtual void VisitTriangle(Vec3Arg inV1, Vec3Arg inV2, Vec3Arg inV3, uint8, const SubShapeID &inSubShapeID) override
				{
					if (!mShapeFilter.ShouldCollide(mShape, inSubShapeID))
						return;
					Vec3 w1 = mCOM1 * (mScale1 * inV1);
					Vec3 w2 = mCOM1 * (mScale1 * inV2);
					Vec3 w3 = mCOM1 * (mScale1 * inV3);
					Vec3 f1 = sWorldToField(mCOM2, mScale2, mFieldCOM, w1, mInvCOM2);
					Vec3 f2 = sWorldToField(mCOM2, mScale2, mFieldCOM, w2, mInvCOM2);
					Vec3 f3 = sWorldToField(mCOM2, mScale2, mFieldCOM, w3, mInvCOM2);
					sEmitSDFTriangleContacts(f1, f2, f3, inSubShapeID, mField, mMaxSep, mSampleStep, mCOM2, mScale2, mFieldCOM, mSubShapeID2, mBodyID, mCollector);
				}

				const Shape *mShape;
				const SignedDistanceField *mField;
				float mMaxSep;
				float mSampleStep;
				Mat44 mCOM1;
				Vec3 mScale1;
				Mat44 mCOM2;
				Vec3 mScale2;
				Vec3 mFieldCOM;
				Mat44 mInvCOM2;
				SubShapeID mSubShapeID2;
				BodyID mBodyID;
				CollideShapeCollector &mCollector;
				const ShapeFilter &mShapeFilter;
			};

			MeshVisitor visitor(inShape1, field, maxSep, sampleStep, inCenterOfMassTransform1, inScale1, inCenterOfMassTransform2, inScale2, fieldCOM, invCOM2, inSubShapeIDCreator2.GetID(), bodyID, ioCollector, inShapeFilter);
			static_cast<const MeshShape *>(inShape1)->CollideTriangles(inSubShapeIDCreator1, visitor);
			return;
		}

		Shape::GetTrianglesContext ctx;
		inShape1->GetTrianglesStart(ctx, queryBox, inCenterOfMassTransform1.GetTranslation(), inCenterOfMassTransform1.GetQuaternion(), inScale1);
		Float3 triangles[3 * Shape::cGetTrianglesMinTrianglesRequested];
		while (int numTriangles = inShape1->GetTrianglesNext(ctx, Shape::cGetTrianglesMinTrianglesRequested, triangles))
		{
			for (int t = 0; t < numTriangles; ++t)
			{
				Vec3 f0 = sWorldToField(inCenterOfMassTransform2, inScale2, fieldCOM, Vec3(triangles[3 * t].x, triangles[3 * t].y, triangles[3 * t].z), invCOM2);
				Vec3 f1 = sWorldToField(inCenterOfMassTransform2, inScale2, fieldCOM, Vec3(triangles[3 * t + 1].x, triangles[3 * t + 1].y, triangles[3 * t + 1].z), invCOM2);
				Vec3 f2 = sWorldToField(inCenterOfMassTransform2, inScale2, fieldCOM, Vec3(triangles[3 * t + 2].x, triangles[3 * t + 2].y, triangles[3 * t + 2].z), invCOM2);
				sEmitSDFTriangleContacts(f0, f1, f2, inSubShapeIDCreator1.GetID(), field, maxSep, sampleStep, inCenterOfMassTransform2, inScale2, fieldCOM, inSubShapeIDCreator2.GetID(), bodyID, ioCollector);
				if (ioCollector.ShouldEarlyOut())
					return;
			}
		}
	}

	/// SDF vs SDF: sample shape1's near-surface grid nodes (strided to a
	/// bounded count) in shape2's field and emit push-out contacts.
	void sCollideSDFVsSDF(const Shape *inShape1, const Shape *inShape2, Vec3Arg inScale1, Vec3Arg inScale2, Mat44Arg inCenterOfMassTransform1, Mat44Arg inCenterOfMassTransform2, const SubShapeIDCreator &inSubShapeIDCreator1, const SubShapeIDCreator &inSubShapeIDCreator2, const CollideShapeSettings &inCollideShapeSettings, CollideShapeCollector &ioCollector, const ShapeFilter &inShapeFilter)
	{
		const SDFShape *sdfShape1 = static_cast<const SDFShape *>(inShape1);
		const SDFShape *sdfShape2 = static_cast<const SDFShape *>(inShape2);
		const SignedDistanceField *fieldA = sdfShape1->GetField();
		const SignedDistanceField *fieldB = sdfShape2->GetField();
		if (!fieldA || !fieldB || !fieldA->IsValid() || !fieldB->IsValid())
			return;

		const float maxSep = inCollideShapeSettings.mMaxSeparationDistance;
		const uint dx = fieldA->GetDimension(0), dy = fieldA->GetDimension(1), dz = fieldA->GetDimension(2);
		if (dx == 0 || dy == 0 || dz == 0)
			return;
		const uint64 total = uint64(dx) * dy * dz;
		uint stride = 1;
		while (stride < std::max({ dx, dy, dz }) && total / (uint64(stride) * stride * stride) > 250000)
			++stride;

		const float cellA = std::max(fieldA->GetCellSize(), 1e-6f);
		const float band = maxSep + 2.0f * cellA;
		const Vec3 originA = fieldA->GetBounds().mMin;

		Mat44 invCOM2 = inCenterOfMassTransform2.InversedRotationTranslation();
		const BodyID bodyID = TransformedShape::sGetBodyID(ioCollector.GetContext());

		for (uint iz = 0; iz < dz; iz += stride)
		{
			for (uint iy = 0; iy < dy; iy += stride)
			{
				for (uint ix = 0; ix < dx; ix += stride)
				{
					float dA = fieldA->GetNodeValue(ix, iy, iz);
					if (dA > band || dA < -band)
						continue;
					Vec3 pA = originA + Vec3(float(ix), float(iy), float(iz)) * cellA;
					Vec3 pWorld = sFieldToWorld(inCenterOfMassTransform1, inScale1, sdfShape1->GetCenterOfMass(), pA);
					Vec3 pB = sWorldToField(inCenterOfMassTransform2, inScale2, sdfShape2->GetCenterOfMass(), pWorld, invCOM2);
					float dB = fieldB->Sample(pB);
					if (dB > maxSep)
						continue;
					Vec3 gradB = fieldB->SampleGradient(pB);
					Vec3 normalWorld = sFieldDirToWorld(inCenterOfMassTransform2, inScale2, gradB); // from SDF2 toward shape1
					Vec3 gradA = fieldA->SampleGradient(pA);
					Vec3 cp1 = sFieldToWorld(inCenterOfMassTransform1, inScale1, sdfShape1->GetCenterOfMass(), pA - gradA * dA);
					Vec3 cp2 = sFieldToWorld(inCenterOfMassTransform2, inScale2, sdfShape2->GetCenterOfMass(), pB - gradB * dB);
					ioCollector.AddHit(CollideShapeResult(cp1, cp2, -normalWorld, -dB, inSubShapeIDCreator1.GetID(), inSubShapeIDCreator2.GetID(), bodyID));
					if (ioCollector.ShouldEarlyOut())
						return;
				}
			}
		}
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
	// Compound / decorated shapes: exact per-leaf dispatch (deepest hit per
	// leaf pair) through Jolt's CollideShapeVsShapePerLeaf.
	for (EShapeSubType s : { EShapeSubType::StaticCompound, EShapeSubType::MutableCompound, EShapeSubType::RotatedTranslated, EShapeSubType::Scaled, EShapeSubType::OffsetCenterOfMass })
	{
		CollisionDispatch::sRegisterCollideShape(s, EShapeSubType::User1, sCollideNonConvexVsSDF);
		CollisionDispatch::sRegisterCollideShape(EShapeSubType::User1, s, CollisionDispatch::sReversedCollideShape);
	}
	// Triangle-soup shapes (Mesh, HeightField, SoftBody, Plane) and any other
	// non-convex subtype (incl. user shapes): sampled triangle-vs-SDF contacts.
	for (EShapeSubType s : sAllSubShapeTypes)
	{
		if (s == EShapeSubType::User1 || s == EShapeSubType::Empty)
			continue;
		bool handled = false;
		for (EShapeSubType c : sConvexSubShapeTypes)
			if (c == s)
				handled = true;
		if (s == EShapeSubType::StaticCompound || s == EShapeSubType::MutableCompound || s == EShapeSubType::RotatedTranslated || s == EShapeSubType::Scaled || s == EShapeSubType::OffsetCenterOfMass)
			handled = true;
		if (!handled)
		{
			CollisionDispatch::sRegisterCollideShape(s, EShapeSubType::User1, sCollideTrianglesVsSDF);
			CollisionDispatch::sRegisterCollideShape(EShapeSubType::User1, s, CollisionDispatch::sReversedCollideShape);
		}
	}
	// Empty shapes never collide with an SDF.
	CollisionDispatch::sRegisterCollideShape(EShapeSubType::Empty, EShapeSubType::User1, sCollideNothing);
	CollisionDispatch::sRegisterCollideShape(EShapeSubType::User1, EShapeSubType::Empty, sCollideNothing);
	// SDF vs SDF: near-surface node sampling.
	CollisionDispatch::sRegisterCollideShape(EShapeSubType::User1, EShapeSubType::User1, sCollideSDFVsSDF);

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
