// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Physics/Collision/Shape/Shape.h>
#include <Jolt/Physics/SDF/SignedDistanceField.h>
#include <Jolt/Physics/Collision/PhysicsMaterial.h>
#include <Jolt/Core/Array.h>

JPH_NAMESPACE_BEGIN

/// Construction settings for an SDFShape. The grid data is stored as raw
/// attributes so the settings are ObjectStream-serializable; `SetField`
/// copies a SignedDistanceField into those attributes.
class JPH_EXPORT SDFShapeSettings final : public ShapeSettings
{
	JPH_DECLARE_SERIALIZABLE_VIRTUAL(JPH_EXPORT, SDFShapeSettings)

public:
							SDFShapeSettings() = default;

	/// Construct from an existing signed distance field.
							SDFShapeSettings(const SignedDistanceField *inField, float inDensity = 1000.0f);

	/// Copy grid data from a field into the serializable attributes.
	void					SetField(const SignedDistanceField *inField);

	/// Get a (non-owning view as) field reconstructed from the raw attributes, or nullptr if empty.
	Ref<SignedDistanceField> GetField() const;

	virtual ShapeResult		Create() const override;

	// Serializable grid data
	Vec3					mBoundsMin = Vec3::sZero();
	Vec3					mBoundsMax = Vec3::sZero();
	float					mCellSize = 0.0f;
	uint32					mDimX = 0, mDimY = 0, mDimZ = 0;
	Array<float>			mValues;						///< Dense node values (empty in narrow-band mode)
	// Narrow-band grid data (mirrors SignedDistanceField; empty in dense mode)
	float					mBandWidth = 0.0f;
	uint32					mBlockDimX = 0, mBlockDimY = 0, mBlockDimZ = 0;
	Array<uint32>			mBlockStates;
	Array<uint32>			mBlockOffsets;
	Array<float>			mBandValues;
	Vec3					mCenterOfMass = Vec3::sZero();	///< COM offset in field space (defaults to bounds center when zero-size at Create)
	float					mDensity = 1000.0f;
};

/// A collision shape backed by a dense signed-distance grid.
///
/// Local space conventions follow Jolt: points/bounds are relative to the
/// center of mass; the SDF grid lives in field space = local + COM offset.
/// Positive (right-handed) scales are supported; inside-out (negative
/// determinant) scales are rejected by IsValidScale.
///
/// Collision (narrowphase) is provided through CollisionDispatch handlers:
/// convex shapes use an iterative support-point deepest-penetration solver
/// against the SDF (exact for spheres), shape casts march the SDF
/// (exact for spheres, bounding-sphere conservative for other convex
/// shapes), compound/decorated partners are decomposed per-leaf through
/// CollideShapeVsShapePerLeaf, triangle-soup partners (Mesh, HeightField,
/// SoftBody, Plane) are sampled against the field, and SDF-vs-SDF samples
/// near-surface grid nodes. Ray casts sphere-march with bisection
/// refinement. Soft-body vertices are pushed out through
/// CollideSoftBodyVertices.
class JPH_EXPORT SDFShape final : public Shape
{
public:
	JPH_OVERRIDE_NEW_DELETE

							SDFShape() : Shape(EShapeType::Mesh, EShapeSubType::User1) { }
							SDFShape(const SDFShapeSettings &inSettings, ShapeResult &outResult);

	/// Direct construction from a field (COM = field bounds center).
	explicit				SDFShape(const SignedDistanceField *inField, float inDensity = 1000.0f);

	/// The underlying field (may be empty for a default-constructed shape).
	const SignedDistanceField * GetField() const { return mField; }
	Ref<SignedDistanceField>	GetFieldRef() const { return mField; }

	// See Shape
	virtual Vec3			GetCenterOfMass() const override { return mCenterOfMass; }
	virtual AABox			GetLocalBounds() const override;
	virtual uint			GetSubShapeIDBitsRecursive() const override { return 0; }
	virtual float			GetInnerRadius() const override { return mInnerRadius; }
	virtual MassProperties	GetMassProperties() const override { return mMassProperties; }
	virtual const PhysicsMaterial * GetMaterial([[maybe_unused]] const SubShapeID &inSubShapeID) const override { return PhysicsMaterial::sDefault; }
	virtual Vec3			GetSurfaceNormal(const SubShapeID &inSubShapeID, Vec3Arg inLocalSurfacePosition) const override;
	virtual void			GetSubmergedVolume(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale, const Plane &inSurface, float &outTotalVolume, float &outSubmergedVolume, Vec3 &outCenterOfBuoyancy
#ifdef JPH_DEBUG_RENDERER
		, RVec3Arg inBaseOffset
#endif
		) const override;
	virtual bool			CastRay(const RayCast &inRay, const SubShapeIDCreator &inSubShapeIDCreator, RayCastResult &ioHit) const override;
	virtual void			CastRay(const RayCast &inRay, const RayCastSettings &inRayCastSettings, const SubShapeIDCreator &inSubShapeIDCreator, CastRayCollector &ioCollector, const ShapeFilter &inShapeFilter = { }) const override;
	virtual void			CollidePoint(Vec3Arg inPoint, [[maybe_unused]] const SubShapeIDCreator &inSubShapeIDCreator, CollidePointCollector &ioCollector, const ShapeFilter &inShapeFilter = { }) const override;
	virtual void			CollideSoftBodyVertices(Mat44Arg inCenterOfMassTransform, Vec3Arg inScale, const CollideSoftBodyVertexIterator &inVertices, uint inNumVertices, int inCollidingShapeIndex) const override;
	virtual void			GetTrianglesStart([[maybe_unused]] GetTrianglesContext &ioContext, [[maybe_unused]] const AABox &inBox, [[maybe_unused]] Vec3Arg inPositionCOM, [[maybe_unused]] QuatArg inRotation, [[maybe_unused]] Vec3Arg inScale) const override { }
	virtual int				GetTrianglesNext([[maybe_unused]] GetTrianglesContext &ioContext, [[maybe_unused]] int inMaxTrianglesRequested, [[maybe_unused]] Float3 *outTriangleVertices, [[maybe_unused]] const PhysicsMaterial **outMaterials = nullptr) const override { return 0; }
	virtual Stats			GetStats() const override { return { sizeof(*this), 0 }; }
	virtual float			GetVolume() const override { return mVolume; }
	virtual bool			IsValidScale(Vec3Arg inScale) const override { return inScale.GetX() > 0.0f && inScale.GetY() > 0.0f && inScale.GetZ() > 0.0f; }
	virtual void			SaveBinaryState(StreamOut &inStream) const override;
#ifdef JPH_DEBUG_RENDERER
	virtual void			Draw(DebugRenderer *inRenderer, RMat44Arg inCenterOfMassTransform, Vec3Arg inScale, ColorArg inColor, bool inUseMaterialColors, bool inDrawWireframe) const override;
#endif

	/// Register collide/cast dispatch handlers + construct function
	static void				sRegister();

protected:
	virtual void			RestoreBinaryState(StreamIn &inStream) override;

private:
	/// (Re)compute cached volume/inner-radius/mass properties from the grid.
	void					ComputeCachedProperties(float inDensity);
	/// Local (COM-relative) point -> field point.
	Vec3					LocalToField(Vec3Arg inLocalPoint) const { return inLocalPoint + mCenterOfMass; }

	Ref<SignedDistanceField> mField;
	Vec3					mCenterOfMass = Vec3::sZero();
	float					mVolume = 0.0f;
	float					mInnerRadius = 0.0f;
	MassProperties			mMassProperties;
};

JPH_NAMESPACE_END
