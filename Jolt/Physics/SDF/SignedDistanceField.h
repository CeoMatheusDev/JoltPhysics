// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Core/Reference.h>
#include <Jolt/Math/Vec3.h>
#include <Jolt/Geometry/AABox.h>
#include <Jolt/Core/Array.h>
#include <Jolt/Core/NonCopyable.h>
#include <Jolt/Math/Float3.h>
#include <Jolt/Core/StreamIn.h>
#include <Jolt/ObjectStream/SerializableObject.h>
#include <Jolt/Core/StreamOut.h>

JPH_NAMESPACE_BEGIN

class SignedDistanceField;

/// A dense, uniform-grid signed distance field.
///
/// Distances are stored at grid nodes in a single contiguous float array
/// (x-major) and queried with trilinear interpolation, giving C0-continuous
/// distance and (by central differences) an approximate gradient. This
/// representation was chosen over sparse/hierarchical grids because it has
/// bounded, allocation-free query cost, excellent cache behaviour for the
/// narrow-band collision use case, and simple, predictable memory usage
/// (4 bytes per node). For very large worlds a narrow band around the
/// surface can be stored instead by the caller - values outside the grid
/// are clamped to the nearest node, which is sufficient for push-out
/// collision response (penetrating points are always near the surface).
///
/// The field can be built from:
///  - a triangle mesh (brute-force closest point + ray-parity sign test,
///    intended for closed manifold meshes), or
///  - an analytic signed distance function sampled on the grid
///    (exact SDFs for a box / sphere are provided).
///
/// Thread safety: queries are const and may run concurrently from multiple
/// threads after the field has been built. Building is single-threaded.
class JPH_EXPORT SignedDistanceField : public SerializableObject, public RefTarget<SignedDistanceField>, public NonCopyable
{
	JPH_DECLARE_SERIALIZABLE_VIRTUAL(JPH_EXPORT, SignedDistanceField)

public:

	using SDFunction = std::function<float(Vec3Arg inPoint)>;

	/// Empty field (no grid). Queries return FLT_MAX / zero.
							SignedDistanceField() = default;
							SignedDistanceField(SignedDistanceField &&inOther) noexcept;
	SignedDistanceField &	operator = (SignedDistanceField &&inOther) noexcept;

	/// Build a dense grid from an analytic SDF lambda.
	/// @param inBounds World-space bounds of the grid (one cell of padding is added by the caller if desired).
	/// @param inCellSize Grid spacing (must be > 0).
	/// @param inFunction Signed distance function, negative inside.
	bool					BuildFromFunction(const AABox &inBounds, float inCellSize, const SDFunction &inFunction);

	/// Build a dense grid from a closed triangle mesh.
	/// Distance is the exact distance to the closest triangle; the sign is
	/// determined by ray parity along +X (odd crossings = inside).
	/// @param inVertices Mesh vertices.
	/// @param inIndices Triangle indices, 3 per triangle.
	/// @param inCellSize Grid spacing (must be > 0).
	/// @param inPadding Extra world-space padding added around the mesh AABB.
	bool					BuildFromTriangles(const Float3 *inVertices, uint inNumVertices, const uint32 *inIndices, uint inNumIndices, float inCellSize, float inPadding = 0.0f);

	/// Convenience builders for analytic primitives (exact SDFs sampled on a grid).
	static Ref<SignedDistanceField>	sCreateBox(Vec3Arg inHalfExtents, float inCellSize, float inPadding = 0.0f);
	static Ref<SignedDistanceField>	sCreateSphere(float inRadius, float inCellSize, float inPadding = 0.0f);

	/// Grid properties
	bool					IsValid() const									{ return !mValues.empty() && mCellSize > 0.0f; }
	const AABox &			GetBounds() const								{ return mBounds; }
	float					GetCellSize() const								{ return mCellSize; }
	Vec3					GetDimensions() const							{ return Vec3(float(mDims[0]), float(mDims[1]), float(mDims[2])); }
	const Array<float> &	GetValues() const								{ return mValues; }
	/// Stored value at a grid node (dense mode: exact node value; band mode:
	/// band value when the node is in a stored block, coarse-field value
/// otherwise - consistent with Sample()).
	float					GetNodeValue(uint inX, uint inY, uint inZ) const { return mValues[Index(inX, inY, inZ)]; }
	Array<float> &			GetValues()										{ return mValues; }
	size_t					GetMemoryBytes() const						{ return mValues.size() * sizeof(float); }

	/// Trilinearly interpolated signed distance at a point (clamped to grid).
	float					Sample(Vec3Arg inPoint) const;
	/// Gradient of the SDF (approximate surface normal) via central differences of Sample().
	Vec3					SampleGradient(Vec3Arg inPoint) const;

	/// Push a point (expanded by inRadius) out of the field.
	/// Returns true if the point was penetrating (sample < inRadius) and
	/// writes the corrected position, the outward normal and the depth.
	bool					PushOut(Vec3Arg inPoint, float inRadius, Vec3 &outCorrected, Vec3 &outNormal, float &outDepth) const;

	/// Transform a world point into grid index space (for debugging / niche uses).
	Vec3					WorldToGrid(Vec3Arg inPoint) const;

	/// Exact node counts per axis (0 when empty).
	uint32					GetDimension(uint inAxis) const { return inAxis < 3 ? mDims[inAxis] : 0; }

	/// Install raw grid data (used by serialization / SDFShape). Returns false on
	/// invalid input (non-positive cell size, dimension mismatch, empty values).
	bool					SetRawData(const AABox &inBounds, float inCellSize, uint32 inDims[3], const float *inValues, uint64 inNumValues);

	/// Write the grid to a binary stream (cell size, dims, bounds, values).
	/// Used by SDFShape::SaveBinaryState and standalone round-trip tests.
	void					SaveBinaryState(StreamOut &inStream) const;
	/// Read a grid written by SaveBinaryState. Returns false on invalid/truncated data.
	bool					RestoreBinaryState(StreamIn &inStream);

private:
	uint32					Index(uint inX, uint inY, uint inZ) const		{ return inX + mDims[0] * (inY + mDims[1] * inZ); }
	void					Reset();

	AABox					mBounds;										///< World bounds covered by node 0..dims-1
	float					mCellSize = 0.0f;								///< Grid spacing
	uint32					mDims[3] = { 0, 0, 0 };							///< Nodes per axis
	Array<float>			mValues;										///< Signed distances, x-major
};

JPH_NAMESPACE_END
