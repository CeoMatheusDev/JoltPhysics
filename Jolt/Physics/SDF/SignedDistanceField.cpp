// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/ObjectStream/TypeDeclarations.h>
#include <Jolt/Physics/SDF/SignedDistanceField.h>
#include <Jolt/Geometry/ClosestPoint.h>
#include <Jolt/Math/Vec3.h>
#include <cmath>

JPH_NAMESPACE_BEGIN

JPH_IMPLEMENT_SERIALIZABLE_VIRTUAL(SignedDistanceField)
{
	JPH_ADD_BASE_CLASS(SignedDistanceField, SerializableObject)

	JPH_ADD_ATTRIBUTE(SignedDistanceField, mBounds)
	JPH_ADD_ATTRIBUTE(SignedDistanceField, mCellSize)
	// mDims is a C array; register its elements individually by offset.
	AddSerializableAttributeTyped<uint32>(inRTTI, offsetof(SignedDistanceField, mDims) + 0 * sizeof(uint32), "mDimX");
	AddSerializableAttributeTyped<uint32>(inRTTI, offsetof(SignedDistanceField, mDims) + 1 * sizeof(uint32), "mDimY");
	AddSerializableAttributeTyped<uint32>(inRTTI, offsetof(SignedDistanceField, mDims) + 2 * sizeof(uint32), "mDimZ");
	JPH_ADD_ATTRIBUTE(SignedDistanceField, mValues)
	JPH_ADD_ATTRIBUTE(SignedDistanceField, mBandWidth)
	AddSerializableAttributeTyped<uint32>(inRTTI, offsetof(SignedDistanceField, mBlockDims) + 0 * sizeof(uint32), "mBlockDimX");
	AddSerializableAttributeTyped<uint32>(inRTTI, offsetof(SignedDistanceField, mBlockDims) + 1 * sizeof(uint32), "mBlockDimY");
	AddSerializableAttributeTyped<uint32>(inRTTI, offsetof(SignedDistanceField, mBlockDims) + 2 * sizeof(uint32), "mBlockDimZ");
	JPH_ADD_ATTRIBUTE(SignedDistanceField, mBlockStates)
	JPH_ADD_ATTRIBUTE(SignedDistanceField, mBlockOffsets)
	JPH_ADD_ATTRIBUTE(SignedDistanceField, mBandValues)
}

SignedDistanceField::SignedDistanceField(SignedDistanceField &&inOther) noexcept :
	mBounds(inOther.mBounds), mCellSize(inOther.mCellSize), mValues(std::move(inOther.mValues)),
	mBandWidth(inOther.mBandWidth), mBlockStates(std::move(inOther.mBlockStates)), mBlockOffsets(std::move(inOther.mBlockOffsets)), mBandValues(std::move(inOther.mBandValues))
{
	mDims[0] = inOther.mDims[0]; mDims[1] = inOther.mDims[1]; mDims[2] = inOther.mDims[2];
	mBlockDims[0] = inOther.mBlockDims[0]; mBlockDims[1] = inOther.mBlockDims[1]; mBlockDims[2] = inOther.mBlockDims[2];
	inOther.mCellSize = 0.0f; inOther.mDims[0] = inOther.mDims[1] = inOther.mDims[2] = 0;
	inOther.mBandWidth = 0.0f; inOther.mBlockDims[0] = inOther.mBlockDims[1] = inOther.mBlockDims[2] = 0;
}

SignedDistanceField & SignedDistanceField::operator = (SignedDistanceField &&inOther) noexcept
{
	if (this != &inOther)
	{
		mBounds = inOther.mBounds;
		mCellSize = inOther.mCellSize;
		mDims[0] = inOther.mDims[0]; mDims[1] = inOther.mDims[1]; mDims[2] = inOther.mDims[2];
		mValues = std::move(inOther.mValues);
		mBandWidth = inOther.mBandWidth;
		mBlockDims[0] = inOther.mBlockDims[0]; mBlockDims[1] = inOther.mBlockDims[1]; mBlockDims[2] = inOther.mBlockDims[2];
		mBlockStates = std::move(inOther.mBlockStates);
		mBlockOffsets = std::move(inOther.mBlockOffsets);
		mBandValues = std::move(inOther.mBandValues);
		inOther.mCellSize = 0.0f; inOther.mDims[0] = inOther.mDims[1] = inOther.mDims[2] = 0;
		inOther.mBandWidth = 0.0f; inOther.mBlockDims[0] = inOther.mBlockDims[1] = inOther.mBlockDims[2] = 0;
	}
	return *this;
}

void SignedDistanceField::Reset()
{
	mCellSize = 0.0f;
	mDims[0] = mDims[1] = mDims[2] = 0;
	mValues.clear();
	mBandWidth = 0.0f;
	mBlockDims[0] = mBlockDims[1] = mBlockDims[2] = 0;
	mBlockStates.clear();
	mBlockOffsets.clear();
	mBandValues.clear();
	mBounds = AABox();
}

bool SignedDistanceField::BuildFromFunction(const AABox &inBounds, float inCellSize, const SDFunction &inFunction, float inBandWidth)
{
	Reset();
	if (inCellSize <= 0.0f || !inFunction)
		return false;
	Vec3 extents = 2.0f * inBounds.GetExtent();
	if (extents.GetX() <= 0.0f || extents.GetY() <= 0.0f || extents.GetZ() <= 0.0f)
		return false;

	mCellSize = inCellSize;
	mBounds = inBounds;
	mDims[0] = uint32(std::floor(extents.GetX() / inCellSize)) + 1;
	mDims[1] = uint32(std::floor(extents.GetY() / inCellSize)) + 1;
	mDims[2] = uint32(std::floor(extents.GetZ() / inCellSize)) + 1;
	// Guard against absurd allocations (caller error); ~512M nodes max.
	uint64 total = uint64(mDims[0]) * mDims[1] * mDims[2];
	if (total == 0 || total > 512ull * 1024 * 1024)
	{
		Reset();
		return false;
	}
	mValues.resize(size_t(total));
	Vec3 min = inBounds.mMin;
	for (uint z = 0; z < mDims[2]; ++z)
		for (uint y = 0; y < mDims[1]; ++y)
			for (uint x = 0; x < mDims[0]; ++x)
			{
				Vec3 p(min.GetX() + x * inCellSize, min.GetY() + y * inCellSize, min.GetZ() + z * inCellSize);
				mValues[Index(x, y, z)] = inFunction(p);
			}
	if (inBandWidth > 0.0f)
		return ExtractNarrowBand(inBandWidth);
	return true;
}

bool SignedDistanceField::BuildFromTriangles(const Float3 *inVertices, uint inNumVertices, const uint32 *inIndices, uint inNumIndices, float inCellSize, float inPadding, float inBandWidth)
{
	Reset();
	if (!inVertices || !inIndices || inNumVertices == 0 || inNumIndices < 3 || (inNumIndices % 3) != 0 || inCellSize <= 0.0f)
		return false;

	AABox meshBounds;
	for (uint i = 0; i < inNumVertices; ++i)
		meshBounds.Encapsulate(Vec3(inVertices[i].x, inVertices[i].y, inVertices[i].z));
	AABox bounds = meshBounds;
	bounds.mMin -= Vec3::sReplicate(inPadding);
	bounds.mMax += Vec3::sReplicate(inPadding);

	uint numTriangles = inNumIndices / 3;

	// Closest-point distance + ray-parity sign, evaluated on the fly per node.
	auto sdf = [&](Vec3Arg p) -> float
	{
		float bestSq = FLT_MAX;
		for (uint t = 0; t < numTriangles; ++t)
		{
			uint32 i0 = inIndices[3 * t], i1 = inIndices[3 * t + 1], i2 = inIndices[3 * t + 2];
			if (i0 >= inNumVertices || i1 >= inNumVertices || i2 >= inNumVertices)
				continue;
			Vec3 a(inVertices[i0].x, inVertices[i0].y, inVertices[i0].z);
			Vec3 b(inVertices[i1].x, inVertices[i1].y, inVertices[i1].z);
			Vec3 c(inVertices[i2].x, inVertices[i2].y, inVertices[i2].z);
			uint32 set = 0;
			Vec3 q = ClosestPoint::GetClosestPointOnTriangle(a, b, c, set);
			float dSq = (p - q).LengthSq();
			if (dSq < bestSq)
				bestSq = dSq;
		}
		if (bestSq == FLT_MAX)
			return FLT_MAX;
		float dist = std::sqrt(bestSq);

		// Sign by counting triangle crossings of a ray from p. The direction
		// is deliberately non-axis-aligned: with an axis-aligned ray, grid
		// nodes of an axis-aligned mesh systematically hit face diagonals and
		// edges, flipping the parity count. Uses Moeller-Trumbore; robust for
		// closed meshes away from edges.
		uint crossings = 0;
		Vec3 dir = Vec3(1.0f, 0.37139f, 0.52971f).Normalized();
		for (uint t = 0; t < numTriangles; ++t)
		{
			uint32 i0 = inIndices[3 * t], i1 = inIndices[3 * t + 1], i2 = inIndices[3 * t + 2];
			if (i0 >= inNumVertices || i1 >= inNumVertices || i2 >= inNumVertices)
				continue;
			Vec3 a(inVertices[i0].x, inVertices[i0].y, inVertices[i0].z);
			Vec3 b(inVertices[i1].x, inVertices[i1].y, inVertices[i1].z);
			Vec3 c(inVertices[i2].x, inVertices[i2].y, inVertices[i2].z);
			Vec3 e1 = b - a, e2 = c - a;
			Vec3 pv = dir.Cross(e2);
			float det = e1.Dot(pv);
			if (std::fabs(det) < 1e-12f)
				continue;
			float invDet = 1.0f / det;
			Vec3 tv = p - a;
			float u = tv.Dot(pv) * invDet;
			if (u < 0.0f || u > 1.0f)
				continue;
			Vec3 qv = tv.Cross(e1);
			float v = dir.Dot(qv) * invDet;
			if (v < 0.0f || u + v > 1.0f)
				continue;
			float tt = e2.Dot(qv) * invDet;
			if (tt > 0.0f)
				++crossings;
		}
		return (crossings % 2 == 1) ? -dist : dist;
	};

	return BuildFromFunction(bounds, inCellSize, sdf, inBandWidth);
}

Ref<SignedDistanceField> SignedDistanceField::sCreateBox(Vec3Arg inHalfExtents, float inCellSize, float inPadding, float inBandWidth)
{
	Ref<SignedDistanceField> field = new SignedDistanceField;
	Vec3 ext = inHalfExtents + Vec3::sReplicate(inPadding);
	AABox bounds(-ext, ext);
	auto fn = [inHalfExtents](Vec3Arg p) -> float
	{
		// Standard box SDF: d = |p| - halfExtents; sd = length(max(d,0)) + min(max(d.x,max(d.y,d.z)), 0)
		Vec3 d(std::fabs(p.GetX()) - inHalfExtents.GetX(), std::fabs(p.GetY()) - inHalfExtents.GetY(), std::fabs(p.GetZ()) - inHalfExtents.GetZ());
		Vec3 q = Vec3::sMax(d, Vec3::sZero());
		float outside = q.Length();
		float inside = std::min(std::max(d.GetX(), std::max(d.GetY(), d.GetZ())), 0.0f);
		return outside + inside;
	};
	if (!field->BuildFromFunction(bounds, inCellSize, fn, inBandWidth))
		return nullptr;
	return field;
}

Ref<SignedDistanceField> SignedDistanceField::sCreateSphere(float inRadius, float inCellSize, float inPadding, float inBandWidth)
{
	Ref<SignedDistanceField> field = new SignedDistanceField;
	float r = inRadius + inPadding;
	AABox bounds(Vec3(-r, -r, -r), Vec3(r, r, r));
	auto fn = [inRadius](Vec3Arg p) -> float { return p.Length() - inRadius; };
	if (!field->BuildFromFunction(bounds, inCellSize, fn, inBandWidth))
		return nullptr;
	return field;
}

Vec3 SignedDistanceField::WorldToGrid(Vec3Arg inPoint) const
{
	if (mCellSize <= 0.0f)
		return Vec3::sZero();
	return (inPoint - mBounds.mMin) / mCellSize;
}

float SignedDistanceField::Sample(Vec3Arg inPoint) const
{
	if (!IsValid())
		return FLT_MAX;
	Vec3 g = WorldToGrid(inPoint);
	auto clampIdx = [](float v, uint32 dim) -> float { return Clamp(v, 0.0f, float(dim - 1)); };
	float fx = clampIdx(g.GetX(), mDims[0]);
	float fy = clampIdx(g.GetY(), mDims[1]);
	float fz = clampIdx(g.GetZ(), mDims[2]);
	uint x0 = uint(fx), y0 = uint(fy), z0 = uint(fz);
	uint x1 = std::min(x0 + 1, mDims[0] - 1), y1 = std::min(y0 + 1, mDims[1] - 1), z1 = std::min(z0 + 1, mDims[2] - 1);
	float tx = fx - float(x0), ty = fy - float(y0), tz = fz - float(z0);
	auto v = [&](uint x, uint y, uint z) -> float { return SampleNodeValue(x, y, z); };
	float c000 = v(x0, y0, z0), c100 = v(x1, y0, z0), c010 = v(x0, y1, z0), c110 = v(x1, y1, z0);
	float c001 = v(x0, y0, z1), c101 = v(x1, y0, z1), c011 = v(x0, y1, z1), c111 = v(x1, y1, z1);
	float c00 = c000 + tx * (c100 - c000), c10 = c010 + tx * (c110 - c010);
	float c01 = c001 + tx * (c101 - c001), c11 = c011 + tx * (c111 - c011);
	float c0 = c00 + ty * (c10 - c00), c1 = c01 + ty * (c11 - c01);
	float result = c0 + tz * (c1 - c0);
	// Extend the field outside the grid bounds: distance grows by the amount
	// the point lies outside the clamped position. This keeps the field
	// (approximately) Lipschitz outside the grid so sphere marching from
	// outside the bounds behaves correctly instead of seeing a constant
	// edge value.
	Vec3 clamped = Vec3::sMax(Vec3::sMin(inPoint, mBounds.mMax), mBounds.mMin);
	Vec3 delta = inPoint - clamped;
	float outsideDist = delta.Length();
	if (outsideDist > 0.0f)
		result += outsideDist;
	return result;
}

Vec3 SignedDistanceField::SampleGradient(Vec3Arg inPoint) const
{
	if (!IsValid())
		return Vec3::sZero();
	float h = mCellSize;
	Vec3 dx(h, 0, 0), dy(0, h, 0), dz(0, 0, h);
	Vec3 g((Sample(inPoint + dx) - Sample(inPoint - dx)) / (2.0f * h),
		(Sample(inPoint + dy) - Sample(inPoint - dy)) / (2.0f * h),
		(Sample(inPoint + dz) - Sample(inPoint - dz)) / (2.0f * h));
	float len = g.Length();
	if (len < 1e-12f)
		return Vec3::sAxisY();
	return g / len;
}

bool SignedDistanceField::PushOut(Vec3Arg inPoint, float inRadius, Vec3 &outCorrected, Vec3 &outNormal, float &outDepth) const
{
	if (!IsValid())
		return false;
	float d = Sample(inPoint);
	float penetration = inRadius - d;
	if (penetration <= 0.0f)
		return false;
	outNormal = SampleGradient(inPoint);
	outDepth = penetration;
	outCorrected = inPoint + outNormal * penetration;
	return true;
}


bool SignedDistanceField::SetRawData(const AABox &inBounds, float inCellSize, uint32 inDims[3], const float *inValues, uint64 inNumValues)
{
	Reset();
	if (inCellSize <= 0.0f || !inValues || inDims[0] == 0 || inDims[1] == 0 || inDims[2] == 0)
		return false;
	uint64 total = uint64(inDims[0]) * inDims[1] * inDims[2];
	if (total != inNumValues || total > 512ull * 1024 * 1024)
		return false;
	mBounds = inBounds;
	mCellSize = inCellSize;
	mDims[0] = inDims[0]; mDims[1] = inDims[1]; mDims[2] = inDims[2];
	mValues.assign(inValues, inValues + size_t(total));
	return true;
}

float SignedDistanceField::SampleNodeValue(uint inX, uint inY, uint inZ) const
{
	if (!IsNarrowBand())
		return mValues[Index(inX, inY, inZ)];
	uint32 blockIdx = BlockIndex(inX / cBlockSize, inY / cBlockSize, inZ / cBlockSize);
	uint32 state = mBlockStates[blockIdx];
	if (state == 0)
		return mBandWidth; // block entirely outside the band
	if (state == 1)
		return -mBandWidth; // block entirely inside the band
	uint32 offset = mBlockOffsets[blockIdx];
	uint32 lx = inX % cBlockSize, ly = inY % cBlockSize, lz = inZ % cBlockSize;
	return mBandValues[offset + lx + cBlockSize * (ly + cBlockSize * lz)];
}

bool SignedDistanceField::ExtractNarrowBand(float inBandWidth)
{
	if (!(inBandWidth > 0.0f) || mValues.empty() || mDims[0] == 0 || mDims[1] == 0 || mDims[2] == 0)
	{
		Reset();
		return false;
	}
	const uint64 denseNodes = uint64(mDims[0]) * mDims[1] * mDims[2];
	for (uint a = 0; a < 3; ++a)
		mBlockDims[a] = (mDims[a] + cBlockSize - 1) / cBlockSize;
	const uint64 numBlocks = uint64(mBlockDims[0]) * mBlockDims[1] * mBlockDims[2];
	JPH_ASSERT(numBlocks <= denseNodes);

	mBlockStates.resize(size_t(numBlocks));
	mBlockOffsets.resize(size_t(numBlocks));
	for (uint64 i = 0; i < numBlocks; ++i)
	{
		mBlockStates[size_t(i)] = 2;
		mBlockOffsets[size_t(i)] = UINT32_MAX;
	}
	mBandValues.clear();

	for (uint bz = 0; bz < mBlockDims[2]; ++bz)
		for (uint by = 0; by < mBlockDims[1]; ++by)
			for (uint bx = 0; bx < mBlockDims[0]; ++bx)
			{
				uint x0 = bx * cBlockSize, y0 = by * cBlockSize, z0 = bz * cBlockSize;
				uint x1 = std::min(x0 + cBlockSize, mDims[0]), y1 = std::min(y0 + cBlockSize, mDims[1]), z1 = std::min(z0 + cBlockSize, mDims[2]);
				float mn = FLT_MAX, mx = -FLT_MAX;
				for (uint z = z0; z < z1; ++z)
					for (uint y = y0; y < y1; ++y)
						for (uint x = x0; x < x1; ++x)
						{
							float v = mValues[Index(x, y, z)];
							mn = std::min(mn, v);
							mx = std::max(mx, v);
						}
				uint32 blockIdx = BlockIndex(bx, by, bz);
				if (mn > inBandWidth)
				{
					mBlockStates[blockIdx] = 0; // entirely outside
					continue;
				}
				if (mx < -inBandWidth)
				{
					mBlockStates[blockIdx] = 1; // entirely inside
					continue;
				}
				// Block intersects the band: keep exact values (edge-replicated
				// padding for partial blocks at the grid boundary).
				if (uint64(mBandValues.size()) + cBlockNodes > denseNodes * 2ull || mBandValues.size() > UINT32_MAX - cBlockNodes)
				{
					// Pathological padding blow-up (very anisotropic grids):
					// keep the dense representation instead of a band.
					mBlockStates.clear();
					mBlockOffsets.clear();
					mBandValues.clear();
					mBlockDims[0] = mBlockDims[1] = mBlockDims[2] = 0;
					return true;
				}
				uint32 offset = uint32(mBandValues.size());
				mBlockOffsets[blockIdx] = offset;
				mBandValues.resize(size_t(offset) + cBlockNodes);
				for (uint32 lz = 0; lz < cBlockSize; ++lz)
				{
					uint nz = std::min(z0 + lz, mDims[2] - 1);
					for (uint32 ly = 0; ly < cBlockSize; ++ly)
					{
						uint ny = std::min(y0 + ly, mDims[1] - 1);
						for (uint32 lx = 0; lx < cBlockSize; ++lx)
						{
							uint nx = std::min(x0 + lx, mDims[0] - 1);
							mBandValues[offset + lx + cBlockSize * (ly + cBlockSize * lz)] = mValues[Index(nx, ny, nz)];
						}
					}
				}
			}
	mBandWidth = inBandWidth;
	Array<float> empty;
	mValues.swap(empty); // release dense storage
	return true;
}

bool SignedDistanceField::SetBandData(const AABox &inBounds, float inCellSize, uint32 inDims[3], float inBandWidth, uint32 inBlockDims[3], const uint32 *inBlockStates, const uint32 *inBlockOffsets, const float *inBandValues, uint64 inNumBlockStates, uint64 inNumBandValues)
{
	Reset();
	if (!(inCellSize > 0.0f) || !(inBandWidth > 0.0f) || !inDims || !inBlockDims || !inBlockStates || !inBlockOffsets || !inBandValues)
		return false;
	if (inDims[0] == 0 || inDims[1] == 0 || inDims[2] == 0)
		return false;
	for (uint a = 0; a < 3; ++a)
		if (inBlockDims[a] != (inDims[a] + cBlockSize - 1) / cBlockSize)
			return false;
	uint64 total = uint64(inDims[0]) * inDims[1] * inDims[2];
	if (total > 512ull * 1024 * 1024)
		return false;
	uint64 numBlocks = uint64(inBlockDims[0]) * inBlockDims[1] * inBlockDims[2];
	if (inNumBlockStates != numBlocks)
		return false;
	uint64 numStored = 0;
	for (uint64 i = 0; i < numBlocks; ++i)
	{
		if (inBlockStates[i] > 2)
			return false;
		if (inBlockStates[i] == 2)
		{
			++numStored;
			if (uint64(inBlockOffsets[i]) + cBlockNodes > inNumBandValues)
				return false;
		}
	}
	if (numStored * cBlockNodes != inNumBandValues)
		return false;
	mBounds = inBounds;
	mCellSize = inCellSize;
	mDims[0] = inDims[0]; mDims[1] = inDims[1]; mDims[2] = inDims[2];
	mBandWidth = inBandWidth;
	mBlockDims[0] = inBlockDims[0]; mBlockDims[1] = inBlockDims[1]; mBlockDims[2] = inBlockDims[2];
	mBlockStates.assign(inBlockStates, inBlockStates + size_t(numBlocks));
	mBlockOffsets.assign(inBlockOffsets, inBlockOffsets + size_t(numBlocks));
	mBandValues.assign(inBandValues, inBandValues + size_t(inNumBandValues));
	return true;
}

void SignedDistanceField::SaveBinaryState(StreamOut &inStream) const
{
	const uint32 cVersion = 2;
	inStream.Write(cVersion);
	inStream.Write(mCellSize);
	inStream.Write(mDims[0]);
	inStream.Write(mDims[1]);
	inStream.Write(mDims[2]);
	inStream.Write(mBounds.mMin);
	inStream.Write(mBounds.mMax);
	inStream.Write(mBandWidth);
	if (IsNarrowBand())
	{
		inStream.Write(mBlockDims[0]);
		inStream.Write(mBlockDims[1]);
		inStream.Write(mBlockDims[2]);
		inStream.Write(mBlockStates);
		inStream.Write(mBlockOffsets);
		inStream.Write(mBandValues);
	}
	else
	{
		inStream.Write(mValues);
	}
}

bool SignedDistanceField::RestoreBinaryState(StreamIn &inStream)
{
	Reset();
	uint32 version = 0;
	inStream.Read(version);
	if (inStream.IsFailed() || inStream.IsEOF())
		return false;
	float cellSize = 0.0f;
	uint32 dims[3] = { 0, 0, 0 };
	Vec3 mn, mx;
	if (version == 1)
	{
		// Legacy dense layout (no band width field).
		Array<float> values;
		inStream.Read(cellSize);
		inStream.Read(dims[0]);
		inStream.Read(dims[1]);
		inStream.Read(dims[2]);
		inStream.Read(mn);
		inStream.Read(mx);
		inStream.Read(values);
		if (inStream.IsFailed() || inStream.IsEOF())
		{
			Reset();
			return false;
		}
		uint64 total = uint64(dims[0]) * dims[1] * dims[2];
		if (cellSize <= 0.0f || dims[0] == 0 || dims[1] == 0 || dims[2] == 0 || total != values.size() || total > 512ull * 1024 * 1024)
		{
			Reset();
			return false;
		}
		return SetRawData(AABox(mn, mx), cellSize, dims, values.data(), values.size());
	}
	if (version != 2)
	{
		Reset();
		return false;
	}
	float bandWidth = 0.0f;
	inStream.Read(cellSize);
	inStream.Read(dims[0]);
	inStream.Read(dims[1]);
	inStream.Read(dims[2]);
	inStream.Read(mn);
	inStream.Read(mx);
	inStream.Read(bandWidth);
	if (inStream.IsFailed() || inStream.IsEOF())
	{
		Reset();
		return false;
	}
	if (!(bandWidth > 0.0f))
	{
		// Dense mode.
		Array<float> values;
		inStream.Read(values);
		if (inStream.IsFailed() || inStream.IsEOF())
		{
			Reset();
			return false;
		}
		uint64 total = uint64(dims[0]) * dims[1] * dims[2];
		if (cellSize <= 0.0f || dims[0] == 0 || dims[1] == 0 || dims[2] == 0 || total != values.size() || total > 512ull * 1024 * 1024)
		{
			Reset();
			return false;
		}
		return SetRawData(AABox(mn, mx), cellSize, dims, values.data(), values.size());
	}
	// Narrow-band mode.
	uint32 blockDims[3] = { 0, 0, 0 };
	Array<uint32> blockStates, blockOffsets;
	Array<float> bandValues;
	inStream.Read(blockDims[0]);
	inStream.Read(blockDims[1]);
	inStream.Read(blockDims[2]);
	inStream.Read(blockStates);
	inStream.Read(blockOffsets);
	inStream.Read(bandValues);
	if (inStream.IsFailed() || inStream.IsEOF())
	{
		Reset();
		return false;
	}
	return SetBandData(AABox(mn, mx), cellSize, dims, bandWidth, blockDims, blockStates.data(), blockOffsets.data(), bandValues.data(), blockStates.size(), bandValues.size());
}

JPH_NAMESPACE_END
