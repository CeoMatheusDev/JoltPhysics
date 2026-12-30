// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Particles/ParticleComputeBackend.h>
#include <Jolt/Physics/Particles/ParticleSystem.h>
#include <Jolt/Compute/ComputeSystem.h>
#include <cmath>
#include <cstring>

JPH_NAMESPACE_BEGIN

EParticleComputeBackend ParticleComputeBackend::SelectBackend(EParticleComputeBackend inRequested)
{
	mRequestedBackend = inRequested;
	mFallbackReason.clear();
	switch (inRequested)
	{
	case EParticleComputeBackend::CPU:
		mActiveBackend = EParticleComputeBackend::CPU;
		break;
	case EParticleComputeBackend::EmulatedDevice:
		// Software device: kernels run on host memory through EmulatedDeviceBuffer
		// staging. This is a development/parity backend, NOT GPU hardware.
		mActiveBackend = EParticleComputeBackend::EmulatedDevice;
		break;
	case EParticleComputeBackend::CUDA:
		mActiveBackend = EParticleComputeBackend::CPU;
		mFallbackReason = "CUDA backend is an extension point and is not implemented yet; falling back to CPU reference backend.";
		break;
	case EParticleComputeBackend::HIP:
		mActiveBackend = EParticleComputeBackend::CPU;
		mFallbackReason = "HIP backend is an extension point and is not implemented yet; falling back to CPU reference backend.";
		break;
	default:
	{
		// GPU backends go through Jolt's ComputeSystem abstraction. Probe it:
		// if creation fails on this platform we fall back to CPU honestly.
		String info;
		if (ProbeJoltComputeSystem(info))
		{
			// A compute system exists, but particle kernels are not yet
			// dispatched to it (shader work is tracked in PhysicsExpansion.md);
			// stay on the CPU reference and say so.
			mActiveBackend = EParticleComputeBackend::CPU;
			mFallbackReason = "GPU compute system available (" + info + ") but particle GPU kernels are not implemented yet; using CPU reference backend.";
		}
		else
		{
			mActiveBackend = EParticleComputeBackend::CPU;
			mFallbackReason = info;
		}
		break;
	}
	}
	return mActiveBackend;
}

bool ParticleComputeBackend::ProbeJoltComputeSystem(String &outInfo)
{
	ComputeSystemResult result = CreateComputeSystem();
	if (result.HasError())
	{
		outInfo = String("No Jolt compute system available on this platform: ") + result.GetError().c_str();
		return false;
	}
	outInfo = "Jolt ComputeSystem created successfully";
	return true;
}

void ParticleComputeBackend::ComputeDensitiesCPU(const ParticleSystem &inSystem, Array<float> &outDensity) const
{
	// Const-correct density pass: uses the system's grid through a const view.
	// ParticleSystem::SolveSPH performs the authoritative in-place pass; here we
	// recompute densities from positions using the same Poly6 kernel, building
	// neighbour lists via a temporary spatial hash over raw arrays (no mutation).
	uint n = inSystem.GetNumParticles();
	outDensity.resize(n, 0.0f);
	float h = inSystem.GetSettings().mSmoothingLength;
	if (h <= 0.0f)
		h = 0.1f;
	float selfW = ParticleSystem::Poly6Kernel(0.0f, h);
	for (uint i = 0; i < n; ++i)
	{
		float invMassI = inSystem.GetInvMass(i);
		if (invMassI <= 0.0f)
			continue;
		float massI = 1.0f / invMassI;
		Vec3 pi = inSystem.GetPosition(i);
		float rho = massI * selfW;
		// O(n^2) reference loop - this is the parity reference kernel, not the production path.
		for (uint j = 0; j < n; ++j)
		{
			if (j == i)
				continue;
			float invMassJ = inSystem.GetInvMass(j);
			if (invMassJ <= 0.0f)
				continue;
			float d2 = (pi - inSystem.GetPosition(j)).LengthSq();
			if (d2 < h * h)
				rho += (1.0f / invMassJ) * ParticleSystem::Poly6Kernel(d2, h);
		}
		outDensity[i] = rho;
	}
}

float ParticleComputeBackend::ComputeDEMNormalForce(float inOverlap, float inRelNormalVelocity, float inEffectiveRadius, float inYoungsModulus, float inPoissonRatio, float inDampingCoefficient) const
{
	if (inOverlap <= 0.0f)
		return 0.0f;
	float nu = Clamp(inPoissonRatio, 0.0f, 0.49f);
	float eStar = inYoungsModulus / (2.0f * (1.0f - nu * nu));
	float kn = 2.0f * eStar * std::sqrt(std::max(inEffectiveRadius, 0.0f)) * std::sqrt(inOverlap);
	kn = std::max(kn, 1.0f);
	float fn = kn * inOverlap - inDampingCoefficient * inRelNormalVelocity;
	return std::max(fn, 0.0f);
}

// ---- EmulatedDeviceBuffer -------------------------------------------------------

void EmulatedDeviceBuffer::Upload(const void *inData, size_t inBytes)
{
	size_t words = (inBytes + sizeof(float) - 1) / sizeof(float);
	if (mWords.size() < words)
		mWords.resize(words);
	if (inData && inBytes > 0)
		std::memcpy(mWords.data(), inData, inBytes);
}

void EmulatedDeviceBuffer::Download(void *outData, size_t inBytes) const
{
	if (outData && inBytes > 0)
	{
		JPH_ASSERT(inBytes <= mWords.size() * sizeof(float));
		std::memcpy(outData, mWords.data(), std::min(inBytes, mWords.size() * sizeof(float)));
	}
}

// ---- Neighbour CSR ---------------------------------------------------------

void ParticleComputeBackend::BuildNeighborCSR(const ParticleSystem &inSystem, Array<uint> &outOffsets, Array<uint> &outIndices) const
{
	const uint n = inSystem.GetNumParticles();
	const float h = inSystem.GetSettings().mSmoothingLength;
	const SpatialHashGrid &grid = inSystem.GetGrid();
	outOffsets.resize(n + 1, 0);
	outIndices.clear();
	for (uint i = 0; i < n; ++i)
	{
		Vec3 pi = inSystem.GetPosition(i);
		grid.ForEachNeighbor(i, pi, h, [&](uint j, Vec3Arg, float) {
			outIndices.push_back(j);
		});
		outOffsets[i + 1] = uint(outIndices.size());
	}
}

// ---- SPH kernels ------------------------------------------------------------

void ParticleComputeBackend::KernelSPHDensity(const float *inPosX, const float *inPosY, const float *inPosZ, const float *inInvMass,
	const uint *inNeighborOffsets, const uint *inNeighborIndices, uint inNumParticles, float inH,
	float inRestDensity, float inGasConstant, float *outDensity, float *outPressure)
{
	const float selfW = ParticleSystem::Poly6Kernel(0.0f, inH);
	for (uint i = 0; i < inNumParticles; ++i)
	{
		if (inInvMass[i] <= 0.0f)
			continue; // pinned: outputs left untouched (matches the CPU pass)
		const float massI = 1.0f / inInvMass[i];
		const float px = inPosX[i], py = inPosY[i], pz = inPosZ[i];
		float rho = massI * selfW;
		for (uint k = inNeighborOffsets[i]; k < inNeighborOffsets[i + 1]; ++k)
		{
			const uint j = inNeighborIndices[k];
			const float massJ = inInvMass[j] > 0.0f ? 1.0f / inInvMass[j] : massI;
			const float dx = px - inPosX[j];
			const float dy = py - inPosY[j];
			const float dz = pz - inPosZ[j];
			const float d2 = dx * dx + dy * dy + dz * dz;
			rho += massJ * ParticleSystem::Poly6Kernel(d2, inH);
		}
		outDensity[i] = rho;
		const float lo = 0.5f * inRestDensity, hi = 1.5f * inRestDensity;
		const float rhoEOS = rho < lo ? lo : (rho > hi ? hi : rho);
		const float press = inGasConstant * (rhoEOS - inRestDensity);
		outPressure[i] = std::max(press, 0.0f);
	}
}

void ParticleComputeBackend::KernelSPHForce(const float *inPosX, const float *inPosY, const float *inPosZ,
	const float *inVelX, const float *inVelY, const float *inVelZ, const float *inInvMass,
	const float *inDensity, const float *inPressure,
	const uint *inNeighborOffsets, const uint *inNeighborIndices, uint inNumParticles, float inH,
	float inViscosity, float inSurfaceTension, float *ioAccelX, float *ioAccelY, float *ioAccelZ)
{
	for (uint i = 0; i < inNumParticles; ++i)
	{
		if (inInvMass[i] <= 0.0f)
			continue;
		const float px = inPosX[i], py = inPosY[i], pz = inPosZ[i];
		const float vx = inVelX[i], vy = inVelY[i], vz = inVelZ[i];
		float fx = 0.0f, fy = 0.0f, fz = 0.0f;
		for (uint k = inNeighborOffsets[i]; k < inNeighborOffsets[i + 1]; ++k)
		{
			const uint j = inNeighborIndices[k];
			const float dx = px - inPosX[j];
			const float dy = py - inPosY[j];
			const float dz = pz - inPosZ[j];
			const float d2 = dx * dx + dy * dy + dz * dz;
			const float dist = std::sqrt(d2);
			if (dist < 1e-9f)
				continue;
			const float invDist = 1.0f / dist;
			const float dirx = dx * invDist, diry = dy * invDist, dirz = dz * invDist;
			const float massJ = inInvMass[j] > 0.0f ? 1.0f / inInvMass[j] : 0.0f;
			const float rhoI = std::max(inDensity[i], 1e-6f), rhoJ = std::max(inDensity[j], 1e-6f);
			const float gradW = ParticleSystem::SpikyKernelGradientScale(dist, inH);
			const float pressTerm = (inPressure[i] / (rhoI * rhoI) + inPressure[j] / (rhoJ * rhoJ));
			const float pressCoeff = massJ * pressTerm * gradW;
			fx += dirx * pressCoeff;
			fy += diry * pressCoeff;
			fz += dirz * pressCoeff;
			const float lap = ParticleSystem::ViscosityKernelLaplacian(dist, inH);
			const float rhoBar = 0.5f * (rhoI + rhoJ);
			const float viscCoeff = inViscosity * massJ / rhoBar * lap;
			fx += (inVelX[j] - vx) * viscCoeff;
			fy += (inVelY[j] - vy) * viscCoeff;
			fz += (inVelZ[j] - vz) * viscCoeff;
			if (inSurfaceTension > 0.0f)
			{
				const float cohCoeff = inSurfaceTension * massJ * gradW * 0.01f;
				fx -= dirx * cohCoeff;
				fy -= diry * cohCoeff;
				fz -= dirz * cohCoeff;
			}
		}
		ioAccelX[i] += fx;
		ioAccelY[i] += fy;
		ioAccelZ[i] += fz;
	}
}

// ---- PBD kernel --------------------------------------------------------------

void ParticleComputeBackend::KernelPBDDistance(float *ioPosX, float *ioPosY, float *ioPosZ, const float *inInvMass,
	const uint *inIndexA, const uint *inIndexB, const float *inRestLength, const float *inCompliance,
	float *ioLambda, uint inNumConstraints, float inDt)
{
	const float dt2 = inDt * inDt;
	for (uint c = 0; c < inNumConstraints; ++c)
	{
		const uint a = inIndexA[c], b = inIndexB[c];
		const float w1 = inInvMass[a], w2 = inInvMass[b];
		const float wSum = w1 + w2;
		const float rest = inRestLength[c];
		if (wSum <= 0.0f || rest <= 0.0f)
			continue;
		float dx = ioPosX[b] - ioPosX[a];
		float dy = ioPosY[b] - ioPosY[a];
		float dz = ioPosZ[b] - ioPosZ[a];
		const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
		if (len < 1e-12f)
			continue;
		const float C = len - rest;
		const float alphaTilde = inCompliance[c] / dt2;
		const float denom = wSum + alphaTilde;
		const float lambda = -(C + alphaTilde * ioLambda[c]) / denom;
		ioLambda[c] += lambda;
		const float s = lambda / len;
		ioPosX[a] -= dx * s * w1; ioPosY[a] -= dy * s * w1; ioPosZ[a] -= dz * s * w1;
		ioPosX[b] += dx * s * w2; ioPosY[b] += dy * s * w2; ioPosZ[b] += dz * s * w2;
	}
}

// ---- FEM kernels (scalar 3x3, column-major float[9]) --------------------------

namespace
{
	/// Determinant of a column-major 3x3: m[col*3+row].
	inline float sDet3(const float *m)
	{
		return m[0] * (m[4] * m[8] - m[5] * m[7])
		     - m[3] * (m[1] * m[8] - m[2] * m[7])
		     + m[6] * (m[1] * m[5] - m[2] * m[4]);
	}

	/// Inverse of a column-major 3x3 (assumes det != 0; caller sanitizes).
	inline void sInv3(const float *m, float det, float *outInv)
	{
		const float invDet = 1.0f / det;
		outInv[0] = (m[4] * m[8] - m[5] * m[7]) * invDet;
		outInv[1] = (m[2] * m[7] - m[1] * m[8]) * invDet;
		outInv[2] = (m[1] * m[5] - m[2] * m[4]) * invDet;
		outInv[3] = (m[5] * m[6] - m[3] * m[8]) * invDet;
		outInv[4] = (m[0] * m[8] - m[2] * m[6]) * invDet;
		outInv[5] = (m[2] * m[3] - m[0] * m[5]) * invDet;
		outInv[6] = (m[3] * m[7] - m[4] * m[6]) * invDet;
		outInv[7] = (m[1] * m[6] - m[0] * m[7]) * invDet;
		outInv[8] = (m[0] * m[4] - m[1] * m[3]) * invDet;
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

	/// C = A * B (column-major 3x3).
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

	/// Corotational stress for one element; false when the polar
	/// decomposition fails (caller falls back to Neo-Hookean).
	bool sKernelCorotationalStress(const float *inF, float inMu, float inLambda, float *outP)
	{
		const float det = sDet3(inF);
		if (!std::isfinite(det) || std::fabs(det) < 1e-14f || !sFinite9(inF))
			return false;
		float finv[9], finvT[9];
		sInv3(inF, det, finv);
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 3; ++c)
				finvT[r + 3 * c] = finv[c + 3 * r];
		if (!sFinite9(finvT))
			return false;
		const float nF = sFrob3(inF);
		const float nFinvT = sFrob3(finvT);
		if (!(nF > 0.0f) || !(nFinvT > 0.0f))
			return false;
		float X[9];
		const float scale = 1.0f / std::sqrt(nF * nFinvT);
		for (int i = 0; i < 9; ++i)
			X[i] = inF[i] * scale;
		for (int iter = 0; iter < 24; ++iter)
		{
			float xInv[9], xInvT[9];
			sInv3(X, sDet3(X), xInv);
			for (int r = 0; r < 3; ++r)
				for (int c = 0; c < 3; ++c)
					xInvT[r + 3 * c] = xInv[c + 3 * r];
			if (!sFinite9(xInvT))
				return false;
			float diff = 0.0f;
			for (int i = 0; i < 9; ++i)
			{
				const float nv = 0.5f * (X[i] + xInvT[i]);
				const float d = nv - X[i];
				diff += d * d;
				X[i] = nv;
			}
			if (std::sqrt(diff) < 1e-7f)
				break;
		}
		// Validate orthogonality (X^T X ~ I).
		float xt[9], xtx[9];
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 3; ++c)
				xt[r + 3 * c] = X[c + 3 * r];
		sMul3(xt, X, xtx);
		float orthoErr = 0.0f;
		for (int i = 0; i < 9; ++i)
		{
			const float expect = (i % 4 == 0) ? 1.0f : 0.0f; // diagonal entries 0,4,8
			const float d = xtx[i] - expect;
			orthoErr += d * d;
		}
		if (std::sqrt(orthoErr) > 1e-3f)
			return false;
		// U = R^T F, symmetrized; eps = U - I; Phat = 2 mu eps + lambda tr(eps) I; P = R Phat.
		float U[9], eps[9], phat[9];
		sMul3(xt, inF, U);
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 3; ++c)
			{
				const float sym = 0.5f * (U[r + 3 * c] + U[c + 3 * r]);
				eps[r + 3 * c] = sym - (r == c ? 1.0f : 0.0f);
			}
		const float tr = eps[0] + eps[4] + eps[8];
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 3; ++c)
				phat[r + 3 * c] = eps[r + 3 * c] * (2.0f * inMu) + (r == c ? inLambda * tr : 0.0f);
		sMul3(X, phat, outP);
		return sFinite9(outP);
	}
}

void ParticleComputeBackend::KernelFEMStress(const float *inPositions, const uint *inTetIndices, const float *inDmInv,
	const float *inVolume, const float *inMu, const float *inLambda, uint inNumTets,
	bool inCorotational, float *outStress)
{
	(void)inVolume;
	for (uint t = 0; t < inNumTets; ++t)
	{
		const uint *idx = inTetIndices + 4 * t;
		const float *dmInv = inDmInv + 9 * t;
		float ds[9];
		for (int c = 0; c < 3; ++c)
		{
			const float *pa = inPositions + 3 * idx[0];
			const float *pb = inPositions + 3 * idx[1 + c];
			ds[0 + 3 * c] = pb[0] - pa[0];
			ds[1 + 3 * c] = pb[1] - pa[1];
			ds[2 + 3 * c] = pb[2] - pa[2];
		}
		float F[9];
		sMul3(ds, dmInv, F);
		float *P = outStress + 9 * t;
		if (inCorotational && sKernelCorotationalStress(F, inMu[t], inLambda[t], P))
			continue;
		// Neo-Hookean (mirrors FEMBody::ComputeStress safeguards).
		const float J = sDet3(F);
		float finv[9], finvT[9];
		if (std::fabs(J) > 1e-20f)
			sInv3(F, J, finv);
		else
			for (int i = 0; i < 9; ++i)
				finv[i] = 0.0f;
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 3; ++c)
				finvT[r + 3 * c] = finv[c + 3 * r];
		for (int c = 0; c < 3; ++c)
		{
			if (!std::isfinite(finvT[0 + 3 * c]) || !std::isfinite(finvT[1 + 3 * c]) || !std::isfinite(finvT[2 + 3 * c]))
			{
				finvT[0 + 3 * c] = 0.0f;
				finvT[1 + 3 * c] = 0.0f;
				finvT[2 + 3 * c] = 0.0f;
			}
		}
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
		const float mu = inMu[t], lambdaLnJ = inLambda[t] * lnJ;
		for (int i = 0; i < 9; ++i)
			P[i] = (F[i] - finvT[i]) * mu + finvT[i] * lambdaLnJ;
	}
}

void ParticleComputeBackend::KernelFEMAssemble(const float *inStress, const float *inDmInv, const float *inVolume,
	const uint *inTetIndices, uint inNumTets, uint inNumVertices, float *outForces)
{
	for (uint i = 0; i < 3 * inNumVertices; ++i)
		outForces[i] = 0.0f;
	for (uint t = 0; t < inNumTets; ++t)
	{
		const float *P = inStress + 9 * t;
		const float *dmInv = inDmInv + 9 * t;
		// H = P * DmInv^T * V (DmInv^T[col*3+row] = DmInv[row*3+col]).
		float dmInvT[9];
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 3; ++c)
				dmInvT[r + 3 * c] = dmInv[c + 3 * r];
		float H[9];
		sMul3(P, dmInvT, H);
		const float vol = inVolume[t];
		for (int i = 0; i < 9; ++i)
			H[i] *= vol;
		const uint *idx = inTetIndices + 4 * t;
		float f[3][3];
		for (int a = 0; a < 3; ++a)
			for (int r = 0; r < 3; ++r)
				f[a][r] = -H[r + 3 * a];
		for (int a = 0; a < 3; ++a)
		{
			float *dst = outForces + 3 * idx[1 + a];
			dst[0] += f[a][0];
			dst[1] += f[a][1];
			dst[2] += f[a][2];
		}
		float *dst0 = outForces + 3 * idx[0];
		dst0[0] -= (f[0][0] + f[1][0] + f[2][0]);
		dst0[1] -= (f[0][1] + f[1][1] + f[2][1]);
		dst0[2] -= (f[0][2] + f[1][2] + f[2][2]);
	}
}

// ---- SDF kernels ---------------------------------------------------------------

namespace
{
	inline float sClampIdx(float v, uint dim)
	{
		return v < 0.0f ? 0.0f : (v > float(dim - 1) ? float(dim - 1) : v);
	}

	float sSampleDense(const float *inValues, uint inDimX, uint inDimY, uint inDimZ,
		float inCellSize, const float *inBoundsMin, float px, float py, float pz)
	{
		const float gx = (px - inBoundsMin[0]) / inCellSize;
		const float gy = (py - inBoundsMin[1]) / inCellSize;
		const float gz = (pz - inBoundsMin[2]) / inCellSize;
		const float fx = sClampIdx(gx, inDimX), fy = sClampIdx(gy, inDimY), fz = sClampIdx(gz, inDimZ);
		const uint x0 = uint(fx), y0 = uint(fy), z0 = uint(fz);
		const uint x1 = std::min(x0 + 1, inDimX - 1), y1 = std::min(y0 + 1, inDimY - 1), z1 = std::min(z0 + 1, inDimZ - 1);
		const float tx = fx - float(x0), ty = fy - float(y0), tz = fz - float(z0);
		auto v = [&](uint x, uint y, uint z) -> float { return inValues[x + inDimX * (y + inDimY * z)]; };
		const float c00 = v(x0, y0, z0) + tx * (v(x1, y0, z0) - v(x0, y0, z0));
		const float c10 = v(x0, y1, z0) + tx * (v(x1, y1, z0) - v(x0, y1, z0));
		const float c01 = v(x0, y0, z1) + tx * (v(x1, y0, z1) - v(x0, y0, z1));
		const float c11 = v(x0, y1, z1) + tx * (v(x1, y1, z1) - v(x0, y1, z1));
		const float c0 = c00 + ty * (c10 - c00);
		const float c1 = c01 + ty * (c11 - c01);
		float result = c0 + tz * (c1 - c0);
		// Outside-grid Lipschitz extension (mirrors SignedDistanceField::Sample).
		const float cx = std::max(std::min(px, inBoundsMin[0] + float(inDimX - 1) * inCellSize), inBoundsMin[0]);
		const float cy = std::max(std::min(py, inBoundsMin[1] + float(inDimY - 1) * inCellSize), inBoundsMin[1]);
		const float cz = std::max(std::min(pz, inBoundsMin[2] + float(inDimZ - 1) * inCellSize), inBoundsMin[2]);
		const float dx = px - cx, dy = py - cy, dz = pz - cz;
		const float outsideDist = std::sqrt(dx * dx + dy * dy + dz * dz);
		if (outsideDist > 0.0f)
			result += outsideDist;
		return result;
	}

	void sGradientDense(const float *inValues, uint inDimX, uint inDimY, uint inDimZ,
		float inCellSize, const float *inBoundsMin, float px, float py, float pz, float outG[3])
	{
		const float h = inCellSize;
		const float gx = (sSampleDense(inValues, inDimX, inDimY, inDimZ, inCellSize, inBoundsMin, px + h, py, pz)
		                - sSampleDense(inValues, inDimX, inDimY, inDimZ, inCellSize, inBoundsMin, px - h, py, pz)) / (2.0f * h);
		const float gy = (sSampleDense(inValues, inDimX, inDimY, inDimZ, inCellSize, inBoundsMin, px, py + h, pz)
		                - sSampleDense(inValues, inDimX, inDimY, inDimZ, inCellSize, inBoundsMin, px, py - h, pz)) / (2.0f * h);
		const float gz = (sSampleDense(inValues, inDimX, inDimY, inDimZ, inCellSize, inBoundsMin, px, py, pz + h)
		                - sSampleDense(inValues, inDimX, inDimY, inDimZ, inCellSize, inBoundsMin, px, py, pz - h)) / (2.0f * h);
		const float len = std::sqrt(gx * gx + gy * gy + gz * gz);
		if (len < 1e-12f)
		{
			outG[0] = 0.0f; outG[1] = 1.0f; outG[2] = 0.0f;
			return;
		}
		outG[0] = gx / len;
		outG[1] = gy / len;
		outG[2] = gz / len;
	}
}

void ParticleComputeBackend::KernelSDFSample(const float *inValues, uint inDimX, uint inDimY, uint inDimZ,
	float inCellSize, const float *inBoundsMin, const float *inPoints, uint inNumPoints,
	float *outDistance, float *outGradient)
{
	for (uint i = 0; i < inNumPoints; ++i)
	{
		const float px = inPoints[3 * i], py = inPoints[3 * i + 1], pz = inPoints[3 * i + 2];
		outDistance[i] = sSampleDense(inValues, inDimX, inDimY, inDimZ, inCellSize, inBoundsMin, px, py, pz);
		if (outGradient)
			sGradientDense(inValues, inDimX, inDimY, inDimZ, inCellSize, inBoundsMin, px, py, pz, outGradient + 3 * i);
	}
}

void ParticleComputeBackend::KernelParticleSDFPushOut(const float *inValues, uint inDimX, uint inDimY, uint inDimZ,
	float inCellSize, const float *inBoundsMin, const float *inRadius,
	float *ioPoints, uint inNumPoints, uint8 *outHit)
{
	for (uint i = 0; i < inNumPoints; ++i)
	{
		float *p = ioPoints + 3 * i;
		const float d = sSampleDense(inValues, inDimX, inDimY, inDimZ, inCellSize, inBoundsMin, p[0], p[1], p[2]);
		const float penetration = inRadius[i] - d;
		if (penetration <= 0.0f)
		{
			if (outHit)
				outHit[i] = 0;
			continue;
		}
		float g[3];
		sGradientDense(inValues, inDimX, inDimY, inDimZ, inCellSize, inBoundsMin, p[0], p[1], p[2], g);
		p[0] += g[0] * penetration;
		p[1] += g[1] * penetration;
		p[2] += g[2] * penetration;
		if (outHit)
			outHit[i] = 1;
	}
}

// ---- Reference GLSL sources (UNVERIFIED: not compiled/executed here) ----------

const char * ParticleComputeBackend::GetKernelSourceDensityGLSL()
{
	return R"GLSL(
#version 450
// SPH density + EOS pressure (reference source for a Vulkan/CUDA-class port).
// UNVERIFIED: written for this codebase, not compiled or executed (no shader
// toolchain or GPU device in the development environment). Buffer layout
// matches KernelSPHDensity in ParticleComputeBackend.cpp.
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Pos { vec3 pos[]; };
layout(std430, binding = 1) readonly buffer InvMass { float invMass[]; };
layout(std430, binding = 2) readonly buffer Offsets { uint offsets[]; };
layout(std430, binding = 3) readonly buffer Indices { uint indices[]; };
layout(std430, binding = 4) buffer Density { float density[]; };
layout(std430, binding = 5) buffer Pressure { float pressure[]; };
layout(push_constant) uniform Params { float h; float restDensity; float gasConstant; } pc;
float poly6(float r2, float h) {
    float h2 = h * h;
    if (r2 >= h2) return 0.0;
    float coeff = 315.0 / (64.0 * 3.14159265358979323846 * pow(h, 9.0));
    float d = h2 - r2;
    return coeff * d * d * d;
}
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= density.length()) return;
    float wIm = invMass[i];
    if (wIm <= 0.0) return;               // pinned: outputs untouched (CPU parity)
    float massI = 1.0 / wIm;
    float rho = massI * poly6(0.0, pc.h);
    for (uint k = offsets[i]; k < offsets[i + 1]; ++k) {
        uint j = indices[k];
        float massJ = invMass[j] > 0.0 ? 1.0 / invMass[j] : massI;
        vec3 d = pos[i] - pos[j];
        rho += massJ * poly6(dot(d, d), pc.h);
    }
    density[i] = rho;
    float rhoEOS = clamp(rho, 0.5 * pc.restDensity, 1.5 * pc.restDensity);
    pressure[i] = max(pc.gasConstant * (rhoEOS - pc.restDensity), 0.0);
}
)GLSL";
}

const char * ParticleComputeBackend::GetKernelSourceSDFSampleGLSL()
{
	return R"GLSL(
#version 450
// Dense-grid trilinear SDF sample (reference source for a Vulkan/CUDA-class
// port). UNVERIFIED: not compiled or executed (no shader toolchain or GPU in
// the development environment). Matches KernelSDFSample's dense layout.
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Field { float values[]; };
layout(std430, binding = 1) readonly buffer Points { vec3 points[]; };
layout(std430, binding = 2) buffer Distances { float distances[]; };
layout(push_constant) uniform Params {
    uvec3 dims; float cellSize; vec3 boundsMin;
} pc;
float sampleField(vec3 p) {
    vec3 g = (p - pc.boundsMin) / pc.cellSize;
    vec3 f = clamp(g, vec3(0.0), vec3(pc.dims - 1u));
    uvec3 i0 = uvec3(f);
    uvec3 i1 = min(i0 + 1u, pc.dims - 1u);
    vec3 t = f - vec3(i0);
    auto v = [&](uvec3 c) { return values[c.x + pc.dims.x * (c.y + pc.dims.y * c.z)]; };
    float c00 = mix(v(i0),           v(uvec3(i1.x, i0.y, i0.z)), t.x);
    float c10 = mix(v(uvec3(i0.x, i1.y, i0.z)), v(uvec3(i1.x, i1.y, i0.z)), t.x);
    float c01 = mix(v(uvec3(i0.x, i0.y, i1.z)), v(uvec3(i1.x, i0.y, i1.z)), t.x);
    float c11 = mix(v(uvec3(i0.x, i1.y, i1.z)), v(uvec3(i1.x, i1.y, i1.z)), t.x);
    float result = mix(mix(c00, c10, t.y), mix(c01, c11, t.y), t.z);
    vec3 clamped = clamp(p, pc.boundsMin, pc.boundsMin + vec3(pc.dims - 1u) * pc.cellSize);
    return result + length(p - clamped);   // outside-grid Lipschitz extension
}
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= distances.length()) return;
    distances[i] = sampleField(points[i]);
}
)GLSL";
}


JPH_NAMESPACE_END
