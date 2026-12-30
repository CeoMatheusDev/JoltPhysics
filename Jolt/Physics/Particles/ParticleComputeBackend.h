// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Core/Array.h>
#include <Jolt/Core/NonCopyable.h>
#include <Jolt/Math/Vec3.h>

JPH_NAMESPACE_BEGIN

class ParticleSystem;

/// Compute backend selectable for particle kernels. Jolt's existing
/// ComputeSystem abstracts Vulkan / DirectX 12 / Metal / WebGPU / CPU-compute
/// (see Jolt/Compute). This enum extends that abstraction with the remaining
/// vendor ecosystems (CUDA, HIP) as explicit extension points, plus an
/// EmulatedDevice backend (Phase 4): a software device that executes the
/// same kernel functions on host memory through explicit device buffers
/// (upload -> kernel -> download), exercising the exact data-flow discipline
/// of a GPU dispatch without claiming hardware acceleration. It exists for
/// development and CPU/device parity testing; IsGPUActive() remains false
/// for it. No GPU acceleration is claimed unless a real GPU kernel dispatch
/// succeeds on actual hardware.
enum class EParticleComputeBackend
{
	CPU,
	EmulatedDevice,	///< Software-emulated device (host buffers, explicit staging). NOT a GPU.
	Vulkan,
	DirectX12,
	Metal,
	WebGPU,
	CUDA,	///< Extension point (not yet implemented - falls back to CPU)
	HIP		///< Extension point (not yet implemented - falls back to CPU)
};

/// Device-side buffer for the emulated device backend: an opaque byte blob
/// with explicit upload/download staging, mirroring GPU buffer semantics
/// (kernels only ever see device-side storage; host code copies in/out).
/// On this backend the storage lives in host memory, but the discipline is
/// identical to a real device buffer and the kernels are the same functions
/// a GPU port would launch.
class JPH_EXPORT EmulatedDeviceBuffer : public NonCopyable
{
public:
	JPH_OVERRIDE_NEW_DELETE

	/// Copy host bytes into device storage (grows as needed).
	void					Upload(const void *inData, size_t inBytes);
	/// Copy device bytes back to host storage.
	void					Download(void *outData, size_t inBytes) const;
	/// Device-side view for kernel launches.
	float *					GetData() { return mWords.empty() ? nullptr : mWords.data(); }
	const float *			GetData() const { return mWords.empty() ? nullptr : mWords.data(); }
	size_t					GetSizeBytes() const { return mWords.size() * sizeof(float); }

private:
	Array<float>			mWords;	///< Device-side storage (emulated on host, float-aligned)
};

/// Backend selector + device kernels for particle/FEM/SDF computations.
///
/// The kernel functions below operate purely on flat device buffers (raw
/// pointers + counts), never on host scene objects, so the identical code
/// runs on the emulated device today and can be ported to CUDA/HIP/Vulkan
/// compute shaders (reference GLSL sources are embedded at the bottom of
/// ParticleComputeBackend.cpp; they are NOT compiled or executed in
/// environments without a shader toolchain/GPU and are marked unverified).
/// Kernel math mirrors the CPU solver passes exactly (shared kernel
/// constants via ParticleSystem's static kernel functions); the SPH and
/// PBD kernels preserve per-particle summation order (CSR built in
/// grid-visit order), so results match the CPU paths to float rounding
/// (~1e-7 cross-TU contraction differences; verified over trajectories).
/// FEM/SDF kernels use scalar reimplementations of the Mat44/trilinear
/// math and match the CPU paths to float tolerance.
class JPH_EXPORT ParticleComputeBackend : public NonCopyable
{
public:
	JPH_OVERRIDE_NEW_DELETE

	/// Select a backend. Returns the backend that will actually be used
	/// (may differ from the request when falling back).
	EParticleComputeBackend	SelectBackend(EParticleComputeBackend inRequested);
	EParticleComputeBackend	GetActiveBackend() const { return mActiveBackend; }
	EParticleComputeBackend	GetRequestedBackend() const { return mRequestedBackend; }
	const String &			GetFallbackReason() const { return mFallbackReason; }
	/// True only when a real GPU backend is active (never for EmulatedDevice).
	bool					IsGPUActive() const { return mActiveBackend != EParticleComputeBackend::CPU && mActiveBackend != EParticleComputeBackend::EmulatedDevice; }
	/// True when kernels run through the device-buffer path (emulated or GPU).
	bool					IsDeviceActive() const { return mActiveBackend == EParticleComputeBackend::EmulatedDevice || IsGPUActive(); }

	/// Probe Jolt's ComputeSystem on this platform (does not create GPU resources
	/// beyond a system object). Returns true if a non-CPU compute system can be created.
	bool					ProbeJoltComputeSystem(String &outInfo);

	/// CPU reference: SPH density estimation for all particles.
	/// Mirrors ParticleSystem's SPH density pass exactly (Poly6 kernel).
	void					ComputeDensitiesCPU(const ParticleSystem &inSystem, Array<float> &outDensity) const;

	/// CPU reference: pairwise DEM normal contact force magnitude for a single pair
	/// (used for CPU/GPU parity checks). Returns 0 when not overlapping.
	float					ComputeDEMNormalForce(float inOverlap, float inRelNormalVelocity, float inEffectiveRadius, float inYoungsModulus, float inPoissonRatio, float inDampingCoefficient) const;

	// ---- Neighbour CSR -------------------------------------------------
	/// Build a CSR neighbour list (offsets size n+1) from a system's spatial
	/// grid. The per-particle neighbour order matches
	/// SpatialHashGrid::ForEachNeighbor visit order exactly, so device
	/// kernels fed this CSR reproduce the CPU passes to float rounding.
	/// The system's grid must be built (ParticleSystem::RebuildGrid) first.
	void					BuildNeighborCSR(const ParticleSystem &inSystem, Array<uint> &outOffsets, Array<uint> &outIndices) const;

	// ---- Device kernels (flat buffers only) -----------------------------
	/// SPH density + EOS pressure kernel. Mirrors the density pass of
	/// ParticleSystem::SolveSPH (Poly6, EOS clamp [0.5,1.5]·restDensity,
	/// pinned neighbours contribute with the central particle's mass,
	/// pinned central particles are skipped leaving outputs untouched).
	static void				KernelSPHDensity(const float *inPosX, const float *inPosY, const float *inPosZ, const float *inInvMass,
								const uint *inNeighborOffsets, const uint *inNeighborIndices, uint inNumParticles, float inH,
								float inRestDensity, float inGasConstant, float *outDensity, float *outPressure);
	/// SPH pressure+viscosity+cohesion acceleration kernel. Accumulates pair
	/// accelerations into ioAccel (pre-seeded with external accelerations),
	/// mirroring the force pass of ParticleSystem::SolveSPH exactly
	/// (mean-density symmetric pressure/viscosity, kinematic viscosity).
	static void				KernelSPHForce(const float *inPosX, const float *inPosY, const float *inPosZ,
								const float *inVelX, const float *inVelY, const float *inVelZ, const float *inInvMass,
								const float *inDensity, const float *inPressure,
								const uint *inNeighborOffsets, const uint *inNeighborIndices, uint inNumParticles, float inH,
								float inViscosity, float inSurfaceTension, float *ioAccelX, float *ioAccelY, float *ioAccelZ);
	/// XPBD distance-constraint kernel (sequential Gauss-Seidel), mirroring
	/// ParticleSystem's distance solve operation-for-operation. Lambdas are
	/// accumulated in ioLambda (zeroed by the caller per step).
	static void				KernelPBDDistance(float *ioPosX, float *ioPosY, float *ioPosZ, const float *inInvMass,
								const uint *inIndexA, const uint *inIndexB, const float *inRestLength, const float *inCompliance,
								float *ioLambda, uint inNumConstraints, float inDt);
	/// FEM element stress kernel. Per-tet first Piola-Kirchhoff stress
	/// (column-major float[9]) from positions, rest inverse edge matrices
	/// (DmInv, column-major float[9] per tet), volumes and Lamé parameters.
	/// inCorotational selects the corotational linear law (polar
	/// decomposition) instead of Neo-Hookean. Scalar reimplementation of
	/// FEMBody's Mat44 math; matches to float tolerance.
	static void				KernelFEMStress(const float *inPositions, const uint *inTetIndices, const float *inDmInv,
								const float *inVolume, const float *inMu, const float *inLambda, uint inNumTets,
								bool inCorotational, float *outStress);
	/// FEM nodal force assembly kernel: f_a = −V·P·∇φ_a scattered into
	/// outForces (3 per vertex, zeroed by this kernel). Sequential scatter
	/// (deterministic); a GPU port would need atomics or element colouring.
	static void				KernelFEMAssemble(const float *inStress, const float *inDmInv, const float *inVolume,
								const uint *inTetIndices, uint inNumTets, uint inNumVertices, float *outForces);
	/// SDF sampling kernel over a dense node array (x-major): trilinear
	/// distance for a batch of points, mirroring SignedDistanceField::Sample
	/// including the outside-grid Lipschitz extension. Optional central-
	/// difference gradient (outGradient may be nullptr).
	static void				KernelSDFSample(const float *inValues, uint inDimX, uint inDimY, uint inDimZ,
								float inCellSize, const float *inBoundsMin, const float *inPoints, uint inNumPoints,
								float *outDistance, float *outGradient);
	/// Particle-vs-SDF push-out kernel over a dense node array: points
	/// penetrating by more than their radius are pushed out along the field
	/// gradient (mirrors SignedDistanceField::PushOut). outHit (may be
	/// nullptr) receives 1 for corrected points.
	static void				KernelParticleSDFPushOut(const float *inValues, uint inDimX, uint inDimY, uint inDimZ,
								float inCellSize, const float *inBoundsMin, const float *inRadius,
								float *ioPoints, uint inNumPoints, uint8 *outHit);

	/// Reference GLSL 450 compute sources for the density and SDF-sample
	/// kernels, for a future Vulkan/CUDA-class port. UNVERIFIED: not
	/// compiled or executed (no shader toolchain or GPU in this
	/// environment); kept as reviewed reference sources, not runtime code.
	static const char *		GetKernelSourceDensityGLSL();
	static const char *		GetKernelSourceSDFSampleGLSL();

private:
	EParticleComputeBackend	mRequestedBackend = EParticleComputeBackend::CPU;
	EParticleComputeBackend	mActiveBackend = EParticleComputeBackend::CPU;
	String					mFallbackReason;
};

JPH_NAMESPACE_END
