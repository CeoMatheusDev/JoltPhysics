// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Core/Array.h>
#include <Jolt/Core/NonCopyable.h>
#include <Jolt/Math/Vec3.h>

JPH_NAMESPACE_BEGIN

class ParticleSystem;

/// Compute backend selectable for particle kernels. Jolt's existing
/// ComputeSystem already abstracts Vulkan / DirectX 12 / Metal / WebGPU /
/// CPU-compute (see Jolt/Compute). This enum extends that abstraction with
/// the two remaining vendor ecosystems (CUDA, HIP) as explicit extension
/// points: selecting them currently falls back to the CPU reference backend
/// and reports the reason, rather than pretending to run on a GPU.
/// No GPU acceleration is claimed unless a real kernel dispatch succeeds.
enum class EParticleComputeBackend
{
	CPU,
	Vulkan,
	DirectX12,
	Metal,
	WebGPU,
	CUDA,	///< Extension point (not yet implemented - falls back to CPU)
	HIP		///< Extension point (not yet implemented - falls back to CPU)
};

/// Backend selector + CPU reference kernels for particle computations.
/// The CPU implementation below is the reference/fallback used by
/// ParticleSystem on all platforms and is bit-identical in algorithm to the
/// intended GPU kernels (same kernels, same constants).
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
	bool					IsGPUActive() const { return mActiveBackend != EParticleComputeBackend::CPU; }

	/// Probe Jolt's ComputeSystem on this platform (does not create GPU resources
	/// beyond a system object). Returns true if a non-CPU compute system can be created.
	bool					ProbeJoltComputeSystem(String &outInfo);

	/// CPU reference: SPH density estimation for all particles.
	/// Mirrors ParticleSystem's SPH density pass exactly (Poly6 kernel).
	void					ComputeDensitiesCPU(const ParticleSystem &inSystem, Array<float> &outDensity) const;

	/// CPU reference: pairwise DEM normal contact force magnitude for a single pair
	/// (used for CPU/GPU parity checks). Returns 0 when not overlapping.
	float					ComputeDEMNormalForce(float inOverlap, float inRelNormalVelocity, float inEffectiveRadius, float inYoungsModulus, float inPoissonRatio, float inDampingCoefficient) const;

private:
	EParticleComputeBackend	mRequestedBackend = EParticleComputeBackend::CPU;
	EParticleComputeBackend	mActiveBackend = EParticleComputeBackend::CPU;
	String					mFallbackReason;
};

JPH_NAMESPACE_END
