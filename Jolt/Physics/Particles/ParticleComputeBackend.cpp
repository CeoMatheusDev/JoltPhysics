// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Particles/ParticleComputeBackend.h>
#include <Jolt/Physics/Particles/ParticleSystem.h>
#include <Jolt/Compute/ComputeSystem.h>
#include <cmath>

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

JPH_NAMESPACE_END
