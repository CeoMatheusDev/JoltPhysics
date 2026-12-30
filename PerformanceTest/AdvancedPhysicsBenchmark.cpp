// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT
//
// Standalone benchmark for the advanced physics subsystems (particles PBD/SPH/DEM,
// FEM, SDF, articulations). This is intentionally NOT part of the PerformanceTest
// executable (which is scene/renderer based). Build with:
//   cmake -DTARGET_ADVANCED_BENCHMARK=ON ... (see Build/CMakeLists.txt),
// or manually against a Release Jolt library with matching compiler definitions.
//
// It prints wall-clock timings (mean per step) for fixed scenarios. Numbers are
// machine-dependent; compare sequential vs parallel rows on the same machine.

#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/Particles/ParticleSystem.h>
#include <Jolt/Physics/Deformable/FEMBody.h>
#include <Jolt/Physics/SDF/SignedDistanceField.h>
#include <Jolt/Physics/Articulation/ArticulatedSystem.h>
#include <Jolt/Physics/Articulation/ArticulatedFEMCoupler.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <cstdio>
#include <thread>
#include <chrono>
#include <cmath>

using namespace JPH;

static double sNowMs()
{
	using namespace std::chrono;
	return duration_cast<duration<double, std::milli>>(steady_clock::now().time_since_epoch()).count();
}

// Isolates spatial-hash cost: grid build + pure neighbour iteration
// (counting callback, no physics math) vs the full SPH step cost.
static void sBenchGridLookup()
{
	ParticleSystem::Settings settings;
	settings.mMode = EParticleMode::SPH;
	settings.mSmoothingLength = 0.15f;
	ParticleSystem system(settings);
	float spacing = 0.075f;
	for (int z = 0; z < 20; ++z)
		for (int y = 0; y < 20; ++y)
			for (int x = 0; x < 20; ++x)
				system.AddParticle(Vec3(spacing * x, 0.5f + spacing * y, spacing * z), Vec3::sZero(), 0.5f, 0.04f);
	SpatialHashGrid &grid = system.GetGrid();
	const float h = settings.mSmoothingLength;
	const int numBuilds = 200;
	double t0 = sNowMs();
	for (int b = 0; b < numBuilds; ++b)
		grid.Build(system.GetPosX(), system.GetPosY(), system.GetPosZ(), h);
	double t1 = sNowMs();
	uint64 visits = 0;
	const int numSweeps = 400;
	for (int s = 0; s < numSweeps; ++s)
		for (uint i = 0; i < system.GetNumParticles(); ++i)
			grid.ForEachNeighbor(i, system.GetPosition(i), h, [&](uint, Vec3Arg, float) { ++visits; });
	double t2 = sNowMs();
	printf("Grid build: %.4f ms/build (%u cells), neighbour sweep: %.4f ms/sweep (%llu visits, %.0f ns/particle)\n",
		(t1 - t0) / numBuilds, grid.GetNumCells(), (t2 - t1) / numSweeps, (unsigned long long)visits,
		(t2 - t1) * 1e6 / (numSweeps * system.GetNumParticles()));
}

static void sBenchSPH(JobSystem *inJobs, const char *inLabel)
{
	ParticleSystem::Settings settings;
	settings.mMode = EParticleMode::SPH;
	settings.mSmoothingLength = 0.15f;
	settings.mGasConstant = 100.0f;
	settings.mViscosity = 0.05f;
	settings.mDamping = 0.5f;
	ParticleSystem system(settings);
	// ~20^3 = 8000 particles in a block above a plane.
	float spacing = 0.075f;
	float mass = 0.5f;
	for (int z = 0; z < 20; ++z)
		for (int y = 0; y < 20; ++y)
			for (int x = 0; x < 20; ++x)
				system.AddParticle(Vec3(spacing * x, 0.5f + spacing * y, spacing * z), Vec3::sZero(), mass, 0.04f);
	ParticleSystem::PlaneCollider ground;
	ground.mNormal = Vec3::sAxisY();
	ground.mOffset = 0.0f;
	ground.mFriction = 0.4f;
	system.AddPlaneCollider(ground);
	const int numSteps = 30;
	double t0 = sNowMs();
	for (int s = 0; s < numSteps; ++s)
		system.Step(1.0f / 240.0f, inJobs);
	double t1 = sNowMs();
	printf("SPH %s: %u particles, %.3f ms/step (KE=%.3f, avgRho=%.1f)\n", inLabel, system.GetNumParticles(), (t1 - t0) / numSteps, system.GetKineticEnergy(), system.GetAverageDensity());

	// Emulated-device backend (device buffers + kernels on host memory):
	// measures staging/CSR overhead vs the in-place CPU passes. NOT a GPU
	// measurement - no GPU hardware is available in this environment.
	if (inJobs == nullptr)
	{
		ParticleSystem emu(settings);
		for (int z = 0; z < 20; ++z)
			for (int y = 0; y < 20; ++y)
				for (int x = 0; x < 20; ++x)
					emu.AddParticle(Vec3(spacing * x, 0.5f + spacing * y, spacing * z), Vec3::sZero(), mass, 0.04f);
		emu.AddPlaneCollider(ground);
		emu.SelectComputeBackend(EParticleComputeBackend::EmulatedDevice);
		double e0 = sNowMs();
		for (int s = 0; s < numSteps; ++s)
			emu.Step(1.0f / 240.0f, nullptr);
		double e1 = sNowMs();
		printf("SPH emulated-device (host buffers, not GPU): %.3f ms/step (KE=%.3f, avgRho=%.1f)\n", (e1 - e0) / numSteps, emu.GetKineticEnergy(), emu.GetAverageDensity());
	}
}

static void sBenchPBD()
{
	ParticleSystem::Settings settings;
	settings.mMode = EParticleMode::PBD;
	settings.mNumIterations = 10;
	settings.mDamping = 0.1f;
	ParticleSystem system(settings);
	const int nx = 32, nz = 32;
	for (int z = 0; z < nz; ++z)
		for (int x = 0; x < nx; ++x)
		{
			float invMass = (z == 0) ? 0.0f : 1.0f;
			uint idx = system.AddParticle(Vec3(0.1f * x, 2.0f, 0.1f * z), Vec3::sZero(), invMass > 0 ? 1.0f : 0.0f, 0.03f);
			(void)idx;
		}
	auto id = [nx](int x, int z) -> uint { return uint(x + nx * z); };
	for (int z = 0; z < nz; ++z)
		for (int x = 0; x < nx; ++x)
		{
			if (x + 1 < nx)
				system.AddDistanceConstraint(id(x, z), id(x + 1, z), 0.1f);
			if (z + 1 < nz)
				system.AddDistanceConstraint(id(x, z), id(x, z + 1), 0.1f);
			if (x + 1 < nx && z + 1 < nz)
			{
				system.AddDistanceConstraint(id(x, z), id(x + 1, z + 1), 0.14142136f);
				system.AddDistanceConstraint(id(x + 1, z), id(x, z + 1), 0.14142136f);
			}
		}
	const int numSteps = 120;
	double t0 = sNowMs();
	for (int s = 0; s < numSteps; ++s)
		system.Step(1.0f / 60.0f);
	double t1 = sNowMs();
	printf("PBD cloth %dx%d: %.3f ms/step (constraints=%zu)\n", nx, nz, (t1 - t0) / numSteps, system.GetDistanceConstraints().size());
}

static void sBenchFEM(JobSystem *inJobs)
{
	FEMBody::Settings settings;
	settings.mYoungsModulus = 2e4f;
	settings.mNumSubsteps = 8;
	settings.mGroundY = 0.0f;
	FEMBody body(settings);
	body.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 10, 10, 10);
	const int numSteps = 60;
	double t0 = sNowMs();
	for (int s = 0; s < numSteps; ++s)
		body.Step(1.0f / 240.0f);
	double t1 = sNowMs();
	printf("FEM box 10x10x10: %u verts, %u tets, %.3f ms/step\n", body.GetNumVertices(), body.GetNumTets(), (t1 - t0) / numSteps);

	// Parallel element stress+assembly (per-chunk force buffers); sequential
	// above is the reference. Differences are float-rounding level only.
	// At 10x10x10 the per-substep work (~0.3 ms) is comparable to job-dispatch
	// latency, so the parallel path engages only for larger assemblies
	// (threshold in AssembleForces) or the costlier corotational stress.
	if (inJobs != nullptr)
	{
		FEMBody seqBody(settings);
		seqBody.CreateBoxGrid(Vec3(-1.2f, 0.1f, -1.2f), Vec3(1.2f, 2.5f, 1.2f), 16, 16, 16);
		double s0 = sNowMs();
		for (int s = 0; s < numSteps; ++s)
			seqBody.Step(1.0f / 240.0f);
		double s1 = sNowMs();
		printf("FEM box 16x16x16 sequential: %.3f ms/step\n", (s1 - s0) / numSteps);
		FEMBody parBody(settings);
		parBody.CreateBoxGrid(Vec3(-1.2f, 0.1f, -1.2f), Vec3(1.2f, 2.5f, 1.2f), 16, 16, 16);
		double p0 = sNowMs();
		for (int s = 0; s < numSteps; ++s)
			parBody.Step(1.0f / 240.0f, inJobs);
		double p1 = sNowMs();
		printf("FEM box 16x16x16 parallel(%u threads): %.3f ms/step\n", inJobs->GetMaxConcurrency(), (p1 - p0) / numSteps);
		FEMBody::Settings parSettings = settings;
		parSettings.mCorotational = true;
		FEMBody parCoro(parSettings);
		parCoro.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 10, 10, 10);
		double q0 = sNowMs();
		for (int s = 0; s < numSteps; ++s)
			parCoro.Step(1.0f / 240.0f, inJobs);
		double q1 = sNowMs();
		printf("FEM corotational parallel(%u threads): %.3f ms/step\n", inJobs->GetMaxConcurrency(), (q1 - q0) / numSteps);
	}

	// Corotational variant of the same scene (polar decomposition per element).
	{
		FEMBody::Settings coroSettings = settings;
		coroSettings.mCorotational = true;
		FEMBody coroBody(coroSettings);
		coroBody.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 10, 10, 10);
		double c0 = sNowMs();
		for (int s = 0; s < numSteps; ++s)
			coroBody.Step(1.0f / 240.0f);
		double c1 = sNowMs();
		printf("FEM box 10x10x10 corotational: %.3f ms/step\n", (c1 - c0) / numSteps);
	}

	// Self-collision variant (vertex thickness 0.05; contacts are rare in this scene).
	// Phase 4.3 displacement gate skips full probing passes while vertices move
	// < thickness/16 since the last pass, so this now measures residual overhead
	// (occasional triggered passes) rather than per-substep probing.
	{
		FEMBody::Settings scSettings = settings;
		scSettings.mSelfCollisionThickness = 0.05f;
		FEMBody scBody(scSettings);
		scBody.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 10, 10, 10);
		double c0 = sNowMs();
		for (int s = 0; s < numSteps; ++s)
			scBody.Step(1.0f / 240.0f);
		double c1 = sNowMs();
		printf("FEM box 10x10x10 self-collision(0.05): %.3f ms/step (%u corrections last step)\n", (c1 - c0) / numSteps, scBody.GetLastStepSelfCollisionCount());
	}
}

static void sBenchSDF()
{
	double t0 = sNowMs();
	Ref<SignedDistanceField> sdf = SignedDistanceField::sCreateSphere(2.0f, 0.04f, 0.4f);
	double t1 = sNowMs();
	if (!sdf)
	{
		printf("SDF build failed\n");
		return;
	}
	// 200k sample+gradient queries.
	Vec3 acc = Vec3::sZero();
	for (int i = 0; i < 200000; ++i)
	{
		Vec3 p(0.001f * (i % 4000) - 2.0f, 0.001f * ((i / 7) % 4000) - 2.0f, 0.001f * ((i / 13) % 4000) - 2.0f);
		acc += sdf->SampleGradient(p) * sdf->Sample(p);
	}
	double t2 = sNowMs();
	printf("SDF sphere: build %.2f ms (%zu bytes), 200k sample+gradient %.3f ms (%.0f ns/query, sink=%.3f)\n", t1 - t0, sdf->GetMemoryBytes(), t2 - t1, (t2 - t1) * 1e6 / 200000.0, acc.Length());

	// Narrow-band variant of the same field (band 0.2 world units): memory and
	// query cost should be comparable near the surface at a fraction of the bytes.
	Ref<SignedDistanceField> band = SignedDistanceField::sCreateSphere(2.0f, 0.04f, 0.4f, 0.2f);
	if (band)
	{
		Vec3 bacc = Vec3::sZero();
		for (int i = 0; i < 200000; ++i)
		{
			Vec3 p(0.001f * (i % 4000) - 2.0f, 0.001f * ((i / 7) % 4000) - 2.0f, 0.001f * ((i / 13) % 4000) - 2.0f);
			bacc += band->SampleGradient(p) * band->Sample(p);
		}
		double t3 = sNowMs();
		printf("SDF sphere narrow-band (0.2): %zu bytes (%.1f%% of dense, %zu stored nodes), 200k sample+gradient %.3f ms (%.0f ns/query, sink=%.3f)\n",
			band->GetMemoryBytes(), 100.0 * double(band->GetMemoryBytes()) / double(sdf->GetMemoryBytes()), band->GetStoredNodeCount(), t3 - t2, (t3 - t2) * 1e6 / 200000.0, bacc.Length());
	}
}

static void sMakeArticulationChain(ArticulatedSystem &system, int inNumLinks, EArticulationSolver inSolver)
{
	system.SetSolver(inSolver);
	ArticulatedLink base;
	base.mMass = 0.0f; base.mParent = -1; base.mJointType = EArticulationJointType::Fixed;
	system.AddLink(base);
	for (int i = 0; i < inNumLinks; ++i)
	{
		ArticulatedLink link;
		link.mMass = 1.0f;
		link.mInertiaDiagonal = Vec3(0.01f, 0.01f, 0.01f);
		link.mParent = i;
		link.mJointType = EArticulationJointType::Revolute;
		link.mAxis = Vec3::sAxisZ();
		link.mParentAnchor = Vec3(0, -0.5f, 0); // in parent frame (base frame for i=0 is identity at origin; subsequent links hang below)
		if (i == 0)
			link.mParentAnchor = Vec3::sZero();
		link.mChildAnchor = Vec3(0, 0.5f, 0);
		if (i == 0)
			link.mChildAnchor = Vec3(0, 1, 0);
		system.AddLink(link);
		system.SetPosition(system.GetNumDOFs() - 1, 0.1f * float(i + 1));
	}
}

static void sBenchArticulationSolver(int inNumLinks, EArticulationSolver inSolver, int inNumSteps)
{
	ArticulatedSystem system;
	sMakeArticulationChain(system, inNumLinks, inSolver);
	// Warm-up + sanity (finite KE) before timing.
	for (int s = 0; s < 10; ++s)
		system.Step(1.0f / 480.0f);
	double t0 = sNowMs();
	for (int s = 0; s < inNumSteps; ++s)
		system.Step(1.0f / 480.0f);
	double t1 = sNowMs();
	printf("Articulation chain %3d links %-16s: %.4f ms/step (KE=%.3f)\n", inNumLinks,
		inSolver == EArticulationSolver::FeatherstoneABA ? "FeatherstoneABA" : "DenseJacobian",
		(t1 - t0) / inNumSteps, system.GetKineticEnergy());
}

// Articulation <-> FEM impulse coupling (Phase 4.4): pendulum bob sphere
// vs a small FEM block flying into it and settling against it. Reports the
// coupled step cost (articulation + FEM + coupler Resolve).
static void sBenchArticulationFEM()
{
	ArticulatedSystem art;
	ArticulatedLink base;
	base.mParent = -1;
	base.mJointType = EArticulationJointType::Fixed;
	art.AddLink(base);
	ArticulatedLink link;
	link.mMass = 5.0f;
	link.mInertiaDiagonal = Vec3(0.05f, 0.05f, 0.05f);
	link.mParent = 0;
	link.mJointType = EArticulationJointType::Revolute;
	link.mAxis = Vec3::sAxisZ();
	link.mChildAnchor = Vec3(0, 1, 0);
	link.mCollisionSphereCenter = Vec3::sZero();
	link.mCollisionRadius = 0.25f;
	art.AddLink(link);
	art.SetGravity(Vec3::sZero());

	FEMBody::Settings femSettings;
	femSettings.mGravity = Vec3::sZero();
	femSettings.mGroundY = -100.0f;
	femSettings.mDensity = 300.0f;
	FEMBody fem(femSettings);
	fem.CreateBoxGrid(Vec3(-1.5f, -1.07f, -0.15f), Vec3(-1.2f, -0.77f, 0.15f), 4, 4, 4);
	for (uint i = 0; i < fem.GetNumVertices(); ++i)
		fem.SetVertexVelocity(i, Vec3(1.5f, 0, 0));

	ArticulatedFEMCoupler coupler;
	const float dt = 1.0f / 240.0f;
	const int numSteps = 240;
	uint totalContacts = 0;
	double t0 = sNowMs();
	for (int s = 0; s < numSteps; ++s)
	{
		art.Step(dt);
		fem.Step(dt);
		totalContacts += coupler.Resolve(art, fem, dt);
	}
	double t1 = sNowMs();
	printf("Articulation<->FEM coupled (pendulum + 125-vert block): %.4f ms/step (%u contact-steps)\n", (t1 - t0) / numSteps, totalContacts);
}

static void sBenchArticulation()
{
	sBenchArticulationSolver(30, EArticulationSolver::JacobianMassMatrix, 1000);
	sBenchArticulationSolver(30, EArticulationSolver::FeatherstoneABA, 1000);
	sBenchArticulationSolver(100, EArticulationSolver::JacobianMassMatrix, 200);
	sBenchArticulationSolver(100, EArticulationSolver::FeatherstoneABA, 1000);
	sBenchArticulationSolver(200, EArticulationSolver::JacobianMassMatrix, 25);
	sBenchArticulationSolver(200, EArticulationSolver::FeatherstoneABA, 1000);
}

int main()
{
	RegisterDefaultAllocator();
	Factory::sInstance = new Factory();
	RegisterTypes();
	printf("Advanced physics benchmark (see Docs/Development/PhysicsExpansion.md)\n");
	printf("Environment: std::thread::hardware_concurrency() = %u (GPU: none used by this benchmark; see emulated-device rows and Docs)\n", std::thread::hardware_concurrency());
	sBenchGridLookup();
	sBenchSPH(nullptr, "sequential");
	JobSystemThreadPool pool;
	pool.Init(1024, 8, 4); // (maxJobs, maxBarriers, threads)
	sBenchSPH(&pool, "4 threads   ");
	sBenchPBD();
	sBenchFEM(&pool);
	sBenchSDF();
	sBenchArticulation();
	sBenchArticulationFEM();
	UnregisterTypes();
	delete Factory::sInstance;
	return 0;
}
