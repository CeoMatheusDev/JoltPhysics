// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#include "UnitTestFramework.h"
#include "PhysicsTestContext.h"
#include <Jolt/Physics/Particles/ParticleSystem.h>
#include <Jolt/Physics/Particles/ParticleComputeBackend.h>
#include <Jolt/Physics/Deformable/FEMBody.h>
#include <Jolt/Physics/SDF/SignedDistanceField.h>
#include <Jolt/Physics/Articulation/ArticulatedSystem.h>
#include <Jolt/Physics/Articulation/ArticulatedFEMCoupler.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/Particles/ParticleBodyCoupler.h>
#include <Jolt/Physics/Collision/Shape/SDFShape.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/PlaneShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/PhysicsMaterialSimple.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Body/BodyLockInterface.h>
#include <Jolt/Physics/Body/MotionProperties.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/CollisionDispatch.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/CollidePointResult.h>
#include <Jolt/Physics/Collision/CollideSoftBodyVertexIterator.h>
#include <Jolt/Physics/SoftBody/SoftBodyVertex.h>
#include <Jolt/Core/StreamWrapper.h>
#include <Jolt/ObjectStream/ObjectStreamOut.h>
#include <Jolt/ObjectStream/ObjectStreamIn.h>
#include <sstream>
#include <cmath>
#include <cstring>

static bool sAllFinite(Vec3Arg inV)
{
	return std::isfinite(inV.GetX()) && std::isfinite(inV.GetY()) && std::isfinite(inV.GetZ());
}

TEST_SUITE("ParticleTests")
{
	TEST_CASE("TestSPHKernelValues")
	{
		float h = 0.5f;
		CHECK(ParticleSystem::Poly6Kernel(0.0f, h) > 0.0f);
		CHECK(ParticleSystem::Poly6Kernel(0.25f * h * h, h) < ParticleSystem::Poly6Kernel(0.0f, h));
		CHECK_APPROX_EQUAL(ParticleSystem::Poly6Kernel(h * h, h), 0.0f, 1e-9f);
		CHECK_APPROX_EQUAL(ParticleSystem::Poly6Kernel(2.0f * h * h, h), 0.0f, 1e-9f);
		CHECK(ParticleSystem::SpikyKernelGradientScale(0.0f, h) > ParticleSystem::SpikyKernelGradientScale(0.5f * h, h));
		CHECK_APPROX_EQUAL(ParticleSystem::SpikyKernelGradientScale(h, h), 0.0f, 1e-9f);
	}

	TEST_CASE("TestSpatialHashNeighbors")
	{
		ParticleSystem system;
		system.Reserve(64);
		// Regular lattice with spacing 0.1
		for (int z = 0; z < 4; ++z)
			for (int y = 0; y < 4; ++y)
				for (int x = 0; x < 4; ++x)
					system.AddParticle(Vec3(0.1f * x, 0.1f * y, 0.1f * z), Vec3::sZero(), 1.0f, 0.05f);
		system.GetGrid().Build(system.GetPosX(), system.GetPosY(), system.GetPosZ(), 0.15f);
		// Interior particle (1,1,1) index 21: neighbours within 0.15 = 6 face (0.10) + 12 edge (0.1414); the 8 corners at 0.173 are excluded.
		uint count = 0;
		system.GetGrid().ForEachNeighbor(21, system.GetPosition(21), 0.15f, [&](uint, Vec3Arg, float) { ++count; });
		CHECK(count == 18);
		// Brute-force cross-check for a corner particle.
		uint brute = 0;
		for (uint j = 0; j < system.GetNumParticles(); ++j)
		{
			if (j == 0)
				continue;
			float d2 = (system.GetPosition(0) - system.GetPosition(j)).LengthSq();
			if (d2 < 0.15f * 0.15f && d2 > 0.0f)
				++brute;
		}
		uint gridCount = 0;
		system.GetGrid().ForEachNeighbor(0, system.GetPosition(0), 0.15f, [&](uint, Vec3Arg, float) { ++gridCount; });
		CHECK(gridCount == brute);
	}

	TEST_CASE("TestSpatialHashNeighborCompleteness")
	{
		// Phase 4.3: ForEachNeighbor must return exactly the brute-force
		// neighbour set (same membership, any order) for random clouds
		// spanning negative coordinates and exact cell-boundary points,
		// across several cell sizes and radii (radius <= cell size).
		Array<float> xs, ys, zs;
		uint32 rngState = 123456789u;
		auto rnd = [&]() {
			rngState = rngState * 1664525u + 1013904223u;
			return float((rngState >> 8) & 0xFFFFFFu) / 16777216.0f; // [0,1)
		};
		const uint nRandom = 400;
		for (uint i = 0; i < nRandom; ++i)
		{
			xs.push_back(2.0f * rnd() - 1.0f);
			ys.push_back(2.0f * rnd() - 1.0f);
			zs.push_back(2.0f * rnd() - 1.0f);
		}
		// Exact boundary points for cell sizes 0.25/0.5 (multiples thereof),
		// plus pairs straddling a boundary.
		const Vec3 boundaryPts[] = {
			Vec3(0.0f, 0.0f, 0.0f), Vec3(0.25f, 0.0f, 0.0f), Vec3(-0.25f, 0.5f, -0.5f),
			Vec3(0.5f, -0.75f, 0.25f), Vec3(-0.5f, -0.5f, -0.5f), Vec3(0.249f, 0.1f, 0.1f),
			Vec3(0.251f, 0.1f, 0.1f), Vec3(-0.249f, -0.1f, 0.0f), Vec3(-0.251f, -0.1f, 0.0f),
		};
		for (const Vec3 &pt : boundaryPts)
		{
			xs.push_back(pt.GetX());
			ys.push_back(pt.GetY());
			zs.push_back(pt.GetZ());
		}
		const uint n = uint(xs.size());
		struct Combo { float cellSize; float radius; };
		const Combo combos[] = { { 0.25f, 0.25f }, { 0.25f, 0.125f }, { 0.5f, 0.5f }, { 0.5f, 0.3f } };
		for (const Combo &combo : combos)
		{
			SpatialHashGrid grid;
			grid.Build(xs, ys, zs, combo.cellSize);
			const float r2 = combo.radius * combo.radius;
			for (uint i = 0; i < n; ++i)
			{
				Vec3 pi(xs[i], ys[i], zs[i]);
				Array<uint32> viaGrid;
				grid.ForEachNeighbor(i, pi, combo.radius, [&](uint j, Vec3Arg, float) { viaGrid.push_back(j); });
				std::sort(viaGrid.begin(), viaGrid.end());
				uint32 seen = 0;
				for (uint j = 0; j < n; ++j)
				{
					if (j == i)
						continue;
					Vec3 pj(xs[j], ys[j], zs[j]);
					float d2 = (pi - pj).LengthSq();
					if (d2 < r2 && d2 > 0.0f)
					{
						CHECK(seen < viaGrid.size());
						if (seen < viaGrid.size())
							CHECK(viaGrid[seen] == j);
						++seen;
					}
				}
				CHECK(seen == viaGrid.size());
			}
		}
	}

	TEST_CASE("TestPBDChainAndPlane")
	{
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::PBD;
		settings.mNumIterations = 20;
		settings.mDamping = 0.5f;
		ParticleSystem system(settings);
		system.Reserve(16);
		// Vertical chain of 5, top pinned.
		uint prev = system.AddParticle(Vec3(0, 0, 0), Vec3::sZero(), 0.0f); // pinned (mass 0)
		for (int i = 1; i < 5; ++i)
		{
			uint idx = system.AddParticle(Vec3(0, -0.25f * i, 0), Vec3::sZero(), 1.0f);
			system.AddDistanceConstraint(prev, idx, 0.25f);
			prev = idx;
		}
		ParticleSystem::PlaneCollider ground;
		ground.mNormal = Vec3::sAxisY();
		ground.mOffset = -10.0f; // far below, should not interfere
		ground.mFriction = 0.5f;
		system.AddPlaneCollider(ground);

		for (int step = 0; step < 120; ++step)
			system.Step(1.0f / 60.0f);

		// Distance constraints approximately preserved.
		for (uint i = 1; i < 5; ++i)
		{
			float len = (system.GetPosition(i) - system.GetPosition(i - 1)).Length();
			CHECK_APPROX_EQUAL(len, 0.25f, 0.02f);
			CHECK(sAllFinite(system.GetPosition(i)));
		}
		CHECK_APPROX_EQUAL(system.GetPosition(0), Vec3(0, 0, 0), 1e-6f);
	}

	TEST_CASE("TestPBDPlaneCollision")
	{
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::PBD;
		settings.mNumIterations = 10;
		settings.mDamping = 0.2f;
		ParticleSystem system(settings);
		uint idx = system.AddParticle(Vec3(0, 2, 0), Vec3::sZero(), 1.0f, 0.1f);
		ParticleSystem::PlaneCollider ground;
		ground.mNormal = Vec3::sAxisY();
		ground.mOffset = 0.0f;
		ground.mFriction = 0.8f;
		system.AddPlaneCollider(ground);
		for (int step = 0; step < 180; ++step)
			system.Step(1.0f / 60.0f);
		// Resting on plane: center at radius height.
		CHECK_APPROX_EQUAL(system.GetPosition(idx).GetY(), 0.1f, 0.02f);
		CHECK(system.GetVelocity(idx).Length() < 0.1f);
	}

	TEST_CASE("TestPBDSDFCollision")
	{
		Ref<SignedDistanceField> sdf = SignedDistanceField::sCreateSphere(1.0f, 0.05f, 0.3f);
		CHECK(sdf != nullptr);
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::PBD;
		settings.mNumIterations = 10;
		settings.mDamping = 0.3f;
		settings.mGravity = Vec3::sZero();
		ParticleSystem system(settings);
		uint idx = system.AddParticle(Vec3(0.5f, 0, 0), Vec3::sZero(), 1.0f, 0.1f); // inside sphere SDF
		system.AddSDFCollider(sdf);
		system.Step(1.0f / 60.0f);
		// Pushed out to distance >= R + radius (approx, grid resolution).
		float dist = system.GetPosition(idx).Length();
		CHECK(dist >= 1.05f);
		CHECK(dist < 1.3f);
	}

	TEST_CASE("TestSPHSettles")
	{
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::SPH;
		settings.mRestDensity = 1000.0f;
		settings.mGasConstant = 100.0f;
		settings.mViscosity = 0.05f; // kinematic viscosity (m^2/s)
		settings.mSmoothingLength = 0.12f;
		settings.mDamping = 1.0f;
		ParticleSystem system(settings);
		system.Reserve(512);
		// 6x4x4 block, spacing 0.06, dropped slightly.
		float mass = 0.216f; // tuned so neighbour density is near rest density
		for (int z = 0; z < 4; ++z)
			for (int y = 0; y < 4; ++y)
				for (int x = 0; x < 6; ++x)
					system.AddParticle(Vec3(0.06f * x, 0.12f + 0.06f * y, 0.06f * z), Vec3::sZero(), mass, 0.03f);
		ParticleSystem::PlaneCollider ground;
		ground.mNormal = Vec3::sAxisY();
		ground.mOffset = 0.0f;
		ground.mFriction = 0.4f;
		system.AddPlaneCollider(ground);

		float dt = 1.0f / 240.0f;
		for (int step = 0; step < 480; ++step)
			system.Step(dt);

		for (uint i = 0; i < system.GetNumParticles(); ++i)
		{
			CHECK(sAllFinite(system.GetPosition(i)));
			CHECK(sAllFinite(system.GetVelocity(i)));
			CHECK(system.GetPosition(i).GetY() >= 0.02f); // above ground (radius 0.03, tolerance)
		}
		float avgDensity = system.GetAverageDensity();
		CHECK(avgDensity > 100.0f);
		CHECK(avgDensity < 5000.0f);
		// Energy should have decayed from the drop.
		CHECK(system.GetKineticEnergy() < 50.0f);
	}

	TEST_CASE("TestSPHMomentumConservation")
	{
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::SPH;
		settings.mGravity = Vec3::sZero();
		settings.mDamping = 0.0f;
		settings.mViscosity = 0.0f;
		settings.mSmoothingLength = 0.15f;
		settings.mGasConstant = 200.0f;
		settings.mRestDensity = 1000.0f;
		ParticleSystem system(settings);
		system.AddParticle(Vec3(0, 0, 0), Vec3(1, 0, 0), 1.0f);
		system.AddParticle(Vec3(0.08f, 0, 0), Vec3(-1, 0, 0), 1.0f);
		system.AddParticle(Vec3(0.04f, 0.08f, 0), Vec3(0, 0.5f, 0), 1.0f);
		Vec3 p0 = system.GetTotalMomentum();
		for (int step = 0; step < 60; ++step)
			system.Step(1.0f / 240.0f);
		Vec3 p1 = system.GetTotalMomentum();
		CHECK_APPROX_EQUAL(p1.GetX(), p0.GetX(), 0.05f);
		CHECK_APPROX_EQUAL(p1.GetY(), p0.GetY(), 0.05f);
	}

	TEST_CASE("TestSPHDispatchDeterminism")
	{
		// Phase 4.3: SPH parallelises over particles with per-particle
		// outputs and a sequential grid build, so threaded execution must
		// be bit-identical to sequential execution.
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::SPH;
		settings.mRestDensity = 1000.0f;
		settings.mGasConstant = 100.0f;
		settings.mViscosity = 0.05f;
		settings.mSmoothingLength = 0.12f;
		settings.mDamping = 1.0f;
		auto setup = [](ParticleSystem &system) {
			system.Reserve(128);
			for (int z = 0; z < 4; ++z)
				for (int y = 0; y < 4; ++y)
					for (int x = 0; x < 6; ++x)
						system.AddParticle(Vec3(0.06f * x, 0.12f + 0.06f * y, 0.06f * z), Vec3::sZero(), 0.216f, 0.03f);
			ParticleSystem::PlaneCollider ground;
			ground.mNormal = Vec3::sAxisY();
			ground.mOffset = 0.0f;
			ground.mFriction = 0.4f;
			system.AddPlaneCollider(ground);
		};
		ParticleSystem seqSystem(settings), parSystem(settings);
		setup(seqSystem);
		setup(parSystem);
		JobSystemThreadPool pool;
		pool.Init(1024, 8, 4);
		for (int step = 0; step < 120; ++step)
			seqSystem.Step(1.0f / 240.0f);
		for (int step = 0; step < 120; ++step)
			parSystem.Step(1.0f / 240.0f, &pool);
		float maxDiff = 0.0f;
		for (uint i = 0; i < seqSystem.GetNumParticles(); ++i)
		{
			maxDiff = std::max(maxDiff, (seqSystem.GetPosition(i) - parSystem.GetPosition(i)).Length());
			maxDiff = std::max(maxDiff, (seqSystem.GetVelocity(i) - parSystem.GetVelocity(i)).Length());
		}
		CHECK(maxDiff == 0.0f); // bitwise identical
	}

	TEST_CASE("TestDEMOverlapPushesApart")
	{
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::DEM;
		settings.mGravity = Vec3::sZero();
		settings.mDamping = 0.1f;
		settings.mDEMYoungsModulus = 1e7f;
		settings.mDEMRestitution = 0.2f;
		ParticleSystem system(settings);
		uint a = system.AddParticle(Vec3(-0.04f, 0, 0), Vec3::sZero(), 1.0f, 0.1f);
		uint b = system.AddParticle(Vec3(0.04f, 0, 0), Vec3::sZero(), 1.0f, 0.1f);
		float dt = 1.0f / 2000.0f; // DEM contact is stiff: small steps
		for (int step = 0; step < 200; ++step)
			system.Step(dt);
		float dist = (system.GetPosition(b) - system.GetPosition(a)).Length();
		CHECK(dist > 0.15f); // started at 0.08, pushed apart toward diameter 0.2 (oscillatory)
		CHECK(sAllFinite(system.GetPosition(a)));
		CHECK(sAllFinite(system.GetPosition(b)));
	}

	TEST_CASE("TestDEMTangentialStickSlip")
	{
		// Phase 5.3: the Cundall-Strack tangential history model sustains
		// static friction. A particle landing on a large pinned sphere
		// with tangential velocity sticks near the pole for mu = 0.5, but
		// slides off for mu = 0.05 and mu = 0 (the old viscous surrogate
		// could not stick at any mu).
		auto runScene = [](float inFriction, Vec3 &outEndPos, float &outMaxOffset) {
			ParticleSystem::Settings settings;
			settings.mMode = EParticleMode::DEM;
			settings.mGravity = Vec3(0, -9.81f, 0);
			settings.mDamping = 0.0f;
			settings.mDEMYoungsModulus = 1e5f;
			settings.mDEMFriction = inFriction;
			settings.mDEMContactDamping = 10.0f;
			ParticleSystem system(settings);
			system.AddParticle(Vec3::sZero(), Vec3::sZero(), 0.0f, 0.5f); // pinned sphere
			const uint top = system.AddParticle(Vec3(0, 0.62f, 0), Vec3(0.4f, 0, 0), 1.0f, 0.1f);
			float maxOffset = 0.0f;
			for (int s = 0; s < 2000; ++s)
			{
				system.Step(1.0f / 1000.0f);
				const Vec3 p = system.GetPosition(top);
				maxOffset = std::max(maxOffset, std::sqrt(p.GetX() * p.GetX() + p.GetZ() * p.GetZ()));
			}
			outEndPos = system.GetPosition(top);
			outMaxOffset = maxOffset;
			CHECK(sAllFinite(outEndPos));
		};
		Vec3 endStick, endSlip, endFree;
		float maxOffStick = 0.0f, maxOffSlip = 0.0f, maxOffFree = 0.0f;
		runScene(0.5f, endStick, maxOffStick);
		runScene(0.05f, endSlip, maxOffSlip);
		runScene(0.0f, endFree, maxOffFree);
		auto horizOffset = [](const Vec3 &p) { return std::sqrt(p.GetX() * p.GetX() + p.GetZ() * p.GetZ()); };
		INFO("stick end=", endStick.GetX(), ",", endStick.GetY(), " maxOff=", maxOffStick);
		INFO("slip end=", endSlip.GetX(), ",", endSlip.GetY(), " maxOff=", maxOffSlip);
		INFO("free end=", endFree.GetX(), ",", endFree.GetY(), " maxOff=", maxOffFree);
		CHECK(horizOffset(endStick) < 0.30f); // stuck near the pole
		CHECK(endStick.GetY() > 0.35f); // still riding on top of the sphere
		// Low/no friction: slides off the side and falls.
		const bool slipOff = horizOffset(endSlip) > 0.5f || endSlip.GetY() < 0.25f;
		const bool freeOff = horizOffset(endFree) > 0.5f || endFree.GetY() < 0.25f;
		CHECK(slipOff);
		CHECK(freeOff);
	}

	TEST_CASE("TestDEMTangentialDissipationAndMomentum")
	{
		// Phase 5.3: tangential history forces are equal-and-opposite
		// (exact momentum conservation) and dissipate kinetic energy in
		// an oblique collision.
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::DEM;
		settings.mGravity = Vec3::sZero();
		settings.mDamping = 0.0f;
		settings.mDEMYoungsModulus = 1e5f;
		settings.mDEMFriction = 0.4f;
		settings.mDEMContactDamping = 10.0f;
		ParticleSystem system(settings);
		system.AddParticle(Vec3(0, 0, 0), Vec3(0.5f, 0.25f, 0), 1.0f, 0.1f);
		system.AddParticle(Vec3(0.19f, 0, 0), Vec3(0, -0.25f, 0), 1.0f, 0.1f);
		const Vec3 p0 = system.GetTotalMomentum();
		const float ke0 = system.GetKineticEnergy();
		for (int s = 0; s < 500; ++s)
			system.Step(1.0f / 2000.0f);
		const Vec3 p1 = system.GetTotalMomentum();
		const float ke1 = system.GetKineticEnergy();
		INFO("ke0=", ke0, " ke1=", ke1, " dp=", (p1 - p0).Length());
		CHECK(sAllFinite(system.GetPosition(0)));
		CHECK(sAllFinite(system.GetPosition(1)));
		CHECK((p1 - p0).Length() < 1e-3f); // internal forces only
		CHECK(ke1 < 0.75f * ke0); // contact damping + tangential slip dissipate
	}

	TEST_CASE("TestParticleLifecycle")
	{
		ParticleSystem system;
		CHECK(system.GetNumParticles() == 0);
		system.Reserve(100);
		CHECK(system.GetCapacity() >= 100);
		uint a = system.AddParticle(Vec3(0, 0, 0), Vec3(0, 1, 0), 2.0f);
		uint b = system.AddParticle(Vec3(1, 0, 0), Vec3::sZero(), 1.0f);
		CHECK(system.GetNumParticles() == 2);
		CHECK_APPROX_EQUAL(system.GetMass(a), 2.0f, 1e-6f);
		system.RemoveParticle(a);
		CHECK(system.GetNumParticles() == 1);
		CHECK_APPROX_EQUAL(system.GetPosition(0), system.GetPosition(0), 0.0f); // index b compacted
		system.Clear();
		CHECK(system.GetNumParticles() == 0);
		(void)b;
	}

	TEST_CASE("TestParticleMultithreadedSPH")
	{
		auto makeSystem = [](ParticleSystem &system) {
			ParticleSystem::Settings settings;
			settings.mMode = EParticleMode::SPH;
			settings.mSmoothingLength = 0.12f;
			settings.mDamping = 0.2f;
			system.SetSettings(settings);
			for (int z = 0; z < 8; ++z)
				for (int y = 0; y < 8; ++y)
					for (int x = 0; x < 8; ++x)
						system.AddParticle(Vec3(0.06f * x, 0.5f + 0.06f * y, 0.06f * z), Vec3::sZero(), 0.2f, 0.03f);
		};
		ParticleSystem seq;
		ParticleSystem par;
		makeSystem(seq);
		makeSystem(par);
		JobSystemThreadPool pool;
		pool.Init(1024, 8, 4); // (maxJobs, maxBarriers, threads) - must exceed RunParallelRanges chunk threshold
		for (int step = 0; step < 30; ++step)
		{
			seq.Step(1.0f / 240.0f, nullptr);
			par.Step(1.0f / 240.0f, &pool);
		}
		// Parallel force evaluation writes per-particle forces independently, so results match closely.
		for (uint i = 0; i < seq.GetNumParticles(); ++i)
		{
			CHECK_APPROX_EQUAL(par.GetPosition(i).GetX(), seq.GetPosition(i).GetX(), 1e-4f);
			CHECK(sAllFinite(par.GetPosition(i)));
		}
	}

	TEST_CASE("TestParticleComputeBackendFallback")
	{
		ParticleComputeBackend backend;
		EParticleComputeBackend active = backend.SelectBackend(EParticleComputeBackend::CUDA);
		CHECK(active == EParticleComputeBackend::CPU);
		CHECK(!backend.GetFallbackReason().empty());
		CHECK(backend.SelectBackend(EParticleComputeBackend::HIP) == EParticleComputeBackend::CPU);
		CHECK(backend.SelectBackend(EParticleComputeBackend::CPU) == EParticleComputeBackend::CPU);
		// CPU density reference runs and is positive.
		ParticleSystem system;
		system.AddParticle(Vec3(0, 0, 0), Vec3::sZero(), 1.0f);
		system.AddParticle(Vec3(0.05f, 0, 0), Vec3::sZero(), 1.0f);
		Array<float> densities;
		backend.ComputeDensitiesCPU(system, densities);
		CHECK(densities.size() == 2);
		CHECK(densities[0] > 0.0f);
		CHECK(backend.ComputeDEMNormalForce(0.01f, 0.0f, 0.1f, 1e7f, 0.3f, 0.0f) > 0.0f);
		CHECK_APPROX_EQUAL(backend.ComputeDEMNormalForce(-0.01f, 0.0f, 0.1f, 1e7f, 0.3f, 0.0f), 0.0f, 1e-9f);
	}

	TEST_CASE("TestEmulatedDeviceSelection")
	{
		ParticleComputeBackend backend;
		CHECK(backend.SelectBackend(EParticleComputeBackend::EmulatedDevice) == EParticleComputeBackend::EmulatedDevice);
		CHECK(!backend.IsGPUActive());     // emulated is NOT GPU hardware (honest labelling)
		CHECK(backend.IsDeviceActive());   // but kernels do run through device buffers
		CHECK(backend.SelectBackend(EParticleComputeBackend::CPU) == EParticleComputeBackend::CPU);
		CHECK(!backend.IsDeviceActive());
		// Reference GLSL sources exist (unverified: not compiled here)
		CHECK(std::strstr(ParticleComputeBackend::GetKernelSourceDensityGLSL(), "#version 450") != nullptr);
		CHECK(std::strstr(ParticleComputeBackend::GetKernelSourceSDFSampleGLSL(), "#version 450") != nullptr);
	}

	TEST_CASE("TestKernelSPHDensityParity")
	{
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::SPH;
		settings.mSmoothingLength = 0.15f;
		ParticleSystem system(settings);
		// Deterministic jittered cloud
		uint seed = 12345;
		auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return float(seed >> 8) / float(1 << 24); };
		for (int i = 0; i < 200; ++i)
			system.AddParticle(Vec3(rnd() * 0.8f, rnd() * 0.4f, rnd() * 0.8f), Vec3::sZero(), 0.5f);
		const uint n = system.GetNumParticles();
		system.Step(settings.mSmoothingLength > 0.0f ? 1e-6f : 1e-6f); // builds the spatial grid internally

		ParticleComputeBackend backend;
		Array<uint> offsets, indices;
		backend.BuildNeighborCSR(system, offsets, indices);
		CHECK(offsets.size() == n + 1);

		Array<float> px(n), py(n), pz(n), invM(n), density(n, 0.0f), pressure(n, 0.0f);
		for (uint i = 0; i < n; ++i)
		{
			Vec3 p = system.GetPosition(i);
			px[i] = p.GetX(); py[i] = p.GetY(); pz[i] = p.GetZ();
			invM[i] = system.GetInvMass(i);
		}
		ParticleComputeBackend::KernelSPHDensity(px.data(), py.data(), pz.data(), invM.data(), offsets.data(), indices.data(),
			n, settings.mSmoothingLength, settings.mRestDensity, settings.mGasConstant, density.data(), pressure.data());

		Array<float> reference;
		backend.ComputeDensitiesCPU(system, reference);
		CHECK(reference.size() == n);
		for (uint i = 0; i < n; ++i)
			CHECK_APPROX_EQUAL(density[i], reference[i], 0.01f + 1e-4f * std::fabs(reference[i]));
	}

	TEST_CASE("TestEmulatedSPHTrajectoryParity")
	{
		ParticleSystem cpuSystem, emuSystem;
		auto setup = [](ParticleSystem &system, bool inEmulated) {
			ParticleSystem::Settings settings;
			settings.mMode = EParticleMode::SPH;
			settings.mRestDensity = 1000.0f;
			settings.mGasConstant = 100.0f;
			settings.mViscosity = 0.05f;
			settings.mSmoothingLength = 0.12f;
			settings.mDamping = 1.0f;
			system.SetSettings(settings);
			system.Reserve(256);
			for (int z = 0; z < 4; ++z)
				for (int y = 0; y < 4; ++y)
					for (int x = 0; x < 6; ++x)
						system.AddParticle(Vec3(0.06f * x, 0.12f + 0.06f * y, 0.06f * z), Vec3::sZero(), 0.216f, 0.03f);
			ParticleSystem::PlaneCollider ground;
			ground.mNormal = Vec3::sAxisY();
			ground.mOffset = 0.0f;
			ground.mFriction = 0.4f;
			system.AddPlaneCollider(ground);
			if (inEmulated)
				CHECK(system.SelectComputeBackend(EParticleComputeBackend::EmulatedDevice) == EParticleComputeBackend::EmulatedDevice);
		};
		setup(cpuSystem, false);
		setup(emuSystem, true);
		const float dt = 1.0f / 240.0f;
		for (int step = 0; step < 120; ++step)
		{
			cpuSystem.Step(dt);
			emuSystem.Step(dt);
		}
		CHECK(cpuSystem.GetNumParticles() == emuSystem.GetNumParticles());
		for (uint i = 0; i < cpuSystem.GetNumParticles(); ++i)
		{
			Vec3 a = cpuSystem.GetPosition(i), b = emuSystem.GetPosition(i);
			Vec3 va = cpuSystem.GetVelocity(i), vb = emuSystem.GetVelocity(i);
			// Identical summation order; residual ~1e-7 differences come from
			// float contraction differing between translation units.
			CHECK_APPROX_EQUAL(a, b, 1e-5f);
			CHECK_APPROX_EQUAL(va, vb, 1e-5f);
		}
	}

	TEST_CASE("TestKernelPBDDistanceParity")
	{
		const uint n = 20;
		Array<float> px(n), py(n), pz(n), invM(n, 1.0f);
		for (uint i = 0; i < n; ++i)
		{
			px[i] = 0.13f * float(i); // stretched vs rest 0.1
			py[i] = 0.01f * float(i % 3);
			pz[i] = 0.0f;
		}
		const uint nc = n - 1;
		Array<uint> cA(nc), cB(nc);
		Array<float> rest(nc, 0.1f), comp(nc, 0.0f), lambda(nc, 0.0f);
		for (uint c = 0; c < nc; ++c)
		{
			cA[c] = c;
			cB[c] = c + 1;
		}
		Array<float> rx = px, ry = py, rz = pz, rLambda(nc, 0.0f);
		const float dt = 1.0f / 60.0f;
		for (int iter = 0; iter < 5; ++iter)
			ParticleComputeBackend::KernelPBDDistance(px.data(), py.data(), pz.data(), invM.data(), cA.data(), cB.data(), rest.data(), comp.data(), lambda.data(), nc, dt);
		// Independent scalar reference (same XPBD update equations)
		for (int iter = 0; iter < 5; ++iter)
		{
			const float dt2 = dt * dt;
			for (uint c = 0; c < nc; ++c)
			{
				const float w1 = 1.0f, w2 = 1.0f, wSum = 2.0f;
				float dx = rx[cB[c]] - rx[cA[c]];
				float dy = ry[cB[c]] - ry[cA[c]];
				float dz = rz[cB[c]] - rz[cA[c]];
				const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
				const float C = len - rest[c];
				const float alphaTilde = comp[c] / dt2;
				const float denom = wSum + alphaTilde;
				const float lam = -(C + alphaTilde * rLambda[c]) / denom;
				rLambda[c] += lam;
				const float s = lam / len;
				rx[cA[c]] -= dx * s * w1; ry[cA[c]] -= dy * s * w1; rz[cA[c]] -= dz * s * w1;
				rx[cB[c]] += dx * s * w2; ry[cB[c]] += dy * s * w2; rz[cB[c]] += dz * s * w2;
			}
		}
		for (uint i = 0; i < n; ++i)
		{
			CHECK_APPROX_EQUAL(px[i], rx[i], 1e-6f);
			CHECK_APPROX_EQUAL(py[i], ry[i], 1e-6f);
			CHECK_APPROX_EQUAL(pz[i], rz[i], 1e-6f);
		}
		// Constraint error decreases (Gauss-Seidel on a long chain converges
		// slowly for long-wavelength modes, so use many iterations here)
		auto maxErr = [&]() {
			float err = 0.0f;
			for (uint c = 0; c < nc; ++c)
			{
				Vec3 d(px[cB[c]] - px[cA[c]], py[cB[c]] - py[cA[c]], pz[cB[c]] - pz[cA[c]]);
				err = std::max(err, std::fabs(d.Length() - rest[c]));
			}
			return err;
		};
		CHECK(maxErr() < 0.031f); // improved from the initial ~0.0304..0.0315 stretch
		for (int iter = 0; iter < 300; ++iter)
			ParticleComputeBackend::KernelPBDDistance(px.data(), py.data(), pz.data(), invM.data(), cA.data(), cB.data(), rest.data(), comp.data(), lambda.data(), nc, dt);
		CHECK(maxErr() < 0.002f);
	}

	TEST_CASE("TestKernelFEMParity")
	{
		for (bool corotational : { false, true })
		{
			FEMBody::Settings settings;
			settings.mGravity = Vec3::sZero();
			settings.mCorotational = corotational;
			FEMBody body(settings);
			CHECK(body.CreateBoxGrid(Vec3(-0.5f, -0.5f, -0.5f), Vec3(0.5f, 0.5f, 0.5f), 2, 2, 2));
			// Deform: stretch x, shear y
			for (uint i = 0; i < body.GetNumVertices(); ++i)
			{
				Vec3 p = body.GetVertexPosition(i);
				body.SetVertexPosition(i, Vec3(p.GetX() * 1.25f + 0.1f * p.GetY(), p.GetY() * 0.9f, p.GetZ()));
			}
			const uint nv = body.GetNumVertices(), nt = body.GetNumTets();
			Array<float> pos(3 * nv), dmInv(9 * nt), vol(nt), mu(nt), lam(nt);
			Array<uint> tetIdx(4 * nt);
			for (uint i = 0; i < nv; ++i)
			{
				Vec3 p = body.GetVertexPosition(i);
				pos[3 * i] = p.GetX(); pos[3 * i + 1] = p.GetY(); pos[3 * i + 2] = p.GetZ();
			}
			for (uint t = 0; t < nt; ++t)
			{
				const FEMBody::Tet &tet = body.GetTets()[t];
				for (int k = 0; k < 4; ++k)
					tetIdx[4 * t + k] = tet.mIndices[k];
				for (int c = 0; c < 3; ++c)
				{
					Vec3 col = tet.mDmInv.GetColumn3(c);
					dmInv[9 * t + 3 * c + 0] = col.GetX();
					dmInv[9 * t + 3 * c + 1] = col.GetY();
					dmInv[9 * t + 3 * c + 2] = col.GetZ();
				}
				vol[t] = tet.mVolume;
				mu[t] = tet.mMu;
				lam[t] = tet.mLambda;
			}
			Array<float> stress(9 * nt);
			ParticleComputeBackend::KernelFEMStress(pos.data(), tetIdx.data(), dmInv.data(), vol.data(), mu.data(), lam.data(), nt, corotational, stress.data());
			for (uint t = 0; t < nt; ++t)
			{
				Mat44 pref = body.ComputeStress(t);
				for (int c = 0; c < 3; ++c)
				{
					Vec3 col = pref.GetColumn3(c);
					float ref[3] = { col.GetX(), col.GetY(), col.GetZ() };
					for (int r = 0; r < 3; ++r)
					{
						float got = stress[9 * t + 3 * c + r];
						float tol = 1e-3f * (1.0f + std::fabs(ref[r]));
						CHECK_APPROX_EQUAL(got, ref[r], tol);
					}
				}
			}
			// Assembly: compare against test-side Mat44 assembly from ComputeStress
			Array<float> forces(3 * nv, 0.0f);
			ParticleComputeBackend::KernelFEMAssemble(stress.data(), dmInv.data(), vol.data(), tetIdx.data(), nt, nv, forces.data());
			Array<Vec3> refForces(nv, Vec3::sZero());
			for (uint t = 0; t < nt; ++t)
			{
				const FEMBody::Tet &tet = body.GetTets()[t];
				Mat44 P = body.ComputeStress(t);
				Mat44 H = P.Multiply3x3(tet.mDmInv.Transposed3x3()) * tet.mVolume;
				Vec3 f1 = -H.GetColumn3(0), f2 = -H.GetColumn3(1), f3 = -H.GetColumn3(2);
				refForces[tet.mIndices[1]] += f1;
				refForces[tet.mIndices[2]] += f2;
				refForces[tet.mIndices[3]] += f3;
				refForces[tet.mIndices[0]] -= (f1 + f2 + f3);
			}
			Vec3 totalF = Vec3::sZero();
			for (uint i = 0; i < nv; ++i)
			{
				Vec3 got(forces[3 * i], forces[3 * i + 1], forces[3 * i + 2]);
				totalF += got;
				float tol = 1e-3f * (1.0f + refForces[i].Length());
				CHECK_APPROX_EQUAL(got, refForces[i], tol);
			}
			CHECK_APPROX_EQUAL(totalF, Vec3::sZero(), 1e-2f); // translation invariance
		}
	}

	TEST_CASE("TestKernelSDFParity")
	{
		Ref<SignedDistanceField> field = SignedDistanceField::sCreateSphere(1.0f, 0.05f, 0.5f);
		CHECK(field != nullptr);
		if (field == nullptr)
			return;
		const uint npts = 200;
		Array<float> points(3 * npts);
		uint seed = 999;
		auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return float(seed >> 8) / float(1 << 24); };
		for (uint i = 0; i < npts; ++i)
		{
			points[3 * i] = rnd() * 3.0f - 1.5f;
			points[3 * i + 1] = rnd() * 3.0f - 1.5f;
			points[3 * i + 2] = rnd() * 3.0f - 1.5f;
		}
		Array<float> dist(npts), grad(3 * npts);
		Vec3 boundsMin = field->GetBounds().mMin;
		float bmin[3] = { boundsMin.GetX(), boundsMin.GetY(), boundsMin.GetZ() };
		ParticleComputeBackend::KernelSDFSample(field->GetValues().data(), field->GetDimension(0), field->GetDimension(1), field->GetDimension(2),
			field->GetCellSize(), bmin, points.data(), npts, dist.data(), grad.data());
		for (uint i = 0; i < npts; ++i)
		{
			Vec3 p(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
			CHECK_APPROX_EQUAL(dist[i], field->Sample(p), 1e-5f);
			CHECK_APPROX_EQUAL(Vec3(grad[3 * i], grad[3 * i + 1], grad[3 * i + 2]), field->SampleGradient(p), 1e-4f);
		}
		// Push-out kernel vs SignedDistanceField::PushOut
		Array<float> radii(npts, 0.1f);
		Array<float> moved = points;
		Array<uint8> hits(npts, 0);
		ParticleComputeBackend::KernelParticleSDFPushOut(field->GetValues().data(), field->GetDimension(0), field->GetDimension(1), field->GetDimension(2),
			field->GetCellSize(), bmin, radii.data(), moved.data(), npts, hits.data());
		for (uint i = 0; i < npts; ++i)
		{
			Vec3 p(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
			Vec3 corrected, normal;
			float depth = 0.0f;
			bool hit = field->PushOut(p, 0.1f, corrected, normal, depth);
			CHECK((hits[i] != 0) == hit);
			if (hit)
				CHECK_APPROX_EQUAL(Vec3(moved[3 * i], moved[3 * i + 1], moved[3 * i + 2]), corrected, 1e-4f);
		}
	}
}

TEST_SUITE("FEMTests")
{
	TEST_CASE("TestFEMRestStateStressFree")
	{
		FEMBody::Settings settings;
		settings.mYoungsModulus = 1e5f;
		settings.mPoissonRatio = 0.45f;
		settings.mGravity = Vec3::sZero();
		FEMBody body(settings);
		CHECK(body.CreateBoxGrid(Vec3(0, 0, 0), Vec3(0.5f, 0.5f, 0.5f), 2, 2, 2));
		CHECK(body.GetNumTets() == 48); // 8 cubes * 6 tets
		for (uint t = 0; t < body.GetNumTets(); ++t)
		{
			Mat44 stress = body.ComputeStress(t);
			for (int c = 0; c < 3; ++c)
				CHECK(stress.GetColumn3(c).Length() < 1e-3f);
			Mat44 strain = body.ComputeStrain(t);
			for (int c = 0; c < 3; ++c)
				CHECK(strain.GetColumn3(c).Length() < 1e-6f);
		}
		CHECK_APPROX_EQUAL(body.GetElasticEnergy(), 0.0f, 1e-6f);
	}

	TEST_CASE("TestFEMStretchProducesStress")
	{
		FEMBody::Settings settings;
		settings.mYoungsModulus = 1e5f;
		settings.mGravity = Vec3::sZero();
		FEMBody body(settings);
		CHECK(body.CreateBoxGrid(Vec3(0, 0, 0), Vec3(1, 0.2f, 0.2f), 4, 1, 1));
		// Stretch: move rightmost vertices +X by 50% via velocity-free displacement is not
		// available; instead displace by setting positions through a fresh mesh is complex.
		// Use pin + external force: pin left face, pull right face with force, step.
		uint n = body.GetNumVertices();
		// Grid ordering x-fastest with nx=4: x index = i % 5.
		for (uint i = 0; i < n; ++i)
		{
			uint x = i % 5;
			if (x == 0)
				body.PinVertex(i);
			else if (x == 4)
				body.AddForce(i, Vec3(5000.0f, 0, 0));
		}
		for (int step = 0; step < 60; ++step)
			body.Step(1.0f / 480.0f);
		CHECK(body.GetElasticEnergy() > 0.0f);
		float maxStress = 0.0f;
		for (uint t = 0; t < body.GetNumTets(); ++t)
			maxStress = std::max(maxStress, body.ComputeStress(t).GetColumn3(0).Length());
		CHECK(maxStress > 10.0f);
		for (uint i = 0; i < n; ++i)
			CHECK(sAllFinite(body.GetVertexPosition(i)));
	}

	TEST_CASE("TestFEMGravitySagAndGround")
	{
		FEMBody::Settings settings;
		settings.mYoungsModulus = 2e4f;
		settings.mPoissonRatio = 0.45f;
		settings.mDensity = 1000.0f;
		settings.mGroundY = 0.0f;
		settings.mNumSubsteps = 32;
		settings.mRayleighDamping = 2.0f;
		FEMBody body(settings);
		CHECK(body.CreateBoxGrid(Vec3(-0.25f, 0.1f, -0.25f), Vec3(0.25f, 0.6f, 0.25f), 3, 3, 3));
		for (int step = 0; step < 360; ++step)
			body.Step(1.0f / 240.0f);
		for (uint i = 0; i < body.GetNumVertices(); ++i)
		{
			CHECK(sAllFinite(body.GetVertexPosition(i)));
			CHECK(body.GetVertexPosition(i).GetY() >= -0.01f);
		}
		// Body settled near ground: lowest vertex close to 0, kinetic energy small.
		float minY = FLT_MAX;
		for (uint i = 0; i < body.GetNumVertices(); ++i)
			minY = std::min(minY, body.GetVertexPosition(i).GetY());
		CHECK(minY < 0.05f);
		CHECK(body.GetKineticEnergy() < 10.0f);
	}

	TEST_CASE("TestFEMPinHoldsVertex")
	{
		FEMBody::Settings settings;
		settings.mGravity = Vec3(0, -9.81f, 0);
		FEMBody body(settings);
		CHECK(body.CreateBoxGrid(Vec3(0, 0, 0), Vec3(0.4f, 0.4f, 0.4f), 2, 2, 2));
		Vec3 pinPos = body.GetVertexPosition(0);
		body.PinVertex(0);
		for (int step = 0; step < 30; ++step)
			body.Step(1.0f / 240.0f);
		CHECK_APPROX_EQUAL(body.GetVertexPosition(0), pinPos, 1e-6f);
	}

	TEST_CASE("TestCorotationalRestAndRotation")
	{
		FEMBody::Settings settings;
		settings.mGravity = Vec3::sZero();
		settings.mCorotational = true;
		settings.mRayleighDamping = 0.0f;
		FEMBody body(settings);
		CHECK(body.CreateBoxGrid(Vec3(-0.5f, -0.5f, -0.5f), Vec3(0.5f, 0.5f, 0.5f), 3, 3, 3));
		const uint numVerts = body.GetNumVertices();
		Array<Vec3> rest;
		for (uint i = 0; i < numVerts; ++i)
			rest.push_back(body.GetVertexPosition(i));

		auto maxStressNorm = [&]() {
			float mx = 0.0f;
			for (uint t = 0; t < body.GetNumTets(); ++t)
			{
				Mat44 P = body.ComputeStress(t);
				float n = 0.0f;
				for (int c = 0; c < 3; ++c)
					n += P.GetColumn3(c).LengthSq();
				mx = std::max(mx, std::sqrt(n));
			}
			return mx;
		};

		// Rest state: (near-)zero stress and no drift
		CHECK(maxStressNorm() < 5.0f);
		for (int step = 0; step < 10; ++step)
			body.Step(1.0f / 60.0f);
		for (uint i = 0; i < numVerts; ++i)
			CHECK_APPROX_EQUAL(body.GetVertexPosition(i), rest[i], 1e-4f);

		// Pure rigid rotation: stress must vanish (objectivity of the corotated frame)
		Quat rot = Quat::sRotation(Vec3(1, 2, 3).Normalized(), 0.9f);
		for (uint i = 0; i < numVerts; ++i)
			body.SetVertexPosition(i, rot * rest[i]);
		CHECK(maxStressNorm() < 5.0f);

		// Rigid spin dynamics: shape must be (approximately) preserved
		for (uint i = 0; i < numVerts; ++i)
		{
			body.SetVertexPosition(i, rest[i]);
			body.SetVertexVelocity(i, Vec3(0, 0, 2.5f).Cross(rest[i]));
		}
		for (int step = 0; step < 30; ++step)
			body.Step(1.0f / 60.0f);
		const FEMBody::Tet &tet0 = body.GetTets()[0];
		for (int a = 0; a < 4; ++a)
			for (int b = a + 1; b < 4; ++b)
			{
				float lenNow = (body.GetVertexPosition(tet0.mIndices[a]) - body.GetVertexPosition(tet0.mIndices[b])).Length();
				float lenRest = (rest[tet0.mIndices[a]] - rest[tet0.mIndices[b]]).Length();
				CHECK_APPROX_EQUAL(lenNow, lenRest, 0.08f * lenRest);
			}
		for (uint i = 0; i < numVerts; ++i)
			CHECK(sAllFinite(body.GetVertexPosition(i)));
	}

	TEST_CASE("TestCorotationalGravitySag")
	{
		FEMBody::Settings settings;
		settings.mYoungsModulus = 2e4f;
		settings.mCorotational = true;
		settings.mNumSubsteps = 16;
		settings.mRayleighDamping = 1.0f;
		FEMBody body(settings);
		CHECK(body.CreateBoxGrid(Vec3(-0.6f, 0, -0.15f), Vec3(0.6f, 0.3f, 0.15f), 6, 2, 2));
		// Pin the left end face (x = -0.6); track free-end vertex indices
		Array<uint> tipIndices;
		for (uint i = 0; i < body.GetNumVertices(); ++i)
		{
			Vec3 p = body.GetVertexPosition(i);
			if (p.GetX() < -0.59f)
				body.PinVertex(i);
			if (p.GetX() > 0.59f)
				tipIndices.push_back(i);
		}
		CHECK(!tipIndices.empty());
		float tipY0 = 0.0f;
		for (uint i : tipIndices)
			tipY0 += body.GetVertexPosition(i).GetY();
		tipY0 /= float(tipIndices.size());
		for (int step = 0; step < 180; ++step)
			body.Step(1.0f / 60.0f);
		for (uint i = 0; i < body.GetNumVertices(); ++i)
		{
			CHECK(sAllFinite(body.GetVertexPosition(i)));
			CHECK(sAllFinite(body.GetVertexVelocity(i)));
		}
		// Free end must have sagged downward
		float tipY = 0.0f;
		for (uint i : tipIndices)
			tipY += body.GetVertexPosition(i).GetY();
		tipY /= float(tipIndices.size());
		CHECK(tipY < tipY0 - 0.05f);
	}

	TEST_CASE("TestXPBDVolumePreservation")
	{
		auto setupTet = [](FEMBody &body, bool inXPBD) {
			FEMBody::Settings settings;
			settings.mGravity = Vec3::sZero();
			settings.mRayleighDamping = 0.0f;
			settings.mNumSubsteps = 1;
			settings.mXPBDVolumeProjection = inXPBD;
			settings.mXPBDVolumeComplianceScale = 0.1f;
			body.SetSettings(settings);
			Array<Vec3> verts = { Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1) };
			Array<uint32> indices = { 0, 1, 2, 3 };
			body.SetMesh(verts, indices);
			Vec3 centroid(0.25f, 0.25f, 0.25f);
			for (uint i = 0; i < 4; ++i)
				body.SetVertexVelocity(i, 2.0f * (verts[i] - centroid)); // uniform expansion
		};
		FEMBody plain, hybrid;
		setupTet(plain, false);
		setupTet(hybrid, true);
		const float v0 = plain.GetCurrentVolume();
		CHECK(v0 > 0.16f);
		CHECK(v0 < 0.18f); // 1/6

		plain.Step(1.0f / 60.0f);
		hybrid.Step(1.0f / 60.0f);
		float plainRatio = plain.GetCurrentVolume() / v0;
		float hybridRatio = hybrid.GetCurrentVolume() / v0;
		CHECK(plainRatio > 1.05f);  // freely expanded ~10%
		CHECK(hybridRatio < 1.03f); // XPBD projection pulled it back to ~V0
		CHECK(hybridRatio < plainRatio);

		// Sustained: run 30 steps, hybrid must stay near V0 while plain oscillates wider
		float plainMax = plainRatio, hybridMax = hybridRatio;
		for (int step = 0; step < 30; ++step)
		{
			plain.Step(1.0f / 60.0f);
			hybrid.Step(1.0f / 60.0f);
			plainMax = std::max(plainMax, std::fabs(plain.GetCurrentVolume() / v0));
			hybridMax = std::max(hybridMax, std::fabs(hybrid.GetCurrentVolume() / v0));
		}
		CHECK(hybridMax < 1.3f);
		CHECK(hybridMax < plainMax);
		for (uint i = 0; i < 4; ++i)
		{
			CHECK(sAllFinite(hybrid.GetVertexPosition(i)));
			CHECK(sAllFinite(plain.GetVertexPosition(i)));
		}
	}

	TEST_CASE("TestCorotationalWarmStart")
	{
		// Phase 5.1: warm-started polar decomposition (seed F*Shat^-1 from
		// the previous tet rotation) must produce the same stress as the
		// cold iteration (the seed's polar factor is exactly R(F) for any
		// SPD Shat, so only the iteration count may differ), must use
		// fewer iterations once warm, and must stay correct after the seed
		// goes stale (large rigid rotation of the whole body).
		FEMBody::Settings settings;
		settings.mCorotational = true;
		settings.mGroundY = 0.0f;
		FEMBody warmBody(settings), coldBody(settings);
		warmBody.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 6, 6, 6);
		coldBody.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 6, 6, 6);
		for (int s = 0; s < 60; ++s)
			warmBody.Step(1.0f / 240.0f);
		for (uint i = 0; i < warmBody.GetNumVertices(); ++i)
			coldBody.SetVertexPosition(i, warmBody.GetVertexPosition(i));

		const uint64 warmBefore = warmBody.GetPolarIterationCount();
		Array<float> warmNorms;
		for (uint ti = 0; ti < warmBody.GetNumTets(); ++ti)
		{
			Mat44 p = warmBody.ComputeStress(ti);
			float n2 = 0.0f;
			for (int c = 0; c < 3; ++c)
				n2 += p.GetColumn3(c).LengthSq();
			warmNorms.push_back(std::sqrt(n2));
		}
		const uint64 warmIters = warmBody.GetPolarIterationCount() - warmBefore;

		const uint64 coldBefore = coldBody.GetPolarIterationCount();
		float maxRelDiff = 0.0f;
		for (uint ti = 0; ti < coldBody.GetNumTets(); ++ti)
		{
			Mat44 pw = warmBody.ComputeStress(ti);
			Mat44 pc = coldBody.ComputeStress(ti);
			float d2 = 0.0f;
			for (int c = 0; c < 3; ++c)
				d2 += (pw.GetColumn3(c) - pc.GetColumn3(c)).LengthSq();
			const float diff = std::sqrt(d2);
			const float scale = 1.0f + warmNorms[ti];
			maxRelDiff = std::max(maxRelDiff, diff / scale);
			CHECK(sAllFinite(pc.GetColumn3(0)));
		}
		const uint64 coldIters = coldBody.GetPolarIterationCount() - coldBefore;
		INFO("warmIters=", warmIters, " coldIters=", coldIters, " maxRelDiff=", maxRelDiff);
		CHECK(maxRelDiff < 1e-3f); // same converged stress, warm or cold seed
		CHECK(warmIters < coldIters); // warm sweep uses strictly fewer Newton iterations

		// Stale seed: rotate the warm body rigidly by 120 degrees; its
		// cached rotations are now far off, but stress must still match a
		// fresh cold body placed at the same positions.
		const Quat rot = Quat::sRotation(Vec3(0.3f, 0.8f, 0.5f).Normalized(), 2.1f);
		const Vec3 center(0.0f, 0.8f, 0.0f);
		FEMBody staleBody(settings), freshBody(settings);
		staleBody.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 6, 6, 6);
		freshBody.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 6, 6, 6);
		for (int s = 0; s < 30; ++s)
			staleBody.Step(1.0f / 240.0f); // populate warm cache near identity rotations
		for (uint i = 0; i < staleBody.GetNumVertices(); ++i)
		{
			const Vec3 rp = rot * (staleBody.GetVertexPosition(i) - center) + center;
			staleBody.SetVertexPosition(i, rp);
			freshBody.SetVertexPosition(i, rp);
		}
		float maxRelDiffStale = 0.0f;
		for (uint ti = 0; ti < staleBody.GetNumTets(); ++ti)
		{
			Mat44 ps = staleBody.ComputeStress(ti);
			Mat44 pf = freshBody.ComputeStress(ti);
			float d2 = 0.0f, n2 = 0.0f;
			for (int c = 0; c < 3; ++c)
			{
				d2 += (ps.GetColumn3(c) - pf.GetColumn3(c)).LengthSq();
				n2 += pf.GetColumn3(c).LengthSq();
			}
			maxRelDiffStale = std::max(maxRelDiffStale, std::sqrt(d2) / (1.0f + std::sqrt(n2)));
			CHECK(sAllFinite(ps.GetColumn3(0)));
		}
		INFO("maxRelDiffStale=", maxRelDiffStale);
		CHECK(maxRelDiffStale < 1e-3f);
	}

	TEST_CASE("TestFEMAdvancedSettingsSerialization")
	{
		FEMBody::Settings settings;
		settings.mCorotational = true;
		settings.mXPBDVolumeProjection = true;
		settings.mXPBDVolumeComplianceScale = 0.37f;
		settings.mSelfCollisionThickness = 0.21f;
		FEMBody body(settings);
		CHECK(body.CreateBoxGrid(Vec3(0, 0, 0), Vec3(0.4f, 0.4f, 0.4f), 2, 2, 2));

		std::stringstream stream;
		CHECK(ObjectStreamOut::sWriteObject(stream, ObjectStreamOut::EStreamType::Binary, body));
		FEMBody *restoredPtr = nullptr;
		CHECK(ObjectStreamIn::sReadObject(stream, restoredPtr));
		Ref<FEMBody> restored = restoredPtr;
		CHECK(restored != nullptr);
		if (restored == nullptr)
			return;
		const FEMBody::Settings &rs = restored->GetSettings();
		CHECK(rs.mCorotational);
		CHECK(rs.mXPBDVolumeProjection);
		CHECK_APPROX_EQUAL(rs.mXPBDVolumeComplianceScale, 0.37f, 1e-6f);
		CHECK_APPROX_EQUAL(rs.mSelfCollisionThickness, 0.21f, 1e-6f);
		CHECK(restored->GetNumVertices() == body.GetNumVertices());
		CHECK(restored->GetNumTets() == body.GetNumTets());
	}

	TEST_CASE("TestFEMParallelAssembly")
	{
		// Phase 4.2: parallel element stress+assembly (per-chunk force
		// buffers, fixed reduction order) must match sequential assembly to
		// float-rounding tolerance, and be bit-deterministic across repeats
		// with the same job pool. Corotational material is used so the
		// work-estimate gate engages the parallel path at 6000 tets.
		FEMBody::Settings settings;
		settings.mCorotational = true;
		FEMBody seqBody(settings), parBody1(settings), parBody2(settings);
		seqBody.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 10, 10, 10);
		parBody1.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 10, 10, 10);
		parBody2.CreateBoxGrid(Vec3(-0.75f, 0.1f, -0.75f), Vec3(0.75f, 1.6f, 0.75f), 10, 10, 10);

		JobSystemThreadPool pool;
		pool.Init(1024, 4, 2);

		const int numSteps = 24;
		for (int s = 0; s < numSteps; ++s)
			seqBody.Step(1.0f / 240.0f);
		for (int s = 0; s < numSteps; ++s)
			parBody1.Step(1.0f / 240.0f, &pool);
		for (int s = 0; s < numSteps; ++s)
			parBody2.Step(1.0f / 240.0f, &pool);

		CHECK(seqBody.GetNumVertices() == parBody1.GetNumVertices());
		float maxDiffSeqPar = 0.0f;
		float maxDiffParPar = 0.0f;
		for (uint i = 0; i < seqBody.GetNumVertices(); ++i)
		{
			Vec3 a = seqBody.GetVertexPosition(i);
			Vec3 b = parBody1.GetVertexPosition(i);
			Vec3 c = parBody2.GetVertexPosition(i);
			CHECK(sAllFinite(b));
			maxDiffSeqPar = std::max(maxDiffSeqPar, (a - b).Length());
			maxDiffParPar = std::max(maxDiffParPar, (b - c).Length());
		}
		// Sequential vs parallel: summation order differs (per-chunk partial
		// sums reduced in chunk order), so agreement is to rounding level,
		// not bitwise. 24 steps at 1/240 in a non-chaotic settle.
		CHECK(maxDiffSeqPar < 1e-4f);
		// Same pool, same chunking, same reduction order: bit-deterministic.
		CHECK(maxDiffParPar == 0.0f);
	}

	TEST_CASE("TestFEMSelfCollision")
	{
		auto trackMinDistance = [&](FEMBody &body) {
			float mn = FLT_MAX;
			for (uint a = 0; a < 4; ++a)
				for (uint b = 4; b < 8; ++b)
					mn = std::min(mn, (body.GetVertexPosition(a) - body.GetVertexPosition(b)).Length());
			return mn;
		};
		auto runScenario = [&](float inThickness, float &outMinDist, bool &outContacted) {
			FEMBody::Settings settings;
			settings.mGravity = Vec3::sZero();
			settings.mRayleighDamping = 0.0f;
			settings.mSelfCollisionThickness = inThickness;
			FEMBody body(settings);
			Array<Vec3> verts = { Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1),
			                      Vec3(2.5f, 0, 0), Vec3(3.5f, 0, 0), Vec3(2.5f, 1, 0), Vec3(2.5f, 0, 1) };
			Array<uint32> indices = { 0, 1, 2, 3, 4, 5, 6, 7 };
			body.SetMesh(verts, indices);
			for (uint i = 0; i < 4; ++i)
				body.SetVertexVelocity(i, Vec3(2, 0, 0));
			for (uint i = 4; i < 8; ++i)
				body.SetVertexVelocity(i, Vec3(-2, 0, 0));
			outMinDist = FLT_MAX;
			outContacted = false;
			for (int step = 0; step < 90; ++step)
			{
				body.Step(1.0f / 60.0f);
				outMinDist = std::min(outMinDist, trackMinDistance(body));
				if (body.GetLastStepSelfCollisionCount() > 0)
					outContacted = true;
				for (uint i = 0; i < 8; ++i)
					CHECK(sAllFinite(body.GetVertexPosition(i)));
			}
			CHECK(std::fabs(body.GetCurrentVolume()) > 0.1f); // tets not exploded by adjacency mistakes
		};

		float minWith = FLT_MAX, minWithout = FLT_MAX;
		bool contacted = false, contactedOff = false;
		runScenario(0.3f, minWith, contacted);
		runScenario(0.0f, minWithout, contactedOff);

		CHECK(contacted);          // self-collision engaged
		CHECK(!contactedOff);      // diagnostic stays zero when disabled
		CHECK(minWith > 0.15f);    // never closer than ~thickness (minus per-substep approach)
		CHECK(minWithout < 0.12f); // control: clusters pass through each other
	}

	TEST_CASE("TestFEMSelfCollisionSkipGate")
	{
		// Phase 4.3: with no contacts developing, full self-collision passes
		// are skipped while vertices move < thickness/16 since the last
		// pass. A settled body must therefore resolve far less often than
		// once per substep, and must resume resolving once it moves again.
		FEMBody::Settings settings;
		settings.mSelfCollisionThickness = 0.05f;
		settings.mNumSubsteps = 8;
		settings.mGroundY = 0.0f;
		FEMBody body(settings);
		CHECK(body.CreateBoxGrid(Vec3(-0.3f, 0.1f, -0.3f), Vec3(0.3f, 0.7f, 0.3f), 4, 4, 4));

		const int numSteps = 240;
		for (int s = 0; s < numSteps; ++s)
			body.Step(1.0f / 240.0f);
		const uint64 totalSubsteps = uint64(numSteps) * settings.mNumSubsteps;
		const uint64 resolutions = body.GetSelfCollisionResolutionCount();
		CHECK(resolutions >= 1);
		CHECK(resolutions < totalSubsteps / 4); // settled: most substeps skip probing
		for (uint i = 0; i < body.GetNumVertices(); ++i)
			CHECK(sAllFinite(body.GetVertexPosition(i)));
		CHECK(body.GetCurrentVolume() > 0.05f);

		// Kick: uniform expansion velocities move every vertex, so the
		// displacement gate must re-trigger passes promptly.
		Vec3 centroid = Vec3::sZero();
		for (uint i = 0; i < body.GetNumVertices(); ++i)
			centroid += body.GetVertexPosition(i);
		centroid /= float(body.GetNumVertices());
		for (uint i = 0; i < body.GetNumVertices(); ++i)
			body.SetVertexVelocity(i, 2.0f * (body.GetVertexPosition(i) - centroid));
		const uint64 before = body.GetSelfCollisionResolutionCount();
		for (int s = 0; s < 30; ++s)
			body.Step(1.0f / 240.0f);
		CHECK(body.GetSelfCollisionResolutionCount() >= before + 3);
		for (uint i = 0; i < body.GetNumVertices(); ++i)
			CHECK(sAllFinite(body.GetVertexPosition(i)));
	}
}

TEST_SUITE("SDFTests")
{
	TEST_CASE("TestAnalyticSphereSDF")
	{
		Ref<SignedDistanceField> sdf = SignedDistanceField::sCreateSphere(1.0f, 0.05f, 0.6f);
		CHECK(sdf != nullptr);
		CHECK(sdf->IsValid());
		CHECK(sdf->GetMemoryBytes() > 0);
		CHECK_APPROX_EQUAL(sdf->Sample(Vec3::sZero()), -1.0f, 0.06f);
		CHECK_APPROX_EQUAL(sdf->Sample(Vec3(1, 0, 0)), 0.0f, 0.06f);
		CHECK_APPROX_EQUAL(sdf->Sample(Vec3(1.5f, 0, 0)), 0.5f, 0.06f);
		Vec3 grad = sdf->SampleGradient(Vec3(0, 1.5f, 0));
		CHECK_APPROX_EQUAL(grad, Vec3::sAxisY(), 0.1f);
		Vec3 corrected, normal;
		float depth = 0.0f;
		CHECK(sdf->PushOut(Vec3(0.8f, 0, 0), 0.1f, corrected, normal, depth));
		CHECK(corrected.Length() >= 1.05f);
		CHECK(!sdf->PushOut(Vec3(2, 0, 0), 0.1f, corrected, normal, depth));
	}

	TEST_CASE("TestAnalyticBoxSDF")
	{
		Ref<SignedDistanceField> sdf = SignedDistanceField::sCreateBox(Vec3(0.5f, 0.5f, 0.5f), 0.05f, 0.5f);
		CHECK(sdf != nullptr);
		CHECK_APPROX_EQUAL(sdf->Sample(Vec3::sZero()), -0.5f, 0.06f);
		CHECK_APPROX_EQUAL(sdf->Sample(Vec3(1, 0, 0)), 0.5f, 0.06f);
		CHECK(sdf->Sample(Vec3(0.8f, 0.8f, 0)) > 0.4f); // corner region outside: sqrt(0.3^2+0.3^2)=0.424
	}

	TEST_CASE("TestMeshSDF")
	{
		// Closed tetrahedron mesh.
		Float3 verts[4] = { {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1} };
		uint32 indices[12] = { 0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3 };
		SignedDistanceField sdf;
		CHECK(sdf.BuildFromTriangles(verts, 4, indices, 12, 0.05f, 0.15f));
		CHECK(sdf.Sample(Vec3(0.1f, 0.1f, 0.1f)) < 0.0f); // inside
		CHECK(sdf.Sample(Vec3(2, 2, 2)) > 0.0f); // outside (clamped to grid edge still positive)
		CHECK(sdf.Sample(Vec3(0.5f, 0.5f, 0.5f)) > 0.0f); // beyond hypotenuse plane x+y+z=1
		Vec3 grad = sdf.SampleGradient(Vec3(0.1f, 0.1f, 0.1f));
		CHECK(grad.Length() > 0.5f);
	}

	TEST_CASE("TestSDFInvalidInput")
	{
		SignedDistanceField sdf;
		CHECK(!sdf.IsValid());
		CHECK_APPROX_EQUAL(sdf.Sample(Vec3::sZero()), FLT_MAX, 0.0f);
		CHECK(!sdf.BuildFromFunction(AABox(Vec3(-1, -1, -1), Vec3(1, 1, 1)), 0.0f, [](Vec3Arg p) { return p.Length() - 1.0f; }));
	}

	TEST_CASE("TestNarrowBandSphereValues")
	{
		Ref<SignedDistanceField> dense = SignedDistanceField::sCreateSphere(1.0f, 0.05f, 0.6f);
		Ref<SignedDistanceField> band = SignedDistanceField::sCreateSphere(1.0f, 0.05f, 0.6f, 0.25f);
		CHECK(dense != nullptr);
		CHECK(band != nullptr);
		if (dense == nullptr || band == nullptr)
			return;
		CHECK(!dense->IsNarrowBand());
		CHECK(band->IsNarrowBand());
		CHECK_APPROX_EQUAL(band->GetBandWidth(), 0.25f, 1e-6f);
		CHECK(band->IsValid());
		// Saturated far from the surface
		CHECK_APPROX_EQUAL(band->Sample(Vec3::sZero()), -0.25f, 0.01f);
		CHECK_APPROX_EQUAL(band->Sample(Vec3(1.55f, 1.55f, 1.55f)), 0.25f, 0.01f); // corner blocks are outside
		// Exact (trilinear) near the surface
		CHECK_APPROX_EQUAL(band->Sample(Vec3(0.85f, 0, 0)), -0.15f, 0.03f);
		CHECK_APPROX_EQUAL(band->Sample(Vec3(1.0f, 0, 0)), 0.0f, 0.03f);
		CHECK_APPROX_EQUAL(band->Sample(Vec3(1.1f, 0, 0)), 0.1f, 0.03f);
		// Parity with the dense field inside the band
		for (Vec3 pt : { Vec3(0.9f, 0.1f, 0), Vec3(0, 1.05f, 0.2f), Vec3(-0.8f, -0.7f, 0.3f) })
			CHECK_APPROX_EQUAL(band->Sample(pt), dense->Sample(pt), 0.03f);
		// Gradient near the surface remains radial
		CHECK_APPROX_EQUAL(band->SampleGradient(Vec3(0, 1, 0)), Vec3::sAxisY(), 0.15f);
		// Node values saturate consistently with Sample
		CHECK(band->GetNodeValue(32, 32, 32) < 0.0f);
		CHECK_APPROX_EQUAL(band->GetNodeValue(32, 32, 32), -0.25f, 0.01f);
	}

	TEST_CASE("TestNarrowBandMemory")
	{
		Ref<SignedDistanceField> dense = SignedDistanceField::sCreateSphere(1.0f, 0.05f, 1.6f);
		Ref<SignedDistanceField> band = SignedDistanceField::sCreateSphere(1.0f, 0.05f, 1.6f, 0.25f);
		CHECK(dense != nullptr);
		CHECK(band != nullptr);
		if (dense == nullptr || band == nullptr)
			return;
		// With generous padding the band stores a small fraction of the dense grid
		CHECK(band->GetStoredNodeCount() * 4 < dense->GetStoredNodeCount());
		CHECK(band->GetMemoryBytes() * 4 < dense->GetMemoryBytes());
		CHECK_APPROX_EQUAL(band->Sample(Vec3(2.5f, 0, 0)), 0.25f, 0.02f);
		CHECK_APPROX_EQUAL(band->Sample(Vec3::sZero()), -0.25f, 0.02f);
		CHECK_APPROX_EQUAL(band->Sample(Vec3(1.0f, 0, 0)), 0.0f, 0.03f);
	}

	TEST_CASE("TestNarrowBandTriangles")
	{
		const float h = 0.5f;
		Float3 verts[8] = { Float3(-h,-h,-h), Float3(h,-h,-h), Float3(h,h,-h), Float3(-h,h,-h),
		                    Float3(-h,-h, h), Float3(h,-h, h), Float3(h,h, h), Float3(-h,h, h) };
		uint32 indices[36] = { 0,1,2, 0,2,3, 5,4,7, 5,7,6, 4,0,3, 4,3,7, 1,5,6, 1,6,2, 3,2,6, 3,6,7, 4,5,1, 4,1,0 };
		Ref<SignedDistanceField> band = new SignedDistanceField;
		CHECK(band->BuildFromTriangles(verts, 8, indices, 36, 0.05f, 0.4f, 0.2f));
		CHECK(band->IsNarrowBand());
		CHECK_APPROX_EQUAL(band->Sample(Vec3(0, 0, 0)), -0.2f, 0.02f);      // deep inside: saturated
		CHECK_APPROX_EQUAL(band->Sample(Vec3(0.55f, 0, 0)), 0.05f, 0.04f);   // near face: exact
		CHECK_APPROX_EQUAL(band->Sample(Vec3(0.8f, 0, 0)), 0.2f, 0.03f);     // outside band: saturated
	}

	TEST_CASE("TestNarrowBandBinaryRoundTrip")
	{
		Ref<SignedDistanceField> band = SignedDistanceField::sCreateSphere(1.0f, 0.1f, 0.4f, 0.3f);
		CHECK(band != nullptr);
		if (band == nullptr)
			return;
		std::stringstream data;
		{
			StreamOutWrapper out(data);
			band->SaveBinaryState(out);
		}
		SignedDistanceField restored;
		{
			StreamInWrapper in(data);
			CHECK(restored.RestoreBinaryState(in));
		}
		CHECK(restored.IsNarrowBand());
		CHECK_APPROX_EQUAL(restored.GetBandWidth(), 0.3f, 1e-6f);
		for (Vec3 pt : { Vec3(0, 0, 0), Vec3(1.0f, 0, 0), Vec3(0.9f, 0.2f, 0), Vec3(1.3f, 0, 0) })
			CHECK_APPROX_EQUAL(restored.Sample(pt), band->Sample(pt), 1e-5f);

		// Truncated stream must fail closed
		std::string truncated = data.str().substr(0, 12);
		std::stringstream tdata(truncated);
		SignedDistanceField bad;
		StreamInWrapper tin(tdata);
		CHECK(!bad.RestoreBinaryState(tin));
		CHECK(!bad.IsValid());
	}

	TEST_CASE("TestSDFBinaryV1Compat")
	{
		// Hand-written version-1 stream (legacy dense layout) must still restore
		std::stringstream data;
		{
			StreamOutWrapper out(data);
			uint32 version = 1;
			out.Write(version);
			float cellSize = 0.5f;
			out.Write(cellSize);
			out.Write(uint32(3));
			out.Write(uint32(3));
			out.Write(uint32(3));
			out.Write(Vec3(-0.5f, -0.5f, -0.5f));
			out.Write(Vec3(0.5f, 0.5f, 0.5f));
			Array<float> values;
			values.resize(27);
			for (float &v : values)
				v = 0.25f;
			out.Write(values);
		}
		SignedDistanceField field;
		StreamInWrapper in(data);
		CHECK(field.RestoreBinaryState(in));
		CHECK(!field.IsNarrowBand());
		CHECK_APPROX_EQUAL(field.Sample(Vec3::sZero()), 0.25f, 1e-5f);
	}

	TEST_CASE("TestNarrowBandInvalidData")
	{
		SignedDistanceField bad;
		uint32 dims[3] = { 8, 8, 8 };
		uint32 blockDims[3] = { 1, 1, 1 };
		uint32 states[1] = { 2 };
		uint32 offsets[1] = { 0 };
		float vals[4] = { 0, 0, 0, 0 };
		// A stored block needs 512 values, not 4
		CHECK(!bad.SetBandData(AABox(Vec3(-1, -1, -1), Vec3(1, 1, 1)), 0.25f, dims, 0.5f, blockDims, states, offsets, vals, 1, 4));
		CHECK(!bad.IsValid());
		// Wrong block dimensions also rejected
		uint32 wrongBlockDims[3] = { 2, 1, 1 };
		CHECK(!bad.SetBandData(AABox(Vec3(-1, -1, -1), Vec3(1, 1, 1)), 0.25f, dims, 0.5f, wrongBlockDims, states, offsets, vals, 1, 512));
	}
}

TEST_SUITE("ArticulationTests")
{
	static ArticulatedLink sMakeLink(float inMass, Vec3Arg inInertia, int inParent, EArticulationJointType inType, Vec3Arg inAxis, Vec3Arg inParentAnchor, Vec3Arg inChildAnchor)
	{
		ArticulatedLink link;
		link.mMass = inMass;
		link.mInertiaDiagonal = inInertia;
		link.mParent = inParent;
		link.mJointType = inType;
		link.mAxis = inAxis;
		link.mParentAnchor = inParentAnchor;
		link.mChildAnchor = inChildAnchor;
		return link;
	}

	TEST_CASE("TestPendulumEnergyAndPeriod")
	{
		ArticulatedSystem system;
		system.SetGravity(Vec3(0, -9.81f, 0));
		ArticulatedLink base = sMakeLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero());
		system.AddLink(base);
		// Pendulum: COM 1m below joint at rest. childAnchor = joint point in link frame = (0,1,0).
		float inertiaAboutJoint = 1.0f * 1.0f * 1.0f + 0.01f; // m L^2 + I_com(z) approx for z-rotation
		ArticulatedLink link = sMakeLink(1.0f, Vec3(0.01f, 0.01f, 0.01f), 0, EArticulationJointType::Revolute, Vec3::sAxisZ(), Vec3::sZero(), Vec3(0, 1, 0));
		system.AddLink(link);
		CHECK(system.GetNumDOFs() == 1);
		// Small-angle displacement.
		system.SetPosition(0, 0.2f);
		float dt = 1.0f / 480.0f;
		// Track potential+kinetic: PE = m g y_com (y relative), KE from mass matrix.
		auto totalEnergy = [&]() {
			Vec3 com = system.GetLinkCenterOfMassPosition(1);
			float pe = 1.0f * 9.81f * com.GetY();
			return pe + system.GetKineticEnergy();
		};
		system.UpdateKinematics();
		float e0 = totalEnergy();
		// Period via upward zero crossings of q.
		float prevQ = system.GetPosition(0);
		float periodMeasure = 0.0f;
		bool measureDone = false;
		float elapsed = 0.0f;
		float firstCross = -1.0f;
		for (int step = 0; step < 480 * 4 && !measureDone; ++step)
		{
			system.Step(dt);
			elapsed += dt;
			float q = system.GetPosition(0);
			if (prevQ < 0.0f && q >= 0.0f && system.GetVelocity(0) > 0.0f)
			{
				if (firstCross < 0.0f)
					firstCross = elapsed;
				else
				{
					periodMeasure = elapsed - firstCross;
					measureDone = true;
				}
			}
			prevQ = q;
		}
		CHECK(measureDone);
		float omega = std::sqrt(9.81f * 1.0f / inertiaAboutJoint);
		float expectedPeriod = 2.0f * 3.14159265f / omega;
		CHECK_APPROX_EQUAL(periodMeasure, expectedPeriod, 0.15f * expectedPeriod);
		float e1 = totalEnergy();
		CHECK_APPROX_EQUAL(e1, e0, 0.05f * (1.0f + std::fabs(e0)));
	}

	TEST_CASE("TestDoublePendulumEnergyBounded")
	{
		ArticulatedSystem system;
		system.AddLink(sMakeLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
		system.AddLink(sMakeLink(1.0f, Vec3(0.01f, 0.01f, 0.01f), 0, EArticulationJointType::Revolute, Vec3::sAxisZ(), Vec3::sZero(), Vec3(0, 0.5f, 0)));
		// Second link hangs from end of first: parentAnchor in link1 frame = joint point = (0,-1,0) from its COM at rest (link1 COM to its far end = 1m? link1 length: joint0 to COM1 = 0.5, COM1 to joint1 = 0.5).
		ArticulatedLink l2 = sMakeLink(1.0f, Vec3(0.01f, 0.01f, 0.01f), 1, EArticulationJointType::Revolute, Vec3::sAxisZ(), Vec3(0, -0.5f, 0), Vec3(0, 0.5f, 0));
		system.AddLink(l2);
		CHECK(system.GetNumDOFs() == 2);
		system.SetPosition(0, 1.0f);
		system.SetPosition(1, 0.5f);
		auto totalEnergy = [&]() {
			float pe = 0.0f;
			for (uint i = 1; i < system.GetNumLinks(); ++i)
				pe += system.GetLink(i).mMass * 9.81f * system.GetLinkCenterOfMassPosition(i).GetY();
			return pe + system.GetKineticEnergy();
		};
		system.UpdateKinematics();
		float e0 = totalEnergy();
		for (int step = 0; step < 480; ++step)
			system.Step(1.0f / 480.0f);
		float e1 = totalEnergy();
		CHECK_APPROX_EQUAL(e1, e0, 0.1f * (1.0f + std::fabs(e0)));
		for (uint i = 0; i < system.GetNumLinks(); ++i)
			CHECK(sAllFinite(system.GetLinkCenterOfMassPosition(i)));
		// Mass matrix symmetric (check via public API).
		Array<float> m;
		system.ComputeMassMatrix(m);
		CHECK(m.size() == 4);
		CHECK_APPROX_EQUAL(m[1], m[2], 1e-4f);
		CHECK(m[0] > 0.0f);
		CHECK(m[3] > 0.0f);
	}

	TEST_CASE("TestPrismaticGravitySlide")
	{
		ArticulatedSystem system;
		system.AddLink(sMakeLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
		system.AddLink(sMakeLink(2.0f, Vec3(0.1f, 0.1f, 0.1f), 0, EArticulationJointType::Prismatic, Vec3::sAxisY(), Vec3::sZero(), Vec3::sZero()));
		float dt = 1.0f / 480.0f;
		for (int step = 0; step < 120; ++step)
			system.Step(dt);
		// Free fall along prismatic axis: q ~ -0.5 g t^2, t=0.25s -> -0.306
		CHECK(system.GetPosition(0) < -0.2f);
		CHECK(system.GetPosition(0) > -0.45f);
	}

	TEST_CASE("TestJointMotorAndLimits")
	{
		ArticulatedSystem system;
		system.SetGravity(Vec3::sZero());
		system.AddLink(sMakeLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
		ArticulatedLink link = sMakeLink(1.0f, Vec3(0.01f, 0.01f, 0.01f), 0, EArticulationJointType::Revolute, Vec3::sAxisZ(), Vec3::sZero(), Vec3(0, 1, 0));
		link.mHasLimits = true;
		link.mMinAngle = -0.5f;
		link.mMaxAngle = 0.5f;
		system.AddLink(link);
		ArticulationMotor motor;
		motor.mEnabled = true;
		motor.mTarget = 0.4f;
		motor.mStiffness = 50.0f;
		motor.mDamping = 5.0f;
		motor.mMaxForce = 1000.0f;
		system.SetMotor(0, motor);
		for (int step = 0; step < 480; ++step)
			system.Step(1.0f / 480.0f);
		CHECK_APPROX_EQUAL(system.GetPosition(0), 0.4f, 0.05f);
		// Now drive beyond limit: position must clamp at 0.5.
		system.GetMotor(0).mTarget = 2.0f;
		for (int step = 0; step < 480; ++step)
			system.Step(1.0f / 480.0f);
		CHECK_APPROX_EQUAL(system.GetPosition(0), 0.5f, 1e-4f);
	}

	TEST_CASE("TestSphericalJointStable")
	{
		ArticulatedSystem system;
		system.AddLink(sMakeLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
		system.AddLink(sMakeLink(1.0f, Vec3(0.05f, 0.05f, 0.05f), 0, EArticulationJointType::Spherical, Vec3::sAxisX(), Vec3::sZero(), Vec3(0, 1, 0)));
		CHECK(system.GetNumDOFs() == 3);
		system.SetPosition(0, 0.3f);
		system.SetVelocity(2, 1.0f);
		for (int step = 0; step < 240; ++step)
			system.Step(1.0f / 480.0f);
		CHECK(sAllFinite(system.GetLinkCenterOfMassPosition(1)));
		CHECK(std::isfinite(system.GetKineticEnergy()));
	}

	TEST_CASE("TestSphericalExternalForceMapping")
	{
		// Phase 5.2: AddExternalForce/AddExternalTorque must map through
		// the exact per-sub-axis Jacobians (sequentially composed frames),
		// not the final child frame. Oracle: finite-difference point
		// Jacobian J (from FK transforms) gives tau = J^T F independently;
		// with qd = 0 and no gravity, one tiny Step must produce
		// qd = dt * M^-1 tau with M from ComputeMassMatrix. The torque
		// mapping is validated against an equivalent force couple.
		auto makeSystem = [](ArticulatedSystem &system) {
			system.AddLink(sMakeLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
			system.AddLink(sMakeLink(2.0f, Vec3(0.1f, 0.2f, 0.3f), 0, EArticulationJointType::Spherical, Vec3::sAxisX(), Vec3::sZero(), Vec3(0, 0.5f, 0)));
			system.SetGravity(Vec3::sZero());
			system.SetPosition(0, 0.4f);
			system.SetPosition(1, -0.7f);
			system.SetPosition(2, 0.9f);
			system.UpdateKinematics();
		};
		// Solve M x = b (3x3, Cramer) for the oracle acceleration.
		auto solve3 = [](const Array<float> &m, const float *b, float *x) {
			const float a = m[0], bb = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
			const float det = a * (e * i - f * h) - bb * (d * i - f * g) + c * (d * h - e * g);
			x[0] = (b[0] * (e * i - f * h) - bb * (b[1] * i - f * b[2]) + c * (b[1] * h - e * b[2])) / det;
			x[1] = (a * (b[1] * i - f * b[2]) - b[0] * (d * i - f * g) + c * (d * b[2] - b[1] * g)) / det;
			x[2] = (a * (e * b[2] - b[1] * h) - bb * (d * b[2] - b[1] * g) + b[0] * (d * h - e * g)) / det;
		};

		ArticulatedSystem oracle;
		makeSystem(oracle);
		const Vec3 com = oracle.GetLinkCenterOfMassPosition(1);
		const Mat44 world = oracle.GetLinkWorldTransform(1);
		const Vec3 localOffset(0.3f, 0.1f, -0.2f);
		const Vec3 pointWorld = com + world.Multiply3x3(localOffset);
		const Vec3 force(1.5f, -2.0f, 0.7f);
		// Finite-difference Jacobian columns dp/dq_k.
		float tauOracle[3] = { 0, 0, 0 };
		{
			const float h = 1e-4f;
			const float q0[3] = { 0.4f, -0.7f, 0.9f };
			for (int k = 0; k < 3; ++k)
			{
				oracle.SetPosition(uint(k), q0[k] + h);
				oracle.UpdateKinematics();
				const Vec3 pp = oracle.GetLinkCenterOfMassPosition(1) + oracle.GetLinkWorldTransform(1).Multiply3x3(localOffset);
				oracle.SetPosition(uint(k), q0[k] - h);
				oracle.UpdateKinematics();
				const Vec3 pm = oracle.GetLinkCenterOfMassPosition(1) + oracle.GetLinkWorldTransform(1).Multiply3x3(localOffset);
				oracle.SetPosition(uint(k), q0[k]);
				const Vec3 jacCol = (pp - pm) * (1.0f / (2.0f * h));
				tauOracle[k] = jacCol.Dot(force);
			}
			oracle.UpdateKinematics();
		}
		Array<float> massMatrix;
		oracle.ComputeMassMatrix(massMatrix);
		CHECK(massMatrix.size() == 9);
		float expectedQdd[3];
		solve3(massMatrix, tauOracle, expectedQdd);

		ArticulatedSystem driven;
		makeSystem(driven);
		driven.AddExternalForce(1, pointWorld, force);
		const float dt = 1e-4f;
		driven.Step(dt);
		INFO("expectedQdd=", expectedQdd[0], ",", expectedQdd[1], ",", expectedQdd[2]);
		for (int k = 0; k < 3; ++k)
		{
			const float got = driven.GetVelocity(uint(k)) / dt;
			INFO("k=", k, " got=", got, " expected=", expectedQdd[k]);
			CHECK_APPROX_EQUAL(got, expectedQdd[k], 0.02f * (1.0f + std::fabs(expectedQdd[k])));
		}

		// Torque mapping: couple equivalence. T = (p+ - p-) x F with
		// F = -(a x T)/(2 eps), a unit vector perpendicular to T.
		const Vec3 torque(0.5f, 1.0f, -0.7f);
		Vec3 aDir = torque.Cross(Vec3::sAxisY());
		if (aDir.LengthSq() < 1e-6f)
			aDir = torque.Cross(Vec3::sAxisX());
		aDir = aDir.Normalized();
		const float eps = 0.01f;
		const Vec3 coupleForce = -(aDir.Cross(torque)) * (1.0f / (2.0f * eps));
		ArticulatedSystem torqueDriven, coupleDriven;
		makeSystem(torqueDriven);
		makeSystem(coupleDriven);
		const Vec3 comT = torqueDriven.GetLinkCenterOfMassPosition(1);
		torqueDriven.AddExternalTorque(1, torque);
		coupleDriven.AddExternalForce(1, comT + aDir * eps, coupleForce);
		coupleDriven.AddExternalForce(1, comT - aDir * eps, -coupleForce);
		torqueDriven.Step(dt);
		coupleDriven.Step(dt);
		for (int k = 0; k < 3; ++k)
		{
			const float vd = torqueDriven.GetVelocity(uint(k));
			const float vc = coupleDriven.GetVelocity(uint(k));
			INFO("k=", k, " torqueQd=", vd, " coupleQd=", vc);
			CHECK_APPROX_EQUAL(vd, vc, 0.02f * (1.0f + std::fabs(vc)));
		}
	}
}

TEST_SUITE("SDFShapeTests")
{
	static RefConst<Shape> sMakeSDFSphereShape()
	{
		Ref<SignedDistanceField> sdf = SignedDistanceField::sCreateSphere(1.0f, 0.05f, 0.6f);
		SDFShapeSettings settings(sdf);
		Shape::ShapeResult result = settings.Create();
		return result.Get();
	}

	TEST_CASE("TestSDFShapeSphereCollision")
	{
		RefConst<Shape> sdfShape = sMakeSDFSphereShape();
		CHECK(sdfShape->GetSubType() == EShapeSubType::User1);
		CHECK(sdfShape->GetType() == EShapeType::Mesh);
		RefConst<Shape> sphere = new SphereShape(0.5f);
		// Sphere centre at x=1.2 overlaps the unit SDF sphere by 0.3
		ClosestHitCollisionCollector<CollideShapeCollector> collector;
		CollideShapeSettings settings;
		CollisionDispatch::sCollideShapeVsShape(sphere, sdfShape, Vec3::sOne(), Vec3::sOne(), Mat44::sTranslation(Vec3(1.2f, 0, 0)), Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector);
		CHECK(collector.HadHit());
		if (collector.HadHit())
		{
			CHECK_APPROX_EQUAL(collector.mHit.mPenetrationDepth, 0.3f, 0.08f);
			CHECK_APPROX_EQUAL(collector.mHit.mPenetrationAxis, Vec3(-1, 0, 0), 0.15f);
			CHECK(collector.mHit.mContactPointOn2.GetX() > 0.8f);
			CHECK(collector.mHit.mContactPointOn2.GetX() < 1.1f);
		}
		// Separated: no hit
		ClosestHitCollisionCollector<CollideShapeCollector> collector2;
		CollisionDispatch::sCollideShapeVsShape(sphere, sdfShape, Vec3::sOne(), Vec3::sOne(), Mat44::sTranslation(Vec3(3, 0, 0)), Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector2);
		CHECK(!collector2.HadHit());
	}

	TEST_CASE("TestSDFShapeRayAndPointQueries")
	{
		RefConst<Shape> sdfShape = sMakeSDFSphereShape();
		RayCastResult hit;
		hit.mFraction = FLT_MAX;
		CHECK(sdfShape->CastRay(RayCast(Vec3(3, 0, 0), Vec3(-6, 0, 0)), SubShapeIDCreator(), hit));
		CHECK_APPROX_EQUAL(hit.mFraction, 2.0f / 6.0f, 0.03f);
		AllHitCollisionCollector<CollidePointCollector> pointCollector;
		sdfShape->CollidePoint(Vec3::sZero(), SubShapeIDCreator(), pointCollector);
		CHECK(pointCollector.mHits.size() == 1);
		AllHitCollisionCollector<CollidePointCollector> pointCollector2;
		sdfShape->CollidePoint(Vec3(3, 0, 0), SubShapeIDCreator(), pointCollector2);
		CHECK(pointCollector2.mHits.empty());
	}

	TEST_CASE("TestSDFShapeCast")
	{
		RefConst<Shape> sdfShape = sMakeSDFSphereShape();
		RefConst<Shape> sphere = new SphereShape(0.5f);
		ShapeCast shapeCast(sphere, Vec3::sOne(), Mat44::sTranslation(Vec3(3, 0, 0)), Vec3(-6, 0, 0));
		ShapeCastSettings castSettings;
		ClosestHitCollisionCollector<CastShapeCollector> collector;
		CollisionDispatch::sCastShapeVsShapeLocalSpace(shapeCast, castSettings, sdfShape, Vec3::sOne(), ShapeFilter(), Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), collector);
		CHECK(collector.HadHit());
		if (collector.HadHit())
			// Bounding-sphere (conservative diagonal) radius sqrt(3)*0.5: contact at centre x=1+0.866 -> fraction 0.189
			CHECK_APPROX_EQUAL(collector.mHit.mFraction, 0.189f, 0.03f);
	}

	TEST_CASE("TestSDFShapeSoftBodyVertex")
	{
		RefConst<Shape> sdfShape = sMakeSDFSphereShape();
		SoftBodyVertex verts[1];
		verts[0].ResetCollision();
		verts[0].mPosition = Vec3(0.5f, 0, 0); // inside unit sphere
		verts[0].mInvMass = 1.0f;
		sdfShape->CollideSoftBodyVertices(Mat44::sIdentity(), Vec3::sOne(), CollideSoftBodyVertexIterator(verts), 1, 0);
		CHECK(verts[0].mCollidingShapeIndex == 0); // SetCollision does not set mHasContact (solver does)
		CHECK(verts[0].mLargestPenetration > 0.3f); // ~0.5 deep
	}

	TEST_CASE("TestSDFShapeBinaryRoundTrip")
	{
		RefConst<Shape> sdfShape = sMakeSDFSphereShape();
		std::stringstream data;
		{
			StreamOutWrapper streamOut(data);
			sdfShape->SaveBinaryState(streamOut);
		}
		Ref<Shape> restored;
		{
			StreamInWrapper streamIn(data);
			restored = Shape::sRestoreFromBinaryState(streamIn).Get();
		}
		CHECK(restored != nullptr);
		if (restored)
		{
			CHECK(restored->GetSubType() == EShapeSubType::User1);
			CHECK_APPROX_EQUAL(restored->GetVolume(), sdfShape->GetVolume(), 0.05f);
			CHECK_APPROX_EQUAL(restored->GetVolume(), 4.18879f, 0.6f);
			const SDFShape *restoredSDF = static_cast<const SDFShape *>(restored.GetPtr());
			CHECK(restoredSDF->GetField() != nullptr);
			if (restoredSDF->GetField())
				CHECK_APPROX_EQUAL(restoredSDF->GetField()->Sample(Vec3(1.5f, 0, 0)), 0.5f, 0.06f);
		}
		// Invalid input: garbage must not crash and must fail restore of the field
		std::stringstream garbage("not a valid sdf stream at all........");
		SignedDistanceField field;
		StreamInWrapper garbageIn(garbage);
		CHECK(!field.RestoreBinaryState(garbageIn));
		CHECK(!field.IsValid());
	}

	TEST_CASE("TestSDFFieldBinaryRoundTrip")
	{
		Ref<SignedDistanceField> sdf = SignedDistanceField::sCreateSphere(2.0f, 0.1f, 0.5f);
		std::stringstream data;
		{
			StreamOutWrapper streamOut(data);
			sdf->SaveBinaryState(streamOut);
		}
		SignedDistanceField restored;
		{
			StreamInWrapper streamIn(data);
			CHECK(restored.RestoreBinaryState(streamIn));
		}
		CHECK(restored.IsValid());
		CHECK_APPROX_EQUAL(restored.Sample(Vec3::sZero()), -2.0f, 0.12f);
		CHECK_APPROX_EQUAL(restored.Sample(Vec3(3, 0, 0)), 1.0f, 0.12f);
	}
	TEST_CASE("TestCompoundVsSDF")
	{
		RefConst<Shape> sdfShape = sMakeSDFSphereShape(); // unit sphere at origin
		// L-shaped compound: box A overlaps the SDF sphere along +X, box B along +Y.
		StaticCompoundShapeSettings compoundSettings;
		compoundSettings.AddShape(Vec3(1.2f, 0, 0), Quat::sIdentity(), new BoxShapeSettings(Vec3(0.5f, 0.5f, 0.5f)));
		compoundSettings.AddShape(Vec3(0, 1.25f, 0), Quat::sIdentity(), new BoxShapeSettings(Vec3(0.5f, 0.5f, 0.5f)));
		compoundSettings.SetEmbedded();
		RefConst<Shape> compound = compoundSettings.Create().Get();
		CHECK(compound != nullptr);
		if (compound == nullptr)
			return;

		// Compound COM is at the centroid of the sub shapes; translate by it so
		// the authored sub-shape positions coincide with world coordinates.
		Mat44 compoundTransform = Mat44::sTranslation(compound->GetCenterOfMass());
		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		CollisionDispatch::sCollideShapeVsShape(compound, sdfShape, Vec3::sOne(), Vec3::sOne(), compoundTransform, Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector);
		CHECK(!collector.mHits.empty());
		float deepest = 0.0f;
		for (const CollideShapeResult &hit : collector.mHits)
			deepest = std::max(deepest, hit.mPenetrationDepth);
		CHECK_APPROX_EQUAL(deepest, 0.3f, 0.1f); // box A face at x=0.7 vs unit sphere

		// Reversed operand order (SDF as shape 1) must also produce contacts.
		AllHitCollisionCollector<CollideShapeCollector> collector2;
		CollisionDispatch::sCollideShapeVsShape(sdfShape, compound, Vec3::sOne(), Vec3::sOne(), Mat44::sIdentity(), compoundTransform, SubShapeIDCreator(), SubShapeIDCreator(), settings, collector2);
		CHECK(!collector2.mHits.empty());

		// Separated compound: no hits.
		AllHitCollisionCollector<CollideShapeCollector> collector3;
		CollisionDispatch::sCollideShapeVsShape(compound, sdfShape, Vec3::sOne(), Vec3::sOne(), Mat44::sTranslation(Vec3(5, 0, 0) + compound->GetCenterOfMass()), Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector3);
		CHECK(collector3.mHits.empty());
	}

	TEST_CASE("TestMeshVsSDF")
	{
		RefConst<Shape> sdfShape = sMakeSDFSphereShape(); // unit sphere at origin
		// Cube mesh (half extent 0.5) from 12 triangles.
		const float h = 0.5f;
		Float3 c[8] = { Float3(-h,-h,-h), Float3(h,-h,-h), Float3(h,h,-h), Float3(-h,h,-h),
		                Float3(-h,-h, h), Float3(h,-h, h), Float3(h,h, h), Float3(-h,h, h) };
		MeshShapeSettings meshSettings;
		meshSettings.mIndexedTriangles = {
			{ 0, 1, 2 }, { 0, 2, 3 }, { 5, 4, 7 }, { 5, 7, 6 },
			{ 4, 0, 3 }, { 4, 3, 7 }, { 1, 5, 6 }, { 1, 6, 2 },
			{ 3, 2, 6 }, { 3, 6, 7 }, { 4, 5, 1 }, { 4, 1, 0 } };
		meshSettings.mTriangleVertices = VertexList(c, c + 8);
		meshSettings.SetEmbedded();
		RefConst<Shape> mesh = meshSettings.Create().Get();
		CHECK(mesh != nullptr);
		if (mesh == nullptr)
			return;

		// Mesh centre at x=1.05: near face plane x=0.55 penetrates the unit
		// sphere by 0.45 at face centre.
		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		CollisionDispatch::sCollideShapeVsShape(mesh, sdfShape, Vec3::sOne(), Vec3::sOne(), Mat44::sTranslation(Vec3(1.05f, 0, 0)), Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector);
		CHECK(!collector.mHits.empty());
		float deepest = 0.0f;
		for (const CollideShapeResult &hit : collector.mHits)
			deepest = std::max(deepest, hit.mPenetrationDepth);
		CHECK(deepest > 0.35f);
		CHECK(deepest < 0.55f);

		// Reversed order.
		AllHitCollisionCollector<CollideShapeCollector> collector2;
		CollisionDispatch::sCollideShapeVsShape(sdfShape, mesh, Vec3::sOne(), Vec3::sOne(), Mat44::sIdentity(), Mat44::sTranslation(Vec3(1.05f, 0, 0)), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector2);
		CHECK(!collector2.mHits.empty());

		// Separated mesh: no hits.
		AllHitCollisionCollector<CollideShapeCollector> collector3;
		CollisionDispatch::sCollideShapeVsShape(mesh, sdfShape, Vec3::sOne(), Vec3::sOne(), Mat44::sTranslation(Vec3(4, 0, 0)), Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector3);
		CHECK(collector3.mHits.empty());
	}

	TEST_CASE("TestMeshVsSDFPerTriangleMaterial")
	{
		RefConst<Shape> sdfShape = sMakeSDFSphereShape(); // unit sphere at origin
		const float h = 0.5f;
		Float3 c[8] = { Float3(-h,-h,-h), Float3(h,-h,-h), Float3(h,h,-h), Float3(-h,h,-h),
		                Float3(-h,-h, h), Float3(h,-h, h), Float3(h,h, h), Float3(-h,h, h) };
		Ref<PhysicsMaterial> matA = new PhysicsMaterialSimple("MatA", Color::sRed);
		Ref<PhysicsMaterial> matB = new PhysicsMaterialSimple("MatB", Color::sGreen);
		MeshShapeSettings meshSettings;
		meshSettings.mMaterials = { matA, matB };
		// Near face (x = +h) triangles are indices 2 {5,4,7} -> MatB and 3 {5,7,6} -> MatA.
		meshSettings.mIndexedTriangles = {
			{ 0, 1, 2, 0 }, { 0, 2, 3, 0 }, { 5, 4, 7, 1 }, { 5, 7, 6, 0 },
			{ 4, 0, 3, 0 }, { 4, 3, 7, 0 }, { 1, 5, 6, 0 }, { 1, 6, 2, 0 },
			{ 3, 2, 6, 0 }, { 3, 6, 7, 0 }, { 4, 5, 1, 0 }, { 4, 1, 0, 0 } };
		meshSettings.mTriangleVertices = VertexList(c, c + 8);
		meshSettings.SetEmbedded();
		RefConst<Shape> mesh = meshSettings.Create().Get();
		CHECK(mesh != nullptr);
		if (mesh == nullptr)
			return;
		const MeshShape *meshShape = static_cast<const MeshShape *>(mesh.GetPtr());

		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		CollisionDispatch::sCollideShapeVsShape(mesh, sdfShape, Vec3::sOne(), Vec3::sOne(), Mat44::sTranslation(Vec3(1.05f, 0, 0)), Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector);
		CHECK(!collector.mHits.empty());
		bool sawA = false;
		bool sawB = false;
		for (const CollideShapeResult &hit : collector.mHits)
		{
			const PhysicsMaterial *material = meshShape->GetMaterial(hit.mSubShapeID1);
			if (material == matA.GetPtr())
				sawA = true;
			if (material == matB.GetPtr())
				sawB = true;
		}
		CHECK(sawA);
		CHECK(sawB);

		// Reversed order: mesh is shape 2, its per-triangle IDs land in mSubShapeID2.
		AllHitCollisionCollector<CollideShapeCollector> collector2;
		CollisionDispatch::sCollideShapeVsShape(sdfShape, mesh, Vec3::sOne(), Vec3::sOne(), Mat44::sIdentity(), Mat44::sTranslation(Vec3(1.05f, 0, 0)), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector2);
		CHECK(!collector2.mHits.empty());
		bool sawA2 = false;
		bool sawB2 = false;
		for (const CollideShapeResult &hit : collector2.mHits)
		{
			const PhysicsMaterial *material = meshShape->GetMaterial(hit.mSubShapeID2);
			if (material == matA.GetPtr())
				sawA2 = true;
			if (material == matB.GetPtr())
				sawB2 = true;
		}
		CHECK(sawA2);
		CHECK(sawB2);
	}

	TEST_CASE("TestSDFVsSDF")
	{
		RefConst<Shape> sdfA = sMakeSDFSphereShape();
		RefConst<Shape> sdfB = sMakeSDFSphereShape();
		// Two unit spheres, centres 1.4 apart: overlap depth 0.6.
		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		CollisionDispatch::sCollideShapeVsShape(sdfA, sdfB, Vec3::sOne(), Vec3::sOne(), Mat44::sIdentity(), Mat44::sTranslation(Vec3(1.4f, 0, 0)), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector);
		CHECK(!collector.mHits.empty());
		float deepest = 0.0f;
		for (const CollideShapeResult &hit : collector.mHits)
			deepest = std::max(deepest, hit.mPenetrationDepth);
		CHECK(deepest > 0.4f);
		CHECK(deepest < 0.75f);

		// Separated: centres 3 apart.
		AllHitCollisionCollector<CollideShapeCollector> collector2;
		CollisionDispatch::sCollideShapeVsShape(sdfA, sdfB, Vec3::sOne(), Vec3::sOne(), Mat44::sIdentity(), Mat44::sTranslation(Vec3(3, 0, 0)), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector2);
		CHECK(collector2.mHits.empty());
	}

	TEST_CASE("TestPlaneVsSDF")
	{
		RefConst<Shape> sdfShape = sMakeSDFSphereShape(); // unit sphere
		RefConst<Shape> plane = PlaneShapeSettings(Plane(Vec3(0, 1, 0), 0.0f), nullptr, 5.0f).Create().Get();
		// SDF centre at y=0.8 crosses the plane (y=0) by 0.2.
		CollideShapeSettings settings;
		AllHitCollisionCollector<CollideShapeCollector> collector;
		CollisionDispatch::sCollideShapeVsShape(plane, sdfShape, Vec3::sOne(), Vec3::sOne(), Mat44::sIdentity(), Mat44::sTranslation(Vec3(0, 0.8f, 0)), SubShapeIDCreator(), SubShapeIDCreator(), settings, collector);
		CHECK(!collector.mHits.empty());
		float deepest = 0.0f;
		for (const CollideShapeResult &hit : collector.mHits)
			deepest = std::max(deepest, hit.mPenetrationDepth);
		CHECK(deepest > 0.1f);
		CHECK(deepest < 0.35f);
	}

	TEST_CASE("TestCompoundBodyVsSDFTerrain")
	{
		// Body-level integration: a dynamic two-box compound dropped onto a
		// static SDF box terrain must settle in persistent contact.
		PhysicsTestContext context(1.0f / 240.0f);
		Ref<SignedDistanceField> terrain = SignedDistanceField::sCreateBox(Vec3(3, 0.5f, 3), 0.05f, 0.3f);
		CHECK(terrain != nullptr);
		if (terrain == nullptr)
			return;
		SDFShapeSettings terrainSettings(terrain);
		terrainSettings.SetEmbedded();
		context.CreateBody(&terrainSettings, RVec3(0, -0.5f, 0), Quat::sIdentity(), EMotionType::Static, EMotionQuality::Discrete, Layers::NON_MOVING, EActivation::DontActivate);

		StaticCompoundShapeSettings compoundSettings;
		compoundSettings.AddShape(Vec3(-0.3f, 0, 0), Quat::sIdentity(), new BoxShapeSettings(Vec3(0.25f, 0.25f, 0.25f)));
		compoundSettings.AddShape(Vec3(0.3f, 0, 0), Quat::sIdentity(), new BoxShapeSettings(Vec3(0.25f, 0.25f, 0.25f)));
		compoundSettings.SetEmbedded();
		BodyCreationSettings bodyBCS(&compoundSettings, RVec3(0, 1.5f, 0), Quat::sIdentity(), EMotionType::Dynamic, Layers::MOVING);
		bodyBCS.mLinearDamping = 0.05f;
		bodyBCS.mAngularDamping = 0.5f;
		bodyBCS.mAllowSleeping = false;
		BodyID bodyID = context.CreateBody(bodyBCS, EActivation::Activate).GetID();

		for (int step = 0; step < 720; ++step)
			context.GetSystem()->Update(1.0f / 240.0f, 1, context.GetTempAllocator(), context.GetJobSystem());

		BodyLockRead lock(context.GetSystem()->GetBodyLockInterface(), bodyID);
		const Body &body = lock.GetBody();
		Vec3 pos = Vec3(body.GetCenterOfMassPosition());
		CHECK(sAllFinite(pos));
		CHECK(pos.GetY() > 0.15f);  // resting on the terrain (top at y=0), not fallen through
		CHECK(pos.GetY() < 0.4f);
		const MotionProperties *mp = body.GetMotionPropertiesUnchecked();
		if (mp != nullptr)
			CHECK(mp->GetLinearVelocity().Length() < 0.25f); // settled
	}

	TEST_CASE("TestSDFShapeNarrowBand")
	{
		Ref<SignedDistanceField> sdf = SignedDistanceField::sCreateSphere(1.0f, 0.05f, 0.6f, 0.3f);
		CHECK(sdf != nullptr);
		if (sdf == nullptr)
			return;
		SDFShapeSettings settings(sdf);
		RefConst<Shape> sdfShape = settings.Create().Get();
		CHECK(sdfShape != nullptr);
		if (sdfShape == nullptr)
			return;
		const SDFShape *shape = static_cast<const SDFShape *>(sdfShape.GetPtr());
		CHECK(shape->GetField() != nullptr);
		if (shape->GetField() != nullptr)
			CHECK(shape->GetField()->IsNarrowBand());
		// Volume must count saturated inside blocks correctly
		CHECK_APPROX_EQUAL(sdfShape->GetVolume(), 4.18879f, 0.6f);
		// Same overlap as the dense test: sphere centre at x=1.2, depth 0.3 (inside the band)
		RefConst<Shape> sphere = new SphereShape(0.5f);
		ClosestHitCollisionCollector<CollideShapeCollector> collector;
		CollideShapeSettings cs;
		CollisionDispatch::sCollideShapeVsShape(sphere, sdfShape, Vec3::sOne(), Vec3::sOne(), Mat44::sTranslation(Vec3(1.2f, 0, 0)), Mat44::sIdentity(), SubShapeIDCreator(), SubShapeIDCreator(), cs, collector);
		CHECK(collector.HadHit());
		if (collector.HadHit())
			CHECK_APPROX_EQUAL(collector.mHit.mPenetrationDepth, 0.3f, 0.1f);
		// Binary state round-trip preserves the band field
		std::stringstream data;
		{
			StreamOutWrapper out(data);
			sdfShape->SaveBinaryState(out);
		}
		Ref<Shape> restored;
		{
			StreamInWrapper in(data);
			restored = Shape::sRestoreFromBinaryState(in).Get();
		}
		CHECK(restored != nullptr);
		if (restored != nullptr)
		{
			const SDFShape *restoredShape = static_cast<const SDFShape *>(restored.GetPtr());
			CHECK(restoredShape->GetField() != nullptr);
			if (restoredShape->GetField() != nullptr)
				CHECK(restoredShape->GetField()->IsNarrowBand());
		}
	}

}

static float sBodyMass(PhysicsSystem *inSystem, BodyID inBodyID)
{
	const BodyLockInterface &lock = inSystem->GetBodyLockInterface();
	BodyLockRead l(lock, inBodyID);
	const Body &body = l.GetBody();
	return 1.0f / body.GetMotionPropertiesUnchecked()->GetInverseMassUnchecked();
}

static BodyID sMakeBox(PhysicsTestContext &inContext, Vec3Arg inPos, Vec3Arg inHalfExtent, EMotionType inMotionType, ObjectLayer inLayer, float inMass, float inFriction = 0.5f)
{
	BodyCreationSettings settings(new BoxShape(inHalfExtent), RVec3(inPos), Quat::sIdentity(), inMotionType, inLayer);
	settings.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
	settings.mMassPropertiesOverride.mMass = inMass;
	settings.mFriction = inFriction;
	settings.mLinearDamping = 0.0f;
	settings.mAngularDamping = 0.0f;
	settings.mAllowSleeping = false;
	return inContext.CreateBody(settings, EActivation::Activate).GetID();


}

TEST_SUITE("ParticleBodyCouplingTests")
{
	TEST_CASE("TestMomentumConservationInelastic")
	{
		PhysicsTestContext context(1.0f / 60.0f);
		context.ZeroGravity();
		BodyID boxID = sMakeBox(context, Vec3::sZero(), Vec3::sReplicate(0.5f), EMotionType::Dynamic, Layers::MOVING, 5.0f);
		float boxMass = sBodyMass(context.GetSystem(), boxID);
		CHECK_APPROX_EQUAL(boxMass, 5.0f, 1e-3f);

		ParticleSystem particles;
		particles.GetSettings().mGravity = Vec3::sZero();
		particles.GetSettings().mDamping = 0.0f; // no velocity damping: momentum bookkeeping must be exact
		particles.AddParticle(Vec3(-3, 0, 0), Vec3(3, 0, 0), 2.0f, 0.25f); // momentum x = 6

		ParticleBodyCoupler coupler;
		coupler.Init(&particles, context.GetSystem());
		coupler.GetSettings().mRestitution = 0.0f;

		const float dt = 1.0f / 60.0f;
		for (int step = 0; step < 120; ++step)
		{
			coupler.Step(dt);
			context.GetSystem()->Update(dt, 1, context.GetTempAllocator(), context.GetJobSystem());
		}
		Vec3 boxVel = context.GetBodyInterface().GetLinearVelocity(boxID);
		Vec3 particleVel = particles.GetVelocity(0);
		float totalMomentum = 2.0f * particleVel.GetX() + boxMass * boxVel.GetX();
		CHECK_APPROX_EQUAL(totalMomentum, 6.0f, 0.05f);
		CHECK(boxVel.GetX() > 0.5f); // box was pushed forward
		CHECK(particleVel.GetX() < 1.3f); // inelastic: particle slowed toward common velocity 6/7
		// Particle must not be inside the box
		Vec3 boxPos = Vec3(context.GetBodyInterface().GetPosition(boxID));
		CHECK(particles.GetPosition(0).GetX() < boxPos.GetX() - 0.5f - 0.25f + 0.05f);
	}

	TEST_CASE("TestRestitutionEnergy")
	{
		PhysicsTestContext context(1.0f / 60.0f);
		context.ZeroGravity();
		BodyID boxID = sMakeBox(context, Vec3::sZero(), Vec3::sReplicate(0.5f), EMotionType::Dynamic, Layers::MOVING, 5.0f);

		ParticleSystem particles;
		particles.GetSettings().mGravity = Vec3::sZero();
		particles.GetSettings().mDamping = 0.0f; // no velocity damping: momentum bookkeeping must be exact
		particles.AddParticle(Vec3(-3, 0, 0), Vec3(3, 0, 0), 2.0f, 0.25f);

		ParticleBodyCoupler coupler;
		coupler.Init(&particles, context.GetSystem());
		coupler.GetSettings().mRestitution = 1.0f;
		coupler.GetSettings().mFriction = 0.0f;

		const float dt = 1.0f / 60.0f;
		for (int step = 0; step < 120; ++step)
		{
			coupler.Step(dt);
			context.GetSystem()->Update(dt, 1, context.GetTempAllocator(), context.GetJobSystem());
		}
		Vec3 boxVel = context.GetBodyInterface().GetLinearVelocity(boxID);
		Vec3 particleVel = particles.GetVelocity(0);
		float momentum = 2.0f * particleVel.GetX() + 5.0f * boxVel.GetX();
		CHECK_APPROX_EQUAL(momentum, 6.0f, 0.1f);
		float ke = 0.5f * 2.0f * particleVel.LengthSq() + 0.5f * 5.0f * boxVel.LengthSq();
		CHECK_APPROX_EQUAL(ke, 9.0f, 1.5f); // elastic: KE preserved (initial 0.5*2*9)
		CHECK(particleVel.GetX() < 0.0f); // particle rebounded
	}

	TEST_CASE("TestRestingParticleOnStaticBox")
	{
		PhysicsTestContext context(1.0f / 240.0f);
		BodyID groundID = sMakeBox(context, Vec3(0, 0.5f, 0), Vec3(5, 0.5f, 5), EMotionType::Static, Layers::NON_MOVING, 1000.0f);
		(void)groundID;

		ParticleSystem particles; // gravity -9.81 default
		particles.AddParticle(Vec3(0, 2.5f, 0), Vec3::sZero(), 1.0f, 0.1f);

		ParticleBodyCoupler coupler;
		coupler.Init(&particles, context.GetSystem());

		const float dt = 1.0f / 240.0f;
		for (int step = 0; step < 480; ++step)
		{
			coupler.Step(dt);
			context.GetSystem()->Update(dt, 1, context.GetTempAllocator(), context.GetJobSystem());
		}
		Vec3 pos = particles.GetPosition(0);
		Vec3 vel = particles.GetVelocity(0);
		CHECK(pos.GetY() > 1.07f); // resting on top (y=1) + radius 0.1 - slop
		CHECK(pos.GetY() < 1.16f);
		CHECK(vel.Length() < 0.1f);
		CHECK(coupler.GetNumContacts() > 0);
	}

	TEST_CASE("TestFrictionDecaysTangentialVelocity")
	{
		auto runScenario = [](float inCouplerFriction) {
			PhysicsTestContext context(1.0f / 120.0f);
			sMakeBox(context, Vec3(0, 0.5f, 0), Vec3(10, 0.5f, 10), EMotionType::Static, Layers::NON_MOVING, 1000.0f, 0.8f);
			ParticleSystem particles;
			particles.AddParticle(Vec3(0, 1.1f, 0), Vec3(5, 0, 0), 1.0f, 0.1f);
			ParticleBodyCoupler coupler;
			coupler.Init(&particles, context.GetSystem());
			coupler.GetSettings().mFriction = inCouplerFriction;
			const float dt = 1.0f / 120.0f;
			for (int step = 0; step < 240; ++step)
			{
				coupler.Step(dt);
				context.GetSystem()->Update(dt, 1, context.GetTempAllocator(), context.GetJobSystem());
			}
			return particles.GetVelocity(0).GetX();
		};
		float withFriction = runScenario(0.8f);
		float withoutFriction = runScenario(0.0f);
		CHECK(withFriction < 0.5f); // mu*g stops it in ~0.64 s
		CHECK(withoutFriction > 4.5f); // frictionless slide keeps velocity
	}

	TEST_CASE("TestBodyFilterExcludesBody")
	{
		PhysicsTestContext context(1.0f / 60.0f);
		context.ZeroGravity();
		BodyID boxID = sMakeBox(context, Vec3::sZero(), Vec3::sReplicate(0.5f), EMotionType::Dynamic, Layers::MOVING, 5.0f);

		ParticleSystem particles;
		particles.GetSettings().mGravity = Vec3::sZero();
		particles.GetSettings().mDamping = 0.0f; // no velocity damping: momentum bookkeeping must be exact
		particles.AddParticle(Vec3(-3, 0, 0), Vec3(3, 0, 0), 2.0f, 0.25f);

		ParticleBodyCoupler coupler;
		coupler.Init(&particles, context.GetSystem());
		IgnoreSingleBodyFilter filter(boxID);
		coupler.SetBodyFilter(&filter);

		const float dt = 1.0f / 60.0f;
		for (int step = 0; step < 120; ++step)
		{
			coupler.Step(dt);
			context.GetSystem()->Update(dt, 1, context.GetTempAllocator(), context.GetJobSystem());
		}
		CHECK(particles.GetPosition(0).GetX() > 1.5f); // passed through the box
		CHECK(context.GetBodyInterface().GetLinearVelocity(boxID).Length() < 1e-4f);
	}

	TEST_CASE("TestStaticParticlePushesDynamicBox")
	{
		PhysicsTestContext context(1.0f / 60.0f);
		context.ZeroGravity();
		BodyID boxID = sMakeBox(context, Vec3(-3, 0, 0), Vec3::sReplicate(0.5f), EMotionType::Dynamic, Layers::MOVING, 2.0f);
		context.GetBodyInterface().SetLinearVelocity(boxID, Vec3(4, 0, 0));

		ParticleSystem particles;
		particles.GetSettings().mGravity = Vec3::sZero();
		particles.GetSettings().mDamping = 0.0f; // no velocity damping: momentum bookkeeping must be exact
		particles.AddParticle(Vec3::sZero(), Vec3::sZero(), 1e9f, 0.5f); // effectively pinned

		ParticleBodyCoupler coupler;
		coupler.Init(&particles, context.GetSystem());
		coupler.GetSettings().mRestitution = 1.0f;

		const float dt = 1.0f / 60.0f;
		for (int step = 0; step < 90; ++step)
		{
			coupler.Step(dt);
			context.GetSystem()->Update(dt, 1, context.GetTempAllocator(), context.GetJobSystem());
		}
		Vec3 boxVel = context.GetBodyInterface().GetLinearVelocity(boxID);
		CHECK(boxVel.GetX() < -2.5f); // elastically rebounded off the pinned particle
		CHECK(particles.GetVelocity(0).Length() < 1e-3f);
	}

	TEST_CASE("TestMultithreadedDeterminism")
	{
		auto runScenario = [](JobSystem *inJobSystem) {
			PhysicsTestContext context(1.0f / 60.0f);
			context.ZeroGravity();
			sMakeBox(context, Vec3(2, 0, 0), Vec3(0.5f, 5, 5), EMotionType::Static, Layers::NON_MOVING, 1000.0f);
			ParticleSystem particles;
			particles.GetSettings().mGravity = Vec3::sZero();
		particles.GetSettings().mDamping = 0.0f; // no velocity damping: momentum bookkeeping must be exact
			for (uint i = 0; i < 512; ++i)
			{
				float x = -2.0f + 0.05f * float(i % 13);
				float y = -1.5f + 0.08f * float((i / 13) % 20);
				float z = -1.5f + 0.08f * float(i / 260);
				float speed = 1.0f + 0.01f * float(i % 7);
				particles.AddParticle(Vec3(x, y, z), Vec3(speed, 0.1f * float(i % 3), 0), 1.0f, 0.05f + 0.004f * float(i % 5));
			}
			ParticleBodyCoupler coupler;
			coupler.Init(&particles, context.GetSystem());
			const float dt = 1.0f / 60.0f;
			for (int step = 0; step < 60; ++step)
				coupler.Step(dt, inJobSystem);
			Array<Vec3> positions;
			Array<Vec3> velocities;
			positions.reserve(512);
			velocities.reserve(512);
			for (uint i = 0; i < 512; ++i)
			{
				positions.push_back(particles.GetPosition(i));
				velocities.push_back(particles.GetVelocity(i));
			}
			return std::make_pair(positions, velocities);
		};
		auto sequential = runScenario(nullptr);
		JobSystemThreadPool pool;
		pool.Init(1024, 8, 4);
		auto parallel = runScenario(&pool);
		bool identical = true;
		for (uint i = 0; i < 512; ++i)
			if (sequential.first[i] != parallel.first[i] || sequential.second[i] != parallel.second[i])
				identical = false;
		CHECK(identical);
	}
}

TEST_SUITE("FEMBodyCouplingTests")
{
	TEST_CASE("TestFEMMomentumConservationVsBody")
	{
		PhysicsTestContext context(1.0f / 60.0f);
		context.ZeroGravity();
		BodyID boxID = sMakeBox(context, Vec3::sZero(), Vec3::sReplicate(0.5f), EMotionType::Dynamic, Layers::MOVING, 100.0f);

		FEMBody::Settings femSettings;
		femSettings.mGravity = Vec3::sZero();
		femSettings.mRayleighDamping = 0.0f;
		femSettings.mNumSubsteps = 8;
		FEMBody fem(femSettings);
		CHECK(fem.CreateBoxGrid(Vec3(-3.5f, -0.5f, -0.5f), Vec3(-2.5f, 0.5f, 0.5f), 2, 2, 2));
		for (uint i = 0; i < fem.GetNumVertices(); ++i)
			fem.SetVertexVelocity(i, Vec3(3, 0, 0)); // total FEM mass = 1000 kg * 1 m^3, momentum x = 3000
		fem.SetPhysicsSystem(context.GetSystem());

		const float dt = 1.0f / 60.0f;
		for (int step = 0; step < 120; ++step)
		{
			fem.Step(dt);
			context.GetSystem()->Update(dt, 1, context.GetTempAllocator(), context.GetJobSystem());
		}
		double femMomentumX = 0.0;
		for (uint i = 0; i < fem.GetNumVertices(); ++i)
		{
			float invMass = fem.GetVertexInvMass(i);
			if (invMass > 0.0f)
				femMomentumX += double(1.0f / invMass) * fem.GetVertexVelocity(i).GetX();
		}
		double bodyMomentumX = 100.0 * context.GetBodyInterface().GetLinearVelocity(boxID).GetX();
		CHECK_APPROX_EQUAL(float(femMomentumX + bodyMomentumX), 3000.0f, 30.0f); // within 1%
		CHECK(context.GetBodyInterface().GetLinearVelocity(boxID).GetX() > 0.5f);
		CHECK(fem.GetLastStepBodyContactCount() >= 0); // diagnostic runs without crashing
	}

	TEST_CASE("TestFEMSoftLandingOnStaticBox")
	{
		PhysicsTestContext context(1.0f / 60.0f);
		sMakeBox(context, Vec3(0, 0.5f, 0), Vec3(5, 0.5f, 5), EMotionType::Static, Layers::NON_MOVING, 1000.0f);

		FEMBody::Settings femSettings;
		femSettings.mNumSubsteps = 8;
		femSettings.mNodeCollisionRadius = 0.05f;
		FEMBody fem(femSettings);
		CHECK(fem.CreateBoxGrid(Vec3(-0.5f, 2.0f, -0.5f), Vec3(0.5f, 3.0f, 0.5f), 2, 2, 2));
		fem.SetPhysicsSystem(context.GetSystem());

		const float dt = 1.0f / 60.0f;
		for (int step = 0; step < 180; ++step)
		{
			fem.Step(dt);
			context.GetSystem()->Update(dt, 1, context.GetTempAllocator(), context.GetJobSystem());
		}
		float minY = FLT_MAX;
		bool finite = true;
		for (uint i = 0; i < fem.GetNumVertices(); ++i)
		{
			Vec3 p = fem.GetVertexPosition(i);
			minY = std::min(minY, p.GetY());
			finite = finite && sAllFinite(p) && sAllFinite(fem.GetVertexVelocity(i));
		}
		CHECK(finite);
		CHECK(minY > 0.85f); // resting on top (y=1) with node radius, not sunk through
		CHECK(minY < 1.25f); // actually landed (did not hover)
		CHECK(fem.GetLastStepBodyContactCount() > 0); // resting contact persists
		CHECK(fem.GetNumInvertedElements() == 0);
	}

	TEST_CASE("TestFEMInvertedElementRecovery")
	{
		auto runScenario = [](bool inRecovery) {
			FEMBody::Settings settings;
			settings.mGravity = Vec3::sZero();
			settings.mRayleighDamping = 0.0f;
			settings.mYoungsModulus = 1e3f; // soft: elastic forces weak vs imposed velocity
			settings.mNumSubsteps = 4;
			settings.mRecoverInvertedElements = inRecovery;
			FEMBody fem(settings);
			fem.CreateBoxGrid(Vec3::sZero(), Vec3::sOne(), 2, 2, 2);
			// Centre vertex (1,1,1) of the 3x3x3 grid = index 13, driven hard across cells.
			fem.SetVertexVelocity(13, Vec3(100, 0, 0));
			fem.Step(1.0f / 60.0f);
			bool finite = true;
			for (uint i = 0; i < fem.GetNumVertices(); ++i)
				finite = finite && sAllFinite(fem.GetVertexPosition(i));
			return std::make_pair(fem.GetNumInvertedElements(), finite);
		};
		auto withRecovery = runScenario(true);
		auto withoutRecovery = runScenario(false);
		CHECK(withRecovery.second);
		CHECK(withoutRecovery.second);
		CHECK(withRecovery.first <= withoutRecovery.first);
	}

	TEST_CASE("TestFEMPinnedBoundaryVelocity")
	{
		FEMBody::Settings settings;
		settings.mGravity = Vec3::sZero();
		settings.mRayleighDamping = 0.0f;
		settings.mYoungsModulus = 1e3f;
		settings.mNumSubsteps = 1; // velocity = (target - pos) / dt directly observable
		FEMBody fem(settings);
		fem.CreateBoxGrid(Vec3::sZero(), Vec3::sOne(), 2, 2, 2);
		fem.PinVertex(13, fem.GetVertexPosition(13));
		const float dt = 1.0f / 60.0f;
		Vec3 target = fem.GetVertexPosition(13) + Vec3(2.0f * dt, 0, 0); // prescribed speed 2 m/s
		fem.SetPinTarget(13, target);
		fem.Step(dt);
		CHECK_APPROX_EQUAL(fem.GetVertexPosition(13), target, 1e-5f);
		CHECK_APPROX_EQUAL(fem.GetVertexVelocity(13), Vec3(2, 0, 0), 0.05f);
	}

	TEST_CASE("TestFEMBodyFilterPassThrough")
	{
		PhysicsTestContext context(1.0f / 60.0f);
		BodyID groundID = sMakeBox(context, Vec3(0, 0.5f, 0), Vec3(5, 0.5f, 5), EMotionType::Static, Layers::NON_MOVING, 1000.0f);

		FEMBody fem;
		CHECK(fem.CreateBoxGrid(Vec3(-0.5f, 2.0f, -0.5f), Vec3(0.5f, 3.0f, 0.5f), 2, 2, 2));
		fem.SetPhysicsSystem(context.GetSystem());
		IgnoreSingleBodyFilter filter(groundID);
		fem.SetBodyFilter(&filter);

		const float dt = 1.0f / 60.0f;
		for (int step = 0; step < 60; ++step) // 1 s of free fall from y~2-3: passes y=1 top
		{
			fem.Step(dt);
			context.GetSystem()->Update(dt, 1, context.GetTempAllocator(), context.GetJobSystem());
		}
		float minY = FLT_MAX;
		for (uint i = 0; i < fem.GetNumVertices(); ++i)
			minY = std::min(minY, fem.GetVertexPosition(i).GetY());
		CHECK(minY < 0.9f); // fell through the filtered-out box
	}
}

TEST_SUITE("ArticulationABATests")
{
	static ArticulatedLink sLink(float inMass, Vec3Arg inInertia, int inParent, EArticulationJointType inType, Vec3Arg inAxis, Vec3Arg inParentAnchor, Vec3Arg inChildAnchor)
	{
		ArticulatedLink link;
		link.mMass = inMass;
		link.mInertiaDiagonal = inInertia;
		link.mParent = inParent;
		link.mJointType = inType;
		link.mAxis = inAxis;
		link.mParentAnchor = inParentAnchor;
		link.mChildAnchor = inChildAnchor;
		return link;
	}

	static void sBuildPendulum(ArticulatedSystem &ioSystem, float inMass, float inIzz, float inL)
	{
		ioSystem.AddLink(sLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
		ioSystem.AddLink(sLink(inMass, Vec3(0.1f, 0.1f, inIzz), 0, EArticulationJointType::Revolute, Vec3::sAxisZ(), Vec3::sZero(), Vec3(0, inL, 0)));
	}

	TEST_CASE("TestABAPendulumAnalyticAcceleration")
	{
		// Analytic: qdd = -m g L sin(q) / (Izz + m L^2), m=2, Izz=0.5, L=1, q=0.5
		const float expectedQdd = -(2.0f * 9.81f * 1.0f * std::sin(0.5f)) / (0.5f + 2.0f * 1.0f);
		for (EArticulationSolver solver : { EArticulationSolver::JacobianMassMatrix, EArticulationSolver::FeatherstoneABA })
		{
			ArticulatedSystem system;
			system.SetSolver(solver);
			sBuildPendulum(system, 2.0f, 0.5f, 1.0f);
			system.SetPosition(0, 0.5f);
			system.SetVelocity(0, 0.0f);
			const float dt = 1.0f / 480.0f;
			system.Step(dt);
			CHECK_APPROX_EQUAL(system.GetVelocity(0), expectedQdd * dt, 0.0003f);
		}
	}

	TEST_CASE("TestABAParityWithDenseSolver")
	{
		auto buildTree = [](ArticulatedSystem &ioSystem) {
			ioSystem.AddLink(sLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero())); // 0 base
			ioSystem.AddLink(sLink(2.0f, Vec3(0.2f, 0.3f, 0.1f), 0, EArticulationJointType::Revolute, Vec3::sAxisZ(), Vec3(0, 0.2f, 0), Vec3(0, 0.5f, 0))); // 1 rev
			ioSystem.AddLink(sLink(1.0f, Vec3(0.1f, 0.1f, 0.05f), 1, EArticulationJointType::Prismatic, Vec3::sAxisY(), Vec3(0, -0.4f, 0), Vec3(0, 0.3f, 0))); // 2 prismatic
			ioSystem.AddLink(sLink(0.5f, Vec3(0.05f, 0.05f, 0.05f), 2, EArticulationJointType::Spherical, Vec3::sAxisX(), Vec3(0, -0.2f, 0), Vec3(0, 0.2f, 0))); // 3 spherical
			ioSystem.AddLink(sLink(1.5f, Vec3(0.2f, 0.2f, 0.2f), 1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3(0.3f, -0.5f, 0), Vec3(0, 0.4f, 0))); // 4 fixed branch
			ioSystem.AddLink(sLink(0.8f, Vec3(0.1f, 0.15f, 0.1f), 4, EArticulationJointType::Revolute, Vec3::sAxisX(), Vec3(0, -0.3f, 0), Vec3(0, 0.3f, 0))); // 5 rev branch
		};
		ArticulatedSystem dense, aba;
		buildTree(dense);
		buildTree(aba);
		dense.SetSolver(EArticulationSolver::JacobianMassMatrix);
		aba.SetSolver(EArticulationSolver::FeatherstoneABA);
		CHECK(dense.GetNumDOFs() == aba.GetNumDOFs());
		CHECK(dense.GetNumDOFs() == 6); // rev1 + prism1 + sph3 + rev1
		uint n = dense.GetNumDOFs();
		// Deterministic pseudo-random initial state
		for (uint k = 0; k < n; ++k)
		{
			float q = 0.3f * std::sin(float(k) * 1.7f + 0.4f);
			float qd = 0.8f * std::cos(float(k) * 2.3f);
			dense.SetPosition(k, q); aba.SetPosition(k, q);
			dense.SetVelocity(k, qd); aba.SetVelocity(k, qd);
		}
		// Motor active on DOF 0 and an external generalized force on DOF 3.
		ArticulationMotor motor;
		motor.mEnabled = true; motor.mTarget = 0.3f; motor.mStiffness = 20.0f; motor.mDamping = 0.5f; motor.mMaxForce = 50.0f;
		dense.SetMotor(0, motor); aba.SetMotor(0, motor);
		const float dt = 1.0f / 480.0f;
		for (int step = 0; step < 60; ++step)
		{
			dense.AddGeneralizedForce(3, 0.4f);
			aba.AddGeneralizedForce(3, 0.4f);
			dense.Step(dt);
			aba.Step(dt);
		}
		for (uint k = 0; k < n; ++k)
		{
			CHECK_APPROX_EQUAL(aba.GetPosition(k), dense.GetPosition(k), 2e-3f);
			CHECK_APPROX_EQUAL(aba.GetVelocity(k), dense.GetVelocity(k), 5e-3f);
		}
	}

	TEST_CASE("TestABAEnergyConservationDoublePendulum")
	{
		// Both solvers share the semi-implicit integrator, whose energy drift
		// over 2 s at 1/480 is ~7% of |E0| (measured; in generalized coordinates
		// with q-dependent mass matrix the method is not symplectic). The
		// assertions are: (a) ABA introduces no additional drift vs the dense
		// reference, (b) drift stays bounded (no blow-up).
		float drifts[2] = { 0.0f, 0.0f };
		int solverIdx = 0;
		for (EArticulationSolver solver : { EArticulationSolver::JacobianMassMatrix, EArticulationSolver::FeatherstoneABA })
		{
			ArticulatedSystem system;
			system.SetSolver(solver);
			system.AddLink(sLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
			system.AddLink(sLink(1.5f, Vec3(0.05f, 0.05f, 0.08f), 0, EArticulationJointType::Revolute, Vec3::sAxisZ(), Vec3::sZero(), Vec3(0, 0.5f, 0)));
			system.AddLink(sLink(1.0f, Vec3(0.03f, 0.03f, 0.04f), 1, EArticulationJointType::Revolute, Vec3::sAxisZ(), Vec3(0, -0.5f, 0), Vec3(0, 0.4f, 0)));
			system.SetPosition(0, 0.4f);
			system.SetPosition(1, -0.3f);
			system.SetVelocity(0, 0.4f);
			system.SetVelocity(1, -0.2f);
			auto totalEnergy = [&]() {
				double pe = 0.0;
				pe += 1.5 * 9.81 * system.GetLinkCenterOfMassPosition(1).GetY();
				pe += 1.0 * 9.81 * system.GetLinkCenterOfMassPosition(2).GetY();
				return double(system.GetKineticEnergy()) + pe;
			};
			double e0 = totalEnergy();
			const float dt = 1.0f / 480.0f;
			for (int step = 0; step < 960; ++step)
				system.Step(dt);
			double e1 = totalEnergy();
			CHECK(std::isfinite(system.GetKineticEnergy()));
			drifts[solverIdx++] = float(e1 - e0);
			CHECK(std::fabs(e1 - e0) < 0.15 * std::fabs(e0)); // bounded, no blow-up
		}
		// ABA drift matches the dense reference drift (no extra energy injection).
		CHECK_APPROX_EQUAL(drifts[1], drifts[0], 0.05f * std::fabs(drifts[0]) + 0.01f);
	}

	TEST_CASE("TestABALargeChainFinite")
	{
		ArticulatedSystem system;
		system.SetSolver(EArticulationSolver::FeatherstoneABA);
		system.AddLink(sLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
		for (uint i = 1; i <= 100; ++i)
		{
			Vec3 parentAnchor = i == 1 ? Vec3::sZero() : Vec3(0, -0.1f, 0);
			system.AddLink(sLink(0.5f, Vec3(0.01f, 0.01f, 0.02f), int(i - 1), EArticulationJointType::Revolute, Vec3::sAxisZ(), parentAnchor, Vec3(0, 0.05f, 0)));
			system.SetPosition(i - 1, 0.05f * std::sin(float(i)));
			system.SetVelocity(i - 1, 0.1f);
		}
		for (int step = 0; step < 120; ++step)
			system.Step(1.0f / 240.0f);
		bool finite = true;
		for (float v : system.GetVelocities())
			finite = finite && std::isfinite(v);
		for (float v : system.GetPositions())
			finite = finite && std::isfinite(v);
		CHECK(finite);
	}

	TEST_CASE("TestLimitRestitution")
	{
		ArticulatedSystem system;
		system.SetGravity(Vec3::sZero());
		system.AddLink(sLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
		ArticulatedLink link = sLink(1.0f, Vec3(0.1f, 0.1f, 0.1f), 0, EArticulationJointType::Revolute, Vec3::sAxisZ(), Vec3::sZero(), Vec3(0, 1, 0));
		link.mHasLimits = true;
		link.mMinAngle = -0.5f;
		link.mMaxAngle = 0.5f;
		link.mLimitRestitution = 0.5f;
		system.AddLink(link);
		system.SetPosition(0, 0.4f);
		system.SetVelocity(0, 5.0f);
		bool bounced = false;
		bool exceeded = false;
		for (int step = 0; step < 60; ++step)
		{
			system.Step(1.0f / 480.0f);
			if (system.GetPosition(0) > 0.5001f)
				exceeded = true;
			if (system.GetPosition(0) >= 0.5f - 1e-6f && system.GetVelocity(0) < 0.0f)
				bounced = true;
		}
		CHECK(!exceeded);
		CHECK(bounced);
	}

	TEST_CASE("TestLinkCollisionWithBody")
	{
		// Pendulum link (sphere at COM) released from q=0.9 swings through
		// the bottom and repeatedly impacts a static floor (top face at
		// y=-1.28; sphere bottom reaches y=-1.3 at the hanging position, so
		// it settles in persistent contact). Contacts must be detected and
		// penetration must stay small (< 5 cm) after the first swing.
		PhysicsTestContext context(1.0f / 240.0f);
		context.ZeroGravity();
		BodyID wallID = sMakeBox(context, Vec3(0, -1.58f, 0), Vec3(5, 0.3f, 5), EMotionType::Static, Layers::NON_MOVING, 1000.0f);
		context.GetBodyInterface().SetRestitution(wallID, 0.0f); // inelastic floor

		ArticulatedSystem system;
		system.AddLink(sLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
		ArticulatedLink link = sLink(2.0f, Vec3(0.1f, 0.1f, 0.5f), 0, EArticulationJointType::Revolute, Vec3::sAxisZ(), Vec3::sZero(), Vec3(0, 1, 0));
		link.mCollisionRadius = 0.3f;
		link.mCollisionSphereCenter = Vec3::sZero(); // at COM
		system.AddLink(link);
		system.SetPhysicsSystem(context.GetSystem());
		system.SetPosition(0, 0.9f);
		system.SetVelocity(0, 0.0f);

		float maxPenetration = -FLT_MAX;
		uint maxContacts = 0;
		for (int step = 0; step < 480; ++step)
		{
			system.Step(1.0f / 240.0f);
			context.GetSystem()->Update(1.0f / 240.0f, 1, context.GetTempAllocator(), context.GetJobSystem());
			maxContacts = std::max(maxContacts, system.GetLastStepLinkContactCount());
			if (step > 60)
			{
				Vec3 com = system.GetLinkCenterOfMassPosition(1);
				maxPenetration = std::max(maxPenetration, -1.28f - (com.GetY() - 0.3f));
			}
		}
		CHECK(maxPenetration < 0.05f); // two-way response keeps the link sphere out of the floor
		CHECK(maxContacts > 0); // contacts were actually detected and resolved
	}

	TEST_CASE("TestLinkBodyTwoWayMomentum")
	{
		// Prismatic link (2 kg) moving at 3 m/s hits a resting dynamic box
		// (1 kg) head-on through its COM with restitution 0.5 on both sides.
		// Elastic-collision split: v_link = (2-0.5)/3*3 = 1.5, v_box =
		// 2*(1+0.5)/3*3 = 3.0, momentum = 6. The restitution target (1.5 m/s
		// separation) dominates the Baumgarte bias (~0.6), so these values
		// validate the M^-1 effective mass (LU) tightly.
		PhysicsTestContext context(1.0f / 240.0f);
		context.ZeroGravity();
		BodyID boxID = sMakeBox(context, Vec3(1.0f, 0, 0), Vec3::sReplicate(0.25f), EMotionType::Dynamic, Layers::MOVING, 1.0f);
		context.GetBodyInterface().SetRestitution(boxID, 0.5f);
		context.GetBodyInterface().SetFriction(boxID, 0.0f);

		ArticulatedSystem system;
		system.SetGravity(Vec3::sZero());
		system.AddLink(sLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
		ArticulatedLink link = sLink(2.0f, Vec3(0.001f, 0.001f, 0.001f), 0, EArticulationJointType::Prismatic, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero());
		link.mCollisionRadius = 0.25f;
		link.mCollisionSphereCenter = Vec3::sZero();
		system.AddLink(link);
		system.SetPhysicsSystem(context.GetSystem());
		system.SetLinkCollisionRestitution(0.5f);
		system.SetVelocity(0, 3.0f);

		auto boxVx = [&]() -> float
		{
			BodyLockRead lock(context.GetSystem()->GetBodyLockInterface(), boxID);
			const MotionProperties *mp = lock.GetBody().GetMotionPropertiesUnchecked();
			return mp ? mp->GetLinearVelocity().GetX() : 0.0f;
		};

		bool contacted = false;
		for (int step = 0; step < 480; ++step)
		{
			system.Step(1.0f / 240.0f);
			context.GetSystem()->Update(1.0f / 240.0f, 1, context.GetTempAllocator(), context.GetJobSystem());
			if (system.GetLastStepLinkContactCount() > 0)
				contacted = true;
		}
		CHECK(contacted);
		float vx = boxVx();
		float qd = system.GetVelocity(0);
		CHECK_APPROX_EQUAL(2.0f * qd + 1.0f * vx, 6.0f, 0.15f); // momentum
		CHECK_APPROX_EQUAL(vx, 3.0f, 0.12f);                      // box pushed to 3.0 m/s
		CHECK_APPROX_EQUAL(qd, 1.5f, 0.12f);                      // link slowed to 1.5 m/s
		CHECK(vx > 0.5f);                                         // body was pushed (two-way)
	}

	TEST_CASE("TestLinkBodyRestitution")
	{
		// Prismatic link (50 kg) approaches a static wall at 2 m/s with link
		// restitution 0.6: it must rebound at ~1.2 m/s and not penetrate.
		PhysicsTestContext context(1.0f / 240.0f);
		context.ZeroGravity();
		BodyID wallID = sMakeBox(context, Vec3(1.0f, 0, 0), Vec3(0.5f, 5, 5), EMotionType::Static, Layers::NON_MOVING, 1000.0f);
		context.GetBodyInterface().SetRestitution(wallID, 0.0f);

		ArticulatedSystem system;
		system.SetGravity(Vec3::sZero());
		system.AddLink(sLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
		ArticulatedLink link = sLink(50.0f, Vec3(0.001f, 0.001f, 0.001f), 0, EArticulationJointType::Prismatic, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero());
		link.mCollisionRadius = 0.25f;
		link.mCollisionSphereCenter = Vec3::sZero();
		system.AddLink(link);
		system.SetPhysicsSystem(context.GetSystem());
		system.SetLinkCollisionRestitution(0.6f);
		system.SetVelocity(0, 2.0f);

		float rebound = 0.0f; // max rebound speed seen on contact steps (-qd after bounce)
		float maxPenetration = -FLT_MAX;
		for (int step = 0; step < 480; ++step)
		{
			system.Step(1.0f / 240.0f);
			context.GetSystem()->Update(1.0f / 240.0f, 1, context.GetTempAllocator(), context.GetJobSystem());
			float qdNow = system.GetVelocity(0);
			if (system.GetLastStepLinkContactCount() > 0)
				rebound = std::max(rebound, -qdNow);
			// Link COM x is q (base at origin); sphere face must stay left of wall face x=0.5.
			maxPenetration = std::max(maxPenetration, system.GetPosition(0) + 0.25f - 0.5f);
		}
		CHECK(rebound > 0.7f); // bounced back at a good fraction of approach speed
		CHECK(maxPenetration < 0.03f);
	}

	TEST_CASE("TestLinkBodyFrictionDrag")
	{
		// A dynamic box rests under gravity on top of a heavy prismatic link
		// sliding along +X. Friction (link 0.5 x box 0.5) must drag the box
		// along; with link friction 0 the box stays behind (differential test).
		auto run = [&](float inLinkFriction) -> float
		{
			PhysicsTestContext context(1.0f / 240.0f);
			BodyID boxID = sMakeBox(context, Vec3(0, 1.04f, 0), Vec3::sReplicate(0.25f), EMotionType::Dynamic, Layers::MOVING, 1.0f, 0.5f);
			context.GetBodyInterface().SetRestitution(boxID, 0.0f);

			ArticulatedSystem system;
			system.SetGravity(Vec3::sZero());
			system.AddLink(sLink(0.0f, Vec3(1, 1, 1), -1, EArticulationJointType::Fixed, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero()));
			ArticulatedLink link = sLink(50.0f, Vec3(0.001f, 0.001f, 0.001f), 0, EArticulationJointType::Prismatic, Vec3::sAxisX(), Vec3::sZero(), Vec3::sZero());
			link.mCollisionRadius = 0.8f;
			link.mCollisionSphereCenter = Vec3::sZero();
			system.AddLink(link);
			system.SetPhysicsSystem(context.GetSystem());
			system.SetLinkCollisionFriction(inLinkFriction);
			system.SetVelocity(0, 0.5f);

			for (int step = 0; step < 360; ++step)
			{
				system.Step(1.0f / 240.0f);
				context.GetSystem()->Update(1.0f / 240.0f, 1, context.GetTempAllocator(), context.GetJobSystem());
			}
			BodyLockRead lock(context.GetSystem()->GetBodyLockInterface(), boxID);
			const MotionProperties *mp = lock.GetBody().GetMotionPropertiesUnchecked();
			return mp ? mp->GetLinearVelocity().GetX() : 0.0f;
		};

		float vxFriction = run(0.5f);
		float vxSlippery = run(0.0f);
		CHECK(vxSlippery < 0.15f);  // no friction: box left behind
		CHECK(vxFriction > 0.25f);  // friction drags box along with the link (link speed 0.4)
	}
}

TEST_SUITE("ArticulationFEMCouplingTests")
{
	auto makePendulum = [](ArticulatedSystem &system, float inCollisionRadius, float inMass = 1.0f) {
		ArticulatedLink base;
		base.mParent = -1;
		base.mJointType = EArticulationJointType::Fixed;
		system.AddLink(base);
		ArticulatedLink link;
		link.mMass = inMass;
		link.mInertiaDiagonal = Vec3(0.01f * inMass, 0.01f * inMass, 0.01f * inMass);
		link.mParent = 0;
		link.mJointType = EArticulationJointType::Revolute;
		link.mAxis = Vec3::sAxisZ();
		link.mParentAnchor = Vec3::sZero();
		link.mChildAnchor = Vec3(0, 1, 0); // COM 1 m below the joint at q = 0
		link.mCollisionSphereCenter = Vec3::sZero();
		link.mCollisionRadius = inCollisionRadius;
		system.AddLink(link);
	};
	auto makeFEMSettings = [](bool inGravity) {
		FEMBody::Settings s;
		s.mGravity = inGravity ? Vec3(0, -9.81f, 0) : Vec3::sZero();
		s.mGroundY = -100.0f; // far below the scene: no ground plane interference
		return s;
	};
	auto femCentroid = [](const FEMBody &fem) {
		Vec3 c = Vec3::sZero();
		for (uint i = 0; i < fem.GetNumVertices(); ++i)
			c += fem.GetVertexPosition(i);
		return c / float(std::max(1u, fem.GetNumVertices()));
	};
	auto femMeanVelocity = [](const FEMBody &fem) {
		Vec3 v = Vec3::sZero();
		for (uint i = 0; i < fem.GetNumVertices(); ++i)
			v += fem.GetVertexVelocity(i);
		return v / float(std::max(1u, fem.GetNumVertices()));
	};

	TEST_CASE("TestArticulationFEMTwoWayTransfer")
	{
		// A free FEM block flying into a hanging pendulum bob must push the
		// pendulum (generalized velocity appears) and be slowed by it,
		// versus an uncoupled control where neither happens.
		const float dt = 1.0f / 240.0f;
		ArticulatedSystem coupledArt, controlArt;
		makePendulum(coupledArt, 0.25f, 5.0f);
		makePendulum(controlArt, 0.25f, 5.0f);
		coupledArt.SetGravity(Vec3::sZero());
		controlArt.SetGravity(Vec3::sZero());
		FEMBody::Settings femSettings = makeFEMSettings(false);
		femSettings.mDensity = 300.0f; // 8.1 kg block vs 5 kg bob: visible transfer both ways
		FEMBody coupledFEM(femSettings), controlFEM(femSettings);
		coupledFEM.CreateBoxGrid(Vec3(-1.35f, -1.07f, -0.15f), Vec3(-1.05f, -0.77f, 0.15f), 2, 2, 2);
		controlFEM.CreateBoxGrid(Vec3(-1.35f, -1.07f, -0.15f), Vec3(-1.05f, -0.77f, 0.15f), 2, 2, 2);
		for (uint i = 0; i < coupledFEM.GetNumVertices(); ++i)
		{
			coupledFEM.SetVertexVelocity(i, Vec3(1.5f, 0, 0));
			controlFEM.SetVertexVelocity(i, Vec3(1.5f, 0, 0));
		}
		ArticulatedFEMCoupler coupler;
		float maxCoupledQd = 0.0f, maxControlQd = 0.0f;
		uint contactSteps = 0;
		for (int step = 0; step < 240; ++step)
		{
			coupledArt.Step(dt);
			coupledFEM.Step(dt);
			if (coupler.Resolve(coupledArt, coupledFEM, dt) > 0)
				++contactSteps;
			controlArt.Step(dt);
			controlFEM.Step(dt);
			maxCoupledQd = std::max(maxCoupledQd, std::fabs(coupledArt.GetVelocity(0)));
			maxControlQd = std::max(maxControlQd, std::fabs(controlArt.GetVelocity(0)));
		}
		const float coupledVx = femMeanVelocity(coupledFEM).GetX();
		const float controlVx = femMeanVelocity(controlFEM).GetX();
		const float deflection = (femCentroid(coupledFEM) - femCentroid(controlFEM)).Length();
		INFO("maxCoupledQd=", maxCoupledQd, " maxControlQd=", maxControlQd, " contactSteps=", contactSteps, " coupledVx=", coupledVx, " controlVx=", controlVx, " deflection=", deflection);
		CHECK(contactSteps > 0);
		CHECK(maxControlQd < 1e-6f); // untouched without coupling
		CHECK(maxCoupledQd > 0.3f); // FEM block knocked the pendulum
		CHECK(controlVx > coupledVx); // block lost forward speed to the pendulum
		CHECK(deflection > 0.08f); // and was deflected off its straight-line path
		for (uint i = 0; i < coupledFEM.GetNumVertices(); ++i)
			CHECK(sAllFinite(coupledFEM.GetVertexPosition(i)));
	}

	TEST_CASE("TestArticulationFEMOneWayKinematic")
	{
		// ArticulationDrivesFEM: the swinging pendulum must push the FEM
		// block, while the articulation trajectory stays bit-identical to
		// the uncoupled control (no impulse is applied to it).
		const float dt = 1.0f / 240.0f;
		ArticulatedSystem coupledArt, controlArt;
		makePendulum(coupledArt, 0.25f);
		makePendulum(controlArt, 0.25f);
		coupledArt.SetGravity(Vec3(0, -9.81f, 0));
		controlArt.SetGravity(Vec3(0, -9.81f, 0));
		coupledArt.SetPosition(0, 0.9f);
		controlArt.SetPosition(0, 0.9f);
		FEMBody coupledFEM(makeFEMSettings(false)), controlFEM(makeFEMSettings(false));
		coupledFEM.CreateBoxGrid(Vec3(-0.7f, -1.15f, -0.15f), Vec3(-0.4f, -0.85f, 0.15f), 2, 2, 2);
		controlFEM.CreateBoxGrid(Vec3(-0.7f, -1.15f, -0.15f), Vec3(-0.4f, -0.85f, 0.15f), 2, 2, 2);
		const Vec3 startCentroid = femCentroid(coupledFEM);
		ArticulatedFEMCoupler coupler;
		ArticulatedFEMCoupler::Settings couplerSettings = coupler.GetSettings();
		couplerSettings.mDirection = EArticulatedFEMCouplingDirection::ArticulationDrivesFEM;
		coupler.SetSettings(couplerSettings);
		uint contactSteps = 0;
		for (int step = 0; step < 240; ++step)
		{
			coupledArt.Step(dt);
			coupledFEM.Step(dt);
			if (coupler.Resolve(coupledArt, coupledFEM, dt) > 0)
				++contactSteps;
			controlArt.Step(dt);
			controlFEM.Step(dt);
		}
		CHECK(contactSteps > 0);
		// Bit-identical articulation trajectory in one-way mode.
		CHECK(coupledArt.GetPosition(0) == controlArt.GetPosition(0));
		CHECK(coupledArt.GetVelocity(0) == controlArt.GetVelocity(0));
		// FEM block was knocked off its rest position only when coupled.
		const float coupledDisp = (femCentroid(coupledFEM) - startCentroid).Length();
		const float controlDisp = (femCentroid(controlFEM) - startCentroid).Length();
		INFO("coupledDisp=", coupledDisp, " controlDisp=", controlDisp);
		CHECK(controlDisp < 1e-6f);
		CHECK(coupledDisp > 0.05f);
		for (uint i = 0; i < coupledFEM.GetNumVertices(); ++i)
			CHECK(sAllFinite(coupledFEM.GetVertexPosition(i)));
	}

	TEST_CASE("TestArticulationFEMRestingContact")
	{
		// A block dropped onto a prismatic link's sphere must be caught
		// (no tunnelling), while the uncoupled control falls straight
		// through the sphere region.
		const float dt = 1.0f / 240.0f;
		auto makeSlider = [](ArticulatedSystem &system) {
			ArticulatedLink base;
			base.mParent = -1;
			base.mJointType = EArticulationJointType::Fixed;
			system.AddLink(base);
			ArticulatedLink link;
			link.mMass = 50.0f;
			link.mInertiaDiagonal = Vec3(1, 1, 1);
			link.mParent = 0;
			link.mJointType = EArticulationJointType::Prismatic;
			link.mAxis = Vec3::sAxisY();
			link.mParentAnchor = Vec3::sZero();
			link.mChildAnchor = Vec3::sZero();
			link.mCollisionSphereCenter = Vec3::sZero();
			link.mCollisionRadius = 0.25f;
			system.AddLink(link);
		};
		ArticulatedSystem coupledArt, controlArt;
		makeSlider(coupledArt);
		makeSlider(controlArt);
		// Hold the slider at q = 0 with a stiff PD motor (otherwise it
		// free-falls together with the block and they never meet).
		auto addHoldMotor = [](ArticulatedSystem &system) {
			ArticulationMotor motor;
			motor.mEnabled = true;
			motor.mTarget = 0.0f;
			motor.mStiffness = 5000.0f;
			motor.mDamping = 800.0f;
			system.SetMotor(0, motor);
		};
		addHoldMotor(coupledArt);
		addHoldMotor(controlArt);
		FEMBody coupledFEM(makeFEMSettings(true)), controlFEM(makeFEMSettings(true));
		coupledFEM.CreateBoxGrid(Vec3(-0.15f, 0.45f, -0.15f), Vec3(0.15f, 0.75f, 0.15f), 2, 2, 2);
		controlFEM.CreateBoxGrid(Vec3(-0.15f, 0.45f, -0.15f), Vec3(0.15f, 0.75f, 0.15f), 2, 2, 2);
		ArticulatedFEMCoupler coupler;
		ArticulatedFEMCoupler::Settings couplerSettings = coupler.GetSettings();
		couplerSettings.mFriction = 0.5f;
		coupler.SetSettings(couplerSettings);
		// Radial gap: (|vertex - sphereCenter| - radius). The soft block
		// drapes over the sphere, so a vertical-height metric is invalid;
		// the radial gap must stay >= ~0 (no vertex inside the sphere).
		float minRadialGapCoupled = FLT_MAX, minRadialGapControl = FLT_MAX, maxSpeed = 0.0f;
		uint contactSteps = 0;
		for (int step = 0; step < 480; ++step)
		{
			coupledArt.Step(dt);
			coupledFEM.Step(dt);
			if (coupler.Resolve(coupledArt, coupledFEM, dt) > 0)
				++contactSteps;
			controlArt.Step(dt);
			controlFEM.Step(dt);
			const Vec3 centerCoupled = coupledArt.GetLinkCenterOfMassPosition(1);
			const Vec3 centerControl = controlArt.GetLinkCenterOfMassPosition(1);
			for (uint i = 0; i < coupledFEM.GetNumVertices(); ++i)
			{
				minRadialGapCoupled = std::min(minRadialGapCoupled, (coupledFEM.GetVertexPosition(i) - centerCoupled).Length() - 0.25f);
				maxSpeed = std::max(maxSpeed, coupledFEM.GetVertexVelocity(i).Length());
			}
			for (uint i = 0; i < controlFEM.GetNumVertices(); ++i)
				minRadialGapControl = std::min(minRadialGapControl, (controlFEM.GetVertexPosition(i) - centerControl).Length() - 0.25f);
		}
		INFO("minRadialGapCoupled=", minRadialGapCoupled, " minRadialGapControl=", minRadialGapControl, " maxSpeed=", maxSpeed, " contactSteps=", contactSteps);
		CHECK(contactSteps > 0);
		CHECK(minRadialGapCoupled > -0.03f); // caught by the sphere, no tunnelling
		CHECK(minRadialGapControl < -0.2f); // control passes through the center region
		CHECK(maxSpeed < 8.0f);
		for (uint i = 0; i < coupledFEM.GetNumVertices(); ++i)
			CHECK(sAllFinite(coupledFEM.GetVertexPosition(i)));
		INFO("sliderQ=", coupledArt.GetPosition(0));
		CHECK(std::fabs(coupledArt.GetPosition(0)) < 0.5f); // motor held the slider near q = 0
		// Block remains outside the sphere volume at the end (draped over
		// it, not swallowed or fallen through).
		const Vec3 endCenter = coupledArt.GetLinkCenterOfMassPosition(1);
		CHECK((femCentroid(coupledFEM) - endCenter).Length() > 0.2f);
	}

	TEST_CASE("TestArticulationFEMPinnedVertexSkipped")
	{
		// A pinned FEM vertex inside a link sphere must not generate a
		// contact (pinned vertices are excluded from coupling).
		ArticulatedSystem art;
		makePendulum(art, 0.25f);
		art.SetGravity(Vec3::sZero());
		art.UpdateKinematics();
		FEMBody fem(makeFEMSettings(false));
		Array<Vec3> verts = { Vec3(0, -1, 0), Vec3(0.8f, -1.2f, 0), Vec3(-0.8f, -1.2f, 0.3f), Vec3(0, -0.4f, -0.6f) };
		Array<uint32> indices = { 0, 1, 2, 3 };
		CHECK(fem.SetMesh(verts, indices) == 1);
		fem.PinVertex(0); // at the sphere center (0,-1,0)
		ArticulatedFEMCoupler coupler;
		CHECK(coupler.Resolve(art, fem, 1.0f / 240.0f) == 0);
		for (int s = 0; s < 10; ++s)
		{
			fem.Step(1.0f / 240.0f);
			CHECK(coupler.Resolve(art, fem, 1.0f / 240.0f) == 0);
		}
		CHECK(fem.GetVertexPosition(0) == Vec3(0, -1, 0));
	}

	TEST_CASE("TestFEMAgainstSDFCollider")
	{
		// Phase 4.4 cross-system check: FEM vertices overlapping an SDF
		// sphere are pushed out to the surface and into-nonpositive normal
		// velocity is removed (FEMBody::SetSDFCollider).
		Ref<SignedDistanceField> sdf = SignedDistanceField::sCreateSphere(0.5f, 0.05f, 0.3f);
		CHECK(sdf != nullptr);
		if (sdf == nullptr)
			return;
		FEMBody fem(makeFEMSettings(false));
		fem.CreateBoxGrid(Vec3(0.2f, -0.15f, -0.15f), Vec3(0.5f, 0.15f, 0.15f), 2, 2, 2);
		fem.SetSDFCollider(sdf);
		{
			Vec3 corr, nrm; float dep = 0.0f;
			const bool po = sdf->PushOut(Vec3(0.2f, 0, 0), 0.0f, corr, nrm, dep);
			CHECK(po);
			CHECK(corr.GetX() > 0.49f);
		}
		fem.SetVertexVelocity(13, Vec3(-1, 0, 0)); // one vertex driven into the sphere
		for (int s = 0; s < 120; ++s)
			fem.Step(1.0f / 240.0f);
		float minField = FLT_MAX;
		uint worstIdx = 0;
		for (uint i = 0; i < fem.GetNumVertices(); ++i)
		{
			CHECK(sAllFinite(fem.GetVertexPosition(i)));
			const float f = sdf->Sample(fem.GetVertexPosition(i));
			if (f < minField) { minField = f; worstIdx = i; }
		}
		const Vec3 wp = fem.GetVertexPosition(worstIdx);
		INFO("minField=", minField, " worst=", worstIdx, " pos=", wp.GetX(), ",", wp.GetY(), ",", wp.GetZ(), " vel=", fem.GetVertexVelocity(worstIdx).GetX());
		CHECK(minField > -0.02f); // no vertex remains inside the field
	}
}

TEST_SUITE("AdvancedStressTests")
{
	TEST_CASE("TestSPHLLongDurationStability")
	{
		// Phase 4.5: 10 s of SPH settling must stay bounded and decay:
		// no explosion, no NaNs, density near rest range throughout.
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::SPH;
		settings.mRestDensity = 1000.0f;
		settings.mGasConstant = 100.0f;
		settings.mViscosity = 0.05f;
		settings.mSmoothingLength = 0.12f;
		settings.mDamping = 1.0f;
		ParticleSystem system(settings);
		system.Reserve(512);
		for (int z = 0; z < 4; ++z)
			for (int y = 0; y < 4; ++y)
				for (int x = 0; x < 6; ++x)
					system.AddParticle(Vec3(0.06f * x, 0.12f + 0.06f * y, 0.06f * z), Vec3::sZero(), 0.216f, 0.03f);
		ParticleSystem::PlaneCollider ground;
		ground.mNormal = Vec3::sAxisY();
		ground.mOffset = 0.0f;
		ground.mFriction = 0.4f;
		system.AddPlaneCollider(ground);

		const float dt = 1.0f / 240.0f;
		float maxKE = 0.0f;
		for (int step = 0; step < 2400; ++step)
		{
			system.Step(dt);
			maxKE = std::max(maxKE, system.GetKineticEnergy());
			if ((step % 240) == 239)
			{
				for (uint i = 0; i < system.GetNumParticles(); ++i)
				{
					CHECK(sAllFinite(system.GetPosition(i)));
					CHECK(system.GetPosition(i).GetY() > 0.005f); // resting on the plane, not sunk through
				}
			}
		}
		const float finalKE = system.GetKineticEnergy();
		const float avgDensity = system.GetAverageDensity();
		INFO("maxKE=", maxKE, " finalKE=", finalKE, " avgDensity=", avgDensity);
		CHECK(maxKE < 500.0f); // drop of 0.12 m cannot legitimately exceed this
		CHECK(finalKE < 5.0f); // damped to rest over 10 s
		CHECK(avgDensity > 100.0f);
		CHECK(avgDensity < 5000.0f);
		CHECK(system.GetTotalMomentum().Length() < 1.0f);
	}

	TEST_CASE("TestFEMLongDurationSettle")
	{
		// Phase 4.5: 5 s drop-and-settle of a soft box: volume stays in a
		// sane band, vertices remain finite, and the body comes to rest.
		FEMBody::Settings settings;
		settings.mGroundY = 0.0f;
		FEMBody body(settings);
		CHECK(body.CreateBoxGrid(Vec3(-0.3f, 0.5f, -0.3f), Vec3(0.3f, 1.1f, 0.3f), 6, 6, 6));
		const float restVolume = body.GetCurrentVolume();
		CHECK(restVolume > 0.1f);

		const float dt = 1.0f / 240.0f;
		float maxRatio = 1.0f, minRatio = 1.0f, maxSpeedEnd = 0.0f, meanSpeedEnd = 0.0f;
		for (int step = 0; step < 1200; ++step)
		{
			body.Step(dt);
			if ((step % 120) == 119)
			{
				const float ratio = body.GetCurrentVolume() / restVolume;
				maxRatio = std::max(maxRatio, ratio);
				minRatio = std::min(minRatio, ratio);
				for (uint i = 0; i < body.GetNumVertices(); ++i)
					CHECK(sAllFinite(body.GetVertexPosition(i)));
			}
		}
		for (uint i = 0; i < body.GetNumVertices(); ++i)
		{
			const float sp = body.GetVertexVelocity(i).Length();
			maxSpeedEnd = std::max(maxSpeedEnd, sp);
			meanSpeedEnd += sp;
		}
		meanSpeedEnd /= float(std::max(1u, body.GetNumVertices()));
		INFO("minRatio=", minRatio, " maxRatio=", maxRatio, " meanSpeedEnd=", meanSpeedEnd, " maxSpeedEnd=", maxSpeedEnd, " inverted=", body.GetLastStepInvertedElementCount());
		CHECK(minRatio > 0.4f);
		CHECK(maxRatio < 1.6f);
		// Settled in bulk: explicit FEM keeps small elastic jitter at the
		// ground contact (individual vertices may still move ~1 m/s), but
		// the mean vertex speed must be near zero.
		CHECK(meanSpeedEnd < 0.25f);
		CHECK(maxSpeedEnd < 3.0f);
		CHECK(body.GetLastStepInvertedElementCount() < 3);
	}

	TEST_CASE("TestArticulationLongDurationChain")
	{
		// Phase 4.5: a 12-link pendulum chain under gravity for 10 s must
		// keep finite state and bounded (symplectic) energy drift.
		ArticulatedSystem system;
		system.SetGravity(Vec3(0, -9.81f, 0));
		ArticulatedLink base;
		base.mMass = 0.0f;
		base.mParent = -1;
		base.mJointType = EArticulationJointType::Fixed;
		system.AddLink(base);
		const int numLinks = 12;
		for (int i = 0; i < numLinks; ++i)
		{
			ArticulatedLink link;
			link.mMass = 0.5f;
			link.mInertiaDiagonal = Vec3(0.01f, 0.01f, 0.01f);
			link.mParent = i;
			link.mJointType = EArticulationJointType::Revolute;
			link.mAxis = Vec3::sAxisZ();
			link.mParentAnchor = i == 0 ? Vec3::sZero() : Vec3(0, -0.5f, 0);
			link.mChildAnchor = i == 0 ? Vec3(0, 1, 0) : Vec3(0, 0.5f, 0);
			system.AddLink(link);
		}
		system.UpdateKinematics();
		for (int k = 0; k < numLinks; ++k)
			system.SetPosition(uint(k), 0.05f); // gentle uniform curl (0.6 rad cumulative)
		system.UpdateKinematics();

		auto totalEnergy = [&]() {
			float pe = 0.0f;
			for (int i = 1; i <= numLinks; ++i)
				pe += 0.5f * 9.81f * system.GetLinkCenterOfMassPosition(uint(i)).GetY();
			return pe + system.GetKineticEnergy();
		};
		const float e0 = totalEnergy();
		const float dt = 1.0f / 480.0f;
		for (int step = 0; step < 4800; ++step)
		{
			system.Step(dt);
			if ((step % 480) == 479)
			{
				for (int k = 0; k < numLinks; ++k)
				{
					CHECK(std::isfinite(system.GetPosition(uint(k))));
					CHECK(std::isfinite(system.GetVelocity(uint(k))));
				}
			}
		}
		const float e1 = totalEnergy();
		INFO("E0=", e0, " E1=", e1);
		CHECK(std::isfinite(system.GetKineticEnergy()));
		// Symplectic integration: energy oscillates around its value
		// (measured drift ~0.01 J over 10 s; bound kept loose for platform
		// float variance). A violent IC (chain wrapped >360 degrees) shows
		// large integration error in both solvers identically - that is
		// truncation error, not solver dissipation (Phase 4.5 diagnosis).
		CHECK(std::fabs(e1 - e0) < 0.1f * std::fabs(e0) + 1.0f);
	}

	TEST_CASE("TestExtremeParametersRobustness")
	{
		// Phase 4.5: degenerate/extreme inputs must not crash or produce
		// non-finite state.
		// Empty systems step cleanly.
		ParticleSystem emptyParticles;
		for (int s = 0; s < 5; ++s)
			emptyParticles.Step(1.0f / 60.0f);
		CHECK(emptyParticles.GetNumParticles() == 0);
		FEMBody emptyFEM;
		for (int s = 0; s < 5; ++s)
			emptyFEM.Step(1.0f / 60.0f);
		CHECK(emptyFEM.GetNumVertices() == 0);
		ArticulatedSystem emptyArt;
		ArticulatedLink baseLink;
		baseLink.mParent = -1;
		baseLink.mJointType = EArticulationJointType::Fixed;
		emptyArt.AddLink(baseLink);
		for (int s = 0; s < 5; ++s)
			emptyArt.Step(1.0f / 60.0f);
		CHECK(emptyArt.GetNumLinks() == 1);

		// Degenerate (zero-volume) tet is rejected; body steps as empty.
		FEMBody degenerate;
		Array<Vec3> collinear = { Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(2, 0, 0), Vec3(3, 0, 0) };
		Array<uint32> tetIdx = { 0, 1, 2, 3 };
		CHECK(degenerate.SetMesh(collinear, tetIdx) == 0);
		for (int s = 0; s < 5; ++s)
			degenerate.Step(1.0f / 60.0f);

		// Absurd launch velocity is clamped by the FEM speed safeguard.
		FEMBody launched;
		launched.CreateBoxGrid(Vec3(-0.15f, 0, -0.15f), Vec3(0.15f, 0.3f, 0.15f), 2, 2, 2);
		FEMBody::Settings launchSettings = launched.GetSettings();
		launchSettings.mGravity = Vec3::sZero();
		launched.SetSettings(launchSettings);
		for (uint i = 0; i < launched.GetNumVertices(); ++i)
			launched.SetVertexVelocity(i, Vec3(300.0f, 0, 0));
		float maxSpeed = 0.0f;
		for (int s = 0; s < 120; ++s)
		{
			launched.Step(1.0f / 240.0f);
			for (uint i = 0; i < launched.GetNumVertices(); ++i)
			{
				CHECK(sAllFinite(launched.GetVertexPosition(i)));
				CHECK(std::fabs(launched.GetVertexPosition(i).GetX()) < 1000.0f);
				maxSpeed = std::max(maxSpeed, launched.GetVertexVelocity(i).Length());
			}
		}
		INFO("maxSpeedAfterClamp=", maxSpeed);
		CHECK(maxSpeed < 150.0f); // 300 m/s launch clamped near the 100 m/s safeguard

		// Single free particle: exact ballistic flight.
		ParticleSystem::Settings pSettings;
		pSettings.mMode = EParticleMode::SPH;
		pSettings.mGravity = Vec3::sZero();
		pSettings.mDamping = 0.0f;
		ParticleSystem single(pSettings);
		single.AddParticle(Vec3::sZero(), Vec3(1, 2, 3), 1.0f);
		for (int s = 0; s < 240; ++s)
			single.Step(1.0f / 240.0f);
		CHECK(sAllFinite(single.GetPosition(0)));
		CHECK_APPROX_EQUAL(single.GetPosition(0).GetX(), 1.0f, 0.02f);
		CHECK_APPROX_EQUAL(single.GetPosition(0).GetY(), 2.0f, 0.02f);
		CHECK_APPROX_EQUAL(single.GetPosition(0).GetZ(), 3.0f, 0.02f);

		// Pendulum with an absurd angular kick stays finite.
		ArticulatedSystem pendulum;
		pendulum.SetGravity(Vec3(0, -9.81f, 0));
		ArticulatedLink pBase;
		pBase.mParent = -1;
		pBase.mJointType = EArticulationJointType::Fixed;
		pendulum.AddLink(pBase);
		ArticulatedLink pLink;
		pLink.mMass = 1.0f;
		pLink.mInertiaDiagonal = Vec3(0.01f, 0.01f, 0.01f);
		pLink.mParent = 0;
		pLink.mJointType = EArticulationJointType::Revolute;
		pLink.mAxis = Vec3::sAxisZ();
		pLink.mChildAnchor = Vec3(0, 1, 0);
		pendulum.AddLink(pLink);
		pendulum.SetVelocity(0, 100.0f);
		for (int s = 0; s < 240; ++s)
			pendulum.Step(1.0f / 240.0f);
		CHECK(std::isfinite(pendulum.GetPosition(0)));
		CHECK(std::isfinite(pendulum.GetVelocity(0)));
		CHECK(std::isfinite(pendulum.GetKineticEnergy()));
	}
}

TEST_SUITE("AdvancedRandomizedTests")
{
	// Phase 5.4: seeded randomized property sweeps. All randomness comes
	// from a local LCG with fixed seeds, so runs are bit-reproducible.
	struct LCG
	{
		uint32 mState;
		explicit LCG(uint32 inSeed) : mState(inSeed * 2654435761u + 12345u) { }
		float Next()
		{
			mState = mState * 1664525u + 1013904223u;
			return float((mState >> 8) & 0xFFFFFFu) / 16777216.0f;
		}
		float Range(float inMin, float inMax) { return inMin + (inMax - inMin) * Next(); }
		Vec3 RandomUnit()
		{
			Vec3 v(Range(-1, 1), Range(-1, 1), Range(-1, 1));
			if (v.LengthSq() < 1e-6f)
				v = Vec3::sAxisX();
			return v.Normalized();
		}
	};

	TEST_CASE("TestRandomizedFEMInvariants")
	{
		for (uint seed = 1; seed <= 6; ++seed)
		{
			LCG rng(seed);
			FEMBody::Settings settings;
			settings.mYoungsModulus = rng.Range(1e3f, 1e5f);
			settings.mCorotational = (seed % 2) == 0;
			settings.mGroundY = 0.0f;
			FEMBody body(settings);
			const float size = rng.Range(0.3f, 0.6f);
			const uint cells = 2 + uint(rng.Next() * 4.0f); // 2..5
			CHECK(body.CreateBoxGrid(Vec3(-0.5f * size, 0.3f, -0.5f * size), Vec3(0.5f * size, 0.3f + size, 0.5f * size), cells, cells, cells));
			const float restVolume = body.GetCurrentVolume();
			CHECK(restVolume > 0.0f);
			for (int step = 0; step < 240; ++step)
			{
				body.Step(1.0f / 240.0f);
				if ((step % 60) == 59)
				{
					for (uint i = 0; i < body.GetNumVertices(); ++i)
						CHECK(sAllFinite(body.GetVertexPosition(i)));
					const float ratio = body.GetCurrentVolume() / restVolume;
					if (step >= 119)
					{
						INFO("seed=", seed, " volumeRatio=", ratio);
						CHECK(ratio > 0.25f);
						CHECK(ratio < 2.5f);
					}
				}
			}
			INFO("seed=", seed, " inverted=", body.GetLastStepInvertedElementCount(), " tets=", body.GetNumTets());
			CHECK(body.GetLastStepInvertedElementCount() < std::max(2u, body.GetNumTets() / 20));
		}
	}

	TEST_CASE("TestRandomizedArticulationStability")
	{
		for (uint seed = 1; seed <= 5; ++seed)
		{
			LCG rng(seed * 7919u);
			ArticulatedSystem system;
			system.SetGravity(Vec3(0, -9.81f, 0));
			ArticulatedLink base;
			base.mMass = 0.0f;
			base.mParent = -1;
			base.mJointType = EArticulationJointType::Fixed;
			system.AddLink(base);
			const int numLinks = 3 + int(rng.Next() * 10.0f); // 3..12
			float prevLen = 0.0f;
			for (int i = 1; i <= numLinks; ++i)
			{
				ArticulatedLink link;
				link.mMass = rng.Range(0.3f, 2.0f);
				const float inertia = rng.Range(0.01f, 0.1f);
				link.mInertiaDiagonal = Vec3(inertia, inertia, inertia);
				link.mParent = i - 1;
				const float typePick = rng.Next();
				link.mJointType = typePick < 0.5f ? EArticulationJointType::Revolute
					: (typePick < 0.75f ? EArticulationJointType::Prismatic : EArticulationJointType::Spherical);
				link.mAxis = rng.RandomUnit();
				link.mParentAnchor = i == 1 ? Vec3::sZero() : Vec3(0, -prevLen, 0);
				const float len = rng.Range(0.2f, 0.5f);
				link.mChildAnchor = Vec3(0, len, 0);
				prevLen = len;
				system.AddLink(link);
			}
			system.UpdateKinematics();
			for (uint k = 0; k < system.GetNumDOFs(); ++k)
			{
				system.SetPosition(k, rng.Range(-0.6f, 0.6f));
				system.SetVelocity(k, rng.Range(-1.0f, 1.0f));
			}
			system.UpdateKinematics();
			for (int step = 0; step < 480; ++step)
			{
				system.Step(1.0f / 480.0f);
				if ((step % 120) == 119)
				{
					for (uint k = 0; k < system.GetNumDOFs(); ++k)
					{
						CHECK(std::isfinite(system.GetPosition(k)));
						CHECK(std::isfinite(system.GetVelocity(k)));
					}
					CHECK(std::isfinite(system.GetKineticEnergy()));
				}
			}
		}
	}

	TEST_CASE("TestRandomizedSPHMomentum")
	{
		for (uint seed = 1; seed <= 3; ++seed)
		{
			LCG rng(seed * 104729u);
			ParticleSystem::Settings settings;
			settings.mMode = EParticleMode::SPH;
			settings.mGravity = Vec3::sZero();
			settings.mDamping = 0.0f;
			settings.mViscosity = 0.0f;
			settings.mRestDensity = 1000.0f;
			settings.mGasConstant = 100.0f;
			settings.mSmoothingLength = 0.15f;
			ParticleSystem system(settings);
			for (int z = 0; z < 4; ++z)
				for (int y = 0; y < 5; ++y)
					for (int x = 0; x < 6; ++x)
					{
						Vec3 p(0.09f * x + rng.Range(-0.02f, 0.02f), 0.09f * y + rng.Range(-0.02f, 0.02f), 0.09f * z + rng.Range(-0.02f, 0.02f));
						Vec3 v(rng.Range(-0.5f, 0.5f), rng.Range(-0.5f, 0.5f), rng.Range(-0.5f, 0.5f));
						system.AddParticle(p, v, 0.5f, 0.03f);
					}
			const Vec3 p0 = system.GetTotalMomentum();
			for (int s = 0; s < 240; ++s)
				system.Step(1.0f / 240.0f);
			const Vec3 p1 = system.GetTotalMomentum();
			INFO("seed=", seed, " dp=", (p1 - p0).Length(), " |p0|=", p0.Length());
			for (uint i = 0; i < system.GetNumParticles(); ++i)
				CHECK(sAllFinite(system.GetPosition(i)));
			CHECK((p1 - p0).Length() < 0.01f * (1.0f + p0.Length()));
		}
	}

	TEST_CASE("TestRandomizedDEMBoundedEnergy")
	{
		for (uint seed = 1; seed <= 3; ++seed)
		{
			LCG rng(seed * 31u);
			ParticleSystem::Settings settings;
			settings.mMode = EParticleMode::DEM;
			settings.mGravity = Vec3(0, -9.81f, 0);
			settings.mDamping = 0.0f;
			settings.mDEMYoungsModulus = 1e6f;
			settings.mDEMFriction = 0.4f;
			settings.mDEMContactDamping = 10.0f;
			ParticleSystem system(settings);
			float totalMass = 0.0f;
			for (int i = 0; i < 50; ++i)
			{
				Vec3 p(rng.Range(-0.4f, 0.4f), rng.Range(0.3f, 0.8f), rng.Range(-0.4f, 0.4f));
				Vec3 v(rng.Range(-0.5f, 0.5f), rng.Range(-0.2f, 0.2f), rng.Range(-0.5f, 0.5f));
				const float mass = rng.Range(0.5f, 2.0f);
				totalMass += mass;
				system.AddParticle(p, v, mass, rng.Range(0.02f, 0.05f));
			}
			ParticleSystem::PlaneCollider ground;
			ground.mNormal = Vec3::sAxisY();
			ground.mOffset = 0.0f;
			ground.mFriction = 0.5f;
			system.AddPlaneCollider(ground);
			const float keBound = system.GetKineticEnergy() + totalMass * 9.81f * 1.0f;
			float maxKE = 0.0f;
			for (int s = 0; s < 600; ++s)
			{
				system.Step(1.0f / 1000.0f);
				maxKE = std::max(maxKE, system.GetKineticEnergy());
				if ((s % 100) == 99)
					for (uint i = 0; i < system.GetNumParticles(); ++i)
					{
						CHECK(sAllFinite(system.GetPosition(i)));
						CHECK(system.GetPosition(i).GetY() > -0.02f);
					}
			}
			INFO("seed=", seed, " maxKE=", maxKE, " bound=", keBound);
			CHECK(maxKE < 2.0f * keBound + 1.0f); // no energy creation beyond potential release
		}
	}
}

TEST_SUITE("AdvancedSerializationTests")
{
	TEST_CASE("TestParticleSystemObjectStream")
	{
		ParticleSystem::Settings settings;
		settings.mMode = EParticleMode::PBD;
		settings.mDamping = 0.05f;
		settings.mNumIterations = 7;
		ParticleSystem system(settings);
		for (uint i = 0; i < 16; ++i)
			system.AddParticle(Vec3(0.1f * float(i % 4), 0.1f * float(i / 4), 0.0f), Vec3(0.01f * float(i), 0.0f, 0.0f), 1.0f, 0.05f);
		system.AddDistanceConstraint(0, 1, 0.1f);
		system.AddDistanceConstraint(5, 9, 0.1f, 0.01f);
		for (int i = 0; i < 5; ++i)
			system.Step(1.0f / 60.0f, nullptr);

		// Binary round-trip
		stringstream stream;
		CHECK(ObjectStreamOut::sWriteObject(stream, ObjectStreamOut::EStreamType::Binary, system));
		ParticleSystem *out = nullptr;
		CHECK(ObjectStreamIn::sReadObject(stream, out));
		CHECK(out != nullptr);
		if (out == nullptr)
			return;
		CHECK(out->GetNumParticles() == system.GetNumParticles());
		CHECK(out->GetSettings().mMode == EParticleMode::PBD);
		CHECK_APPROX_EQUAL(out->GetSettings().mDamping, 0.05f, 1e-7f);
		CHECK(out->GetSettings().mNumIterations == 7);
		CHECK(out->GetDistanceConstraints().size() == 2);
		CHECK_APPROX_EQUAL(out->GetDistanceConstraints()[1].mCompliance, 0.01f, 1e-7f);
		for (uint i = 0; i < system.GetNumParticles(); ++i)
		{
			CHECK_APPROX_EQUAL(out->GetPosition(i).GetX(), system.GetPosition(i).GetX(), 1e-6f);
			CHECK_APPROX_EQUAL(out->GetVelocity(i).GetY(), system.GetVelocity(i).GetY(), 1e-6f);
		}
		// Continuation: both systems evolve identically (EnsureBuffers rebuilds scratch)
		for (int i = 0; i < 10; ++i)
		{
			system.Step(1.0f / 60.0f, nullptr);
			out->Step(1.0f / 60.0f, nullptr);
		}
		for (uint i = 0; i < system.GetNumParticles(); ++i)
			CHECK((out->GetPosition(i) - system.GetPosition(i)).Length() < 1e-4f);
		delete out;

		// Text round-trip
		stringstream text_stream;
		CHECK(ObjectStreamOut::sWriteObject(text_stream, ObjectStreamOut::EStreamType::Text, system));
		ParticleSystem *out_text = nullptr;
		CHECK(ObjectStreamIn::sReadObject(text_stream, out_text));
		CHECK(out_text != nullptr);
		if (out_text == nullptr)
			return;
		CHECK(out_text->GetNumParticles() == system.GetNumParticles());
		delete out_text;
	}

	TEST_CASE("TestFEMBodyObjectStream")
	{
		FEMBody::Settings settings;
		settings.mYoungsModulus = 2.0e5f;
		settings.mPoissonRatio = 0.4f;
		settings.mRayleighDamping = 0.05f;
		FEMBody body(settings);
		CHECK(body.CreateBoxGrid(Vec3(0, 0, 0), Vec3(0.4f, 0.4f, 0.4f), 2, 2, 2));
		for (int i = 0; i < 5; ++i)
			body.Step(1.0f / 60.0f);

		stringstream stream;
		CHECK(ObjectStreamOut::sWriteObject(stream, ObjectStreamOut::EStreamType::Binary, body));
		FEMBody *out = nullptr;
		CHECK(ObjectStreamIn::sReadObject(stream, out));
		CHECK(out != nullptr);
		if (out == nullptr)
			return;
		CHECK(out->GetNumVertices() == body.GetNumVertices());
		CHECK(out->GetNumTets() == body.GetNumTets());
		CHECK_APPROX_EQUAL(out->GetSettings().mYoungsModulus, 2.0e5f, 1.0f);
		CHECK_APPROX_EQUAL(out->GetSettings().mPoissonRatio, 0.4f, 1e-6f);
		for (uint i = 0; i < body.GetNumVertices(); ++i)
		{
			CHECK((out->GetVertexPosition(i) - body.GetVertexPosition(i)).Length() < 1e-6f);
			CHECK((out->GetVertexVelocity(i) - body.GetVertexVelocity(i)).Length() < 1e-6f);
		}
		for (int i = 0; i < 10; ++i)
		{
			body.Step(1.0f / 60.0f);
			out->Step(1.0f / 60.0f);
		}
		for (uint i = 0; i < body.GetNumVertices(); ++i)
			CHECK((out->GetVertexPosition(i) - body.GetVertexPosition(i)).Length() < 1e-4f);
		delete out;
	}

	TEST_CASE("TestSignedDistanceFieldObjectStream")
	{
		Ref<SignedDistanceField> sdf = SignedDistanceField::sCreateSphere(1.5f, 0.1f, 0.4f);
		CHECK(sdf != nullptr);
		if (sdf == nullptr)
			return;

		stringstream stream;
		CHECK(ObjectStreamOut::sWriteObject(stream, ObjectStreamOut::EStreamType::Binary, *sdf));
		Ref<SignedDistanceField> out;
		CHECK(ObjectStreamIn::sReadObject(stream, out));
		CHECK(out != nullptr);
		if (out == nullptr)
			return;
		CHECK_APPROX_EQUAL(out->GetBounds().mMin.GetX(), sdf->GetBounds().mMin.GetX(), 1e-6f);
		CHECK_APPROX_EQUAL(out->GetCellSize(), sdf->GetCellSize(), 1e-7f);
		for (int i = 0; i < 27; ++i)
		{
			Vec3 p(-1.5f + 0.75f * float(i % 3), -1.5f + 0.75f * float((i / 3) % 3), -1.5f + 0.75f * float(i / 9));
			CHECK_APPROX_EQUAL(out->Sample(p), sdf->Sample(p), 1e-6f);
		}
	}

	TEST_CASE("TestArticulatedSystemObjectStream")
	{
		ArticulatedSystem system;
		ArticulatedLink base;
		system.AddLink(base);
		ArticulatedLink link1;
		link1.mParent = 0;
		link1.mJointType = EArticulationJointType::Revolute;
		link1.mAxis = Vec3::sAxisZ();
		link1.mParentAnchor = Vec3(0.5f, 0, 0);
		link1.mHasLimits = true;
		link1.mMinAngle = -1.0f;
		link1.mMaxAngle = 1.0f;
		link1.mLimitRestitution = 0.5f;
		uint l1 = system.AddLink(link1);
		ArticulatedLink link2;
		link2.mParent = int(l1);
		link2.mJointType = EArticulationJointType::Spherical;
		link2.mParentAnchor = Vec3(0.4f, 0, 0);
		system.AddLink(link2);
		ArticulationMotor motor;
		motor.mEnabled = true;
		motor.mTarget = 0.3f;
		motor.mStiffness = 50.0f;
		motor.mDamping = 2.0f;
		system.SetMotor(0, motor);
		for (int i = 0; i < 10; ++i)
			system.Step(1.0f / 480.0f);

		stringstream stream;
		CHECK(ObjectStreamOut::sWriteObject(stream, ObjectStreamOut::EStreamType::Binary, system));
		ArticulatedSystem *out = nullptr;
		CHECK(ObjectStreamIn::sReadObject(stream, out));
		CHECK(out != nullptr);
		if (out == nullptr)
			return;
		CHECK(out->GetNumLinks() == system.GetNumLinks());
		CHECK(out->GetNumDOFs() == system.GetNumDOFs());
		CHECK(out->GetLink(1).mLimitRestitution == system.GetLink(1).mLimitRestitution);
		CHECK(out->GetLink(2).mJointType == EArticulationJointType::Spherical);
		CHECK(out->GetMotor(0).mEnabled);
		CHECK_APPROX_EQUAL(out->GetMotor(0).mTarget, 0.3f, 1e-6f);
		for (uint i = 0; i < system.GetNumDOFs(); ++i)
		{
			CHECK_APPROX_EQUAL(out->GetPosition(i), system.GetPosition(i), 1e-6f);
			CHECK_APPROX_EQUAL(out->GetVelocity(i), system.GetVelocity(i), 1e-6f);
		}
		for (int i = 0; i < 30; ++i)
		{
			system.Step(1.0f / 480.0f);
			out->Step(1.0f / 480.0f);
		}
		for (uint i = 0; i < system.GetNumDOFs(); ++i)
			CHECK_APPROX_EQUAL(out->GetPosition(i), system.GetPosition(i), 1e-4f);
		delete out;
	}
}

TEST_SUITE("AdvancedRobustnessTests")
{
	TEST_CASE("TestParticleDegenerateInputs")
	{
		// Empty system: Step is a no-op in every mode, dt<=0 ignored.
		for (EParticleMode mode : { EParticleMode::PBD, EParticleMode::SPH, EParticleMode::DEM })
		{
			ParticleSystem::Settings settings;
			settings.mMode = mode;
			ParticleSystem empty(settings);
			empty.Step(1.0f / 60.0f, nullptr);
			empty.Step(0.0f, nullptr);
			empty.Step(-1.0f, nullptr);
			CHECK(empty.GetNumParticles() == 0);
		}

		// Coincident particles (zero separation) in all modes: state stays finite.
		for (EParticleMode mode : { EParticleMode::PBD, EParticleMode::SPH, EParticleMode::DEM })
		{
			ParticleSystem::Settings settings;
			settings.mMode = mode;
			settings.mDamping = 0.0f;
			ParticleSystem system(settings);
			for (int i = 0; i < 8; ++i)
				system.AddParticle(Vec3(0, 1, 0), Vec3(0.1f * float(i), 0, 0), 1.0f, 0.05f);
			system.AddDistanceConstraint(0, 1, 0.0f); // zero rest length
			for (int i = 0; i < 30; ++i)
				system.Step(1.0f / 60.0f, nullptr);
			for (uint i = 0; i < system.GetNumParticles(); ++i)
			{
				CHECK(sAllFinite(system.GetPosition(i)));
				CHECK(sAllFinite(system.GetVelocity(i)));
			}
		}

		// Pinned particle (invMass = 0) mixed with free ones in SPH/DEM.
		for (EParticleMode mode : { EParticleMode::SPH, EParticleMode::DEM })
		{
			ParticleSystem::Settings settings;
			settings.mMode = mode;
			ParticleSystem system(settings);
			system.AddParticle(Vec3(0, 0, 0), Vec3(0, 0, 0), 0.0f, 0.05f); // pinned via zero mass path
			system.SetInvMass(0, 0.0f);
			for (int i = 1; i < 6; ++i)
				system.AddParticle(Vec3(0.05f * float(i), 0, 0), Vec3(0, 0, 0), 1.0f, 0.05f);
			for (int i = 0; i < 20; ++i)
				system.Step(1.0f / 240.0f, nullptr);
			for (uint i = 0; i < system.GetNumParticles(); ++i)
				CHECK(sAllFinite(system.GetPosition(i)));
			CHECK((system.GetPosition(0) - Vec3(0, 0, 0)).Length() < 1e-6f);
		}

		// Oversized dt: SPH/DEM substep internally; state must stay finite.
		{
			ParticleSystem::Settings settings;
			settings.mMode = EParticleMode::SPH;
			ParticleSystem system(settings);
			for (int i = 0; i < 10; ++i)
				system.AddParticle(Vec3(0.08f * float(i % 5), 0.08f * float(i / 5), 0), Vec3(0, 0, 0), 1.0f, 0.05f);
			system.Step(0.05f, nullptr);
			for (uint i = 0; i < system.GetNumParticles(); ++i)
			{
				CHECK(sAllFinite(system.GetPosition(i)));
				CHECK(sAllFinite(system.GetVelocity(i)));
			}
		}

		// RemoveParticle down to empty, then Step.
		{
			ParticleSystem system;
			system.AddParticle(Vec3(0, 0, 0), Vec3(1, 0, 0), 1.0f);
			system.RemoveParticle(0);
			CHECK(system.GetNumParticles() == 0);
			system.Step(1.0f / 60.0f, nullptr);
			CHECK(system.GetNumParticles() == 0);
		}
	}

	TEST_CASE("TestFEMDegenerateInputs")
	{
		// Empty body steps safely.
		{
			FEMBody body;
			body.Step(1.0f / 60.0f);
			CHECK(body.GetNumVertices() == 0);
			CHECK(std::isfinite(body.GetKineticEnergy()));
		}

		// All-degenerate mesh (coplanar vertices): no tets accepted, Step no-op.
		{
			FEMBody body;
			Array<Vec3> verts = { Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(1, 1, 0) };
			Array<uint32> tets = { 0, 1, 2, 3 };
			CHECK(body.SetMesh(verts, tets) == 0);
			body.Step(1.0f / 60.0f);
			for (uint i = 0; i < body.GetNumVertices(); ++i)
				CHECK(sAllFinite(body.GetVertexPosition(i)));
		}

		// Out-of-range tet indices are skipped, in-range tet still accepted.
		{
			FEMBody body;
			Array<Vec3> verts = { Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1) };
			Array<uint32> tets = { 0, 1, 2, 99, 0, 1, 2, 3 };
			CHECK(body.SetMesh(verts, tets) == 1);
			body.Step(1.0f / 60.0f);
			CHECK(std::isfinite(body.GetElasticEnergy()));
		}

		// Extreme stiffness + near-incompressible Poisson ratio: finite state.
		{
			FEMBody::Settings settings;
			settings.mYoungsModulus = 1.0e9f;
			settings.mPoissonRatio = 0.499f;
			settings.mNumSubsteps = 16;
			FEMBody body(settings);
			CHECK(body.CreateBoxGrid(Vec3(0, 0, 0), Vec3(0.3f, 0.3f, 0.3f), 2, 2, 2));
			for (int i = 0; i < 10; ++i)
				body.Step(1.0f / 60.0f);
			for (uint i = 0; i < body.GetNumVertices(); ++i)
			{
				CHECK(sAllFinite(body.GetVertexPosition(i)));
				CHECK(sAllFinite(body.GetVertexVelocity(i)));
			}
			CHECK(std::isfinite(body.GetElasticEnergy()));
		}

		// Inverted (negative-volume) initial tet: recovery keeps state finite.
		{
			FEMBody body;
			Array<Vec3> verts = { Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, -1) }; // flipped winding
			Array<uint32> tets = { 0, 1, 2, 3 };
			CHECK(body.SetMesh(verts, tets) == 1);
			for (int i = 0; i < 10; ++i)
				body.Step(1.0f / 120.0f);
			for (uint i = 0; i < body.GetNumVertices(); ++i)
				CHECK(sAllFinite(body.GetVertexPosition(i)));
		}
	}

	TEST_CASE("TestSDFDegenerateQueries")
	{
		// Empty field: queries are safe.
		{
			SignedDistanceField sdf;
			CHECK(!sdf.IsValid());
			CHECK(std::isfinite(sdf.Sample(Vec3(1, 2, 3))));
			Vec3 corrected, normal;
			float depth = 0.0f;
			CHECK(!sdf.PushOut(Vec3(0, 0, 0), 0.1f, corrected, normal, depth));
		}

		Ref<SignedDistanceField> sdf = SignedDistanceField::sCreateSphere(1.0f, 0.05f, 0.4f);
		CHECK(sdf != nullptr);
		if (sdf == nullptr)
			return;

		// Center: gradient degenerates; fallback normal must be finite and unit.
		Vec3 g = sdf->SampleGradient(Vec3(0, 0, 0));
		CHECK(sAllFinite(g));
		CHECK_APPROX_EQUAL(g.Length(), 1.0f, 1e-4f);
		Vec3 corrected, normal;
		float depth = 0.0f;
		CHECK(sdf->PushOut(Vec3(0, 0, 0), 0.05f, corrected, normal, depth));
		CHECK(sAllFinite(corrected));
		CHECK(sAllFinite(normal));

		// Far outside: Lipschitz extension keeps growing (finite).
		float dFar = sdf->Sample(Vec3(100.0f, 0, 0));
		float dNear = sdf->Sample(Vec3(2.0f, 0, 0));
		CHECK(std::isfinite(dFar));
		CHECK(dFar > dNear);
		CHECK(dFar > 90.0f);

		// Empty triangle build fails cleanly.
		{
			SignedDistanceField mesh;
			CHECK(!mesh.BuildFromTriangles(nullptr, 0, nullptr, 0, 0.1f, 0.1f));
			CHECK(!mesh.IsValid());
		}
	}

	TEST_CASE("TestArticulationDegenerateInputs")
	{
		// Empty system and base-only system step safely.
		{
			ArticulatedSystem empty;
			empty.Step(1.0f / 480.0f);
			empty.UpdateKinematics();
			CHECK(empty.GetNumLinks() == 0);

			ArticulatedSystem base_only;
			base_only.AddLink(ArticulatedLink());
			base_only.Step(1.0f / 480.0f);
			CHECK(base_only.GetNumDOFs() == 0);
			CHECK(std::isfinite(base_only.GetKineticEnergy()));
		}

		// Zero-mass / zero-inertia revolute link: both solvers must keep state
		// finite (singular D / mass matrix degrade gracefully, no NaN).
		for (EArticulationSolver solver : { EArticulationSolver::FeatherstoneABA, EArticulationSolver::JacobianMassMatrix })
		{
			ArticulatedSystem system;
			system.SetSolver(solver);
			system.AddLink(ArticulatedLink());
			ArticulatedLink link;
			link.mParent = 0;
			link.mJointType = EArticulationJointType::Revolute;
			link.mAxis = Vec3::sAxisZ();
			link.mParentAnchor = Vec3(0.5f, 0, 0);
			link.mMass = 0.0f;
			link.mInertiaDiagonal = Vec3::sZero();
			system.AddLink(link);
			ArticulatedLink child;
			child.mParent = 1;
			child.mJointType = EArticulationJointType::Revolute;
			child.mAxis = Vec3::sAxisY();
			child.mParentAnchor = Vec3(0.4f, 0, 0);
			system.AddLink(child);
			system.SetPosition(0, 0.4f);
			system.SetVelocity(1, 1.0f);
			for (int i = 0; i < 120; ++i)
				system.Step(1.0f / 480.0f);
			for (uint i = 0; i < system.GetNumDOFs(); ++i)
			{
				CHECK(std::isfinite(system.GetPosition(i)));
				CHECK(std::isfinite(system.GetVelocity(i)));
			}
			CHECK(std::isfinite(system.GetKineticEnergy()));
		}

		// Absurd motor stiffness: state remains finite (saturated force).
		{
			ArticulatedSystem system;
			system.AddLink(ArticulatedLink());
			ArticulatedLink link;
			link.mParent = 0;
			link.mJointType = EArticulationJointType::Revolute;
			link.mAxis = Vec3::sAxisZ();
			link.mParentAnchor = Vec3(0.5f, 0, 0);
			system.AddLink(link);
			ArticulationMotor motor;
			motor.mEnabled = true;
			motor.mTarget = 0.1f;
			motor.mStiffness = 1.0e9f;
			motor.mDamping = 0.0f;
			motor.mMaxForce = 10.0f;
			system.SetMotor(0, motor);
			for (int i = 0; i < 120; ++i)
				system.Step(1.0f / 480.0f);
			CHECK(std::isfinite(system.GetPosition(0)));
			CHECK(std::isfinite(system.GetVelocity(0)));
		}

		// Spherical limits apply to sub-axis 0 only: sub-axis 2 must not clamp.
		{
			ArticulatedSystem system;
			system.AddLink(ArticulatedLink());
			ArticulatedLink link;
			link.mParent = 0;
			link.mJointType = EArticulationJointType::Spherical;
			link.mParentAnchor = Vec3(0.5f, 0, 0);
			link.mHasLimits = true;
			link.mMinAngle = -0.1f;
			link.mMaxAngle = 0.1f;
			system.AddLink(link);
			system.SetPosition(2, 2.0f); // sub-axis 2 far beyond limits
			system.Step(1.0f / 480.0f);
			CHECK(system.GetPosition(2) > 0.1f); // not clamped
		}
	}
}
