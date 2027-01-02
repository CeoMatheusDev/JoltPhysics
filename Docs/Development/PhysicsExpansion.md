# Physics Expansion — Development Log

This document tracks the audit and incremental implementation of advanced
physics subsystems in this Jolt fork (base: Jolt 5.7.0, commit `89f6709`).
Statuses: **NOT AUDITED / ALREADY IMPLEMENTED / NOT IMPLEMENTED / IN PROGRESS /
IMPLEMENTED / TESTED / OPTIMIZED**. A feature is only marked IMPLEMENTED/TESTED
when code exists and tests pass (see *Verification* below).

## Phase 1 — Repository audit

| Area | Finding | Status |
|---|---|---|
| Rigid body core, broad/narrow phase, constraints (hinge/slider/6DOF/…) | Full-featured, untouched | ALREADY IMPLEMENTED |
| SoftBody (XPBD distance/shear/bend/LRA, pressure, skinned, Cosserat rods, shape collision) | Complete constraint-based system in `Jolt/Physics/SoftBody` | ALREADY IMPLEMENTED |
| Hair (GPU compute strands, scalp skinning, grid velocity) | Complete compute-based system in `Jolt/Physics/Hair`, driven through `ComputeSystem` | ALREADY IMPLEMENTED |
| Vehicle (wheeled/tracked/motorcycle, anti-roll bars, differentials) | Complete in `Jolt/Physics/Vehicle` | ALREADY IMPLEMENTED |
| Character / Ragdoll | Complete | ALREADY IMPLEMENTED |
| Compute abstraction (`ComputeSystem/Buffer/Queue/Shader`, CPU/VK/DX12/MTL/WGPU backends) | Exists in `Jolt/Compute`; no CUDA/HIP; particle workloads not dispatched to GPU | ALREADY IMPLEMENTED (abstraction) / IN PROGRESS (particle kernels) |
| Standalone particle system (PBD/SPH/DEM) | Missing | **IMPLEMENTED + TESTED** (this cycle) |
| FEM tetrahedral deformable bodies | Missing (SoftBody covers XPBD cloth/volumes only) | **IMPLEMENTED + TESTED** |
| Signed distance fields | Missing (only analytic helpers) | **IMPLEMENTED + TESTED** (dense grid + native `SDFShape`) |
| Reduced-coordinate articulations | Missing (constraint joint chains only, no ABA/CRBA) | **IMPLEMENTED + TESTED** (Jacobian dense solver + Featherstone ABA) |
| Cloth | Via SoftBody; standalone PBD now also available | ALREADY IMPLEMENTED + extended |

Existing systems (SoftBody/Hair/Vehicle) were **not modified**: the audit found
no limitation that required changing them, per the "only modify when a real
limitation is identified" rule. New subsystems are independent and interoperate
through documented hooks (velocity fields, pin targets, SDF colliders).

## Phase 2 — Particles (`Jolt/Physics/Particles/ParticleSystem`)

- **Storage**: true Structure-of-Arrays (`mPosX/Y/Z`, `mVelX/Y/Z`, prev positions,
  invMass, radius, density, pressure). Preallocation via `Reserve()`; steady-state
  `Step()` performs no heap allocation outside the reused spatial hash.
- **Spatial partitioning**: uniform spatial hash grid (`SpatialHashGrid`), cell size
  ≥ search radius, counting-sort bucketing into a contiguous index buffer,
  27-cell neighbour stencil. Verified against brute force in tests.
- **PBD**: semi-implicit Euler prediction + Gauss–Seidel XPBD distance constraints
  (compliance `α`, accumulated λ) and tetrahedral volume constraints, iterated a
  configurable number of times; velocities updated from positions; plane/SDF/bounds
  collision at position level with frictional velocity-level response.
- **SPH**: weakly-compressible SPH — Poly6 density, EOS `p = k(ρ−ρ₀)` (clamped to
  `[0.5,1.5]ρ₀` for explicit stability), spiky-gradient pressure acceleration,
  kinematic-viscosity acceleration, XSPH velocity smoothing (Jacobi, momentum-
  conserving pairwise weighting), internal substepping (≤1/960 s). Pairwise terms
  are symmetrised so total momentum is conserved in the absence of external forces
  (covered by a dedicated test).
- **DEM**: Hertz-style normal contact (`kₙ = 2E*√(R*δ)`) with damping, Coulomb-clamped
  tangential force, configurable friction/restitution-style damping; internal
  substepping (≤1/1000 s). **Limitation**: DEM requires small steps for stiff
  contacts; substepping mitigates but very stiff/dense DEM may want position-based
  contact. Forces are computed per-particle (race-free without atomics).
- **Coupling**: `VelocityField` callback imposes a rigid-body/platform velocity;
  `AddForce` queues external forces; plane colliders and SDF colliders (below)
  provide world collision; `Bounds` provide AABB containment.
- **Parallelism**: density/force/XSPH/DEM loops are range-partitioned over a
  `JobSystem` barrier when one is supplied (results identical to sequential;
  verified to 1e-4 in tests).
- **Two-way rigid-body coupling** (`ParticleBodyCoupler`, Phase 2.2): sequential-
  impulse exchange with `PhysicsSystem` bodies — particles query bodies via the
  narrow phase (unit sphere scaled by particle radius; penetration axis normalised —
  load-bearing detail), impulses (effective mass incl. rotation, body-max restitution,
  sqrt-combined friction, Baumgarte bias) are applied to both sides. Detection is
  chunked at 256 particles and merged in order, so results are thread-count
  independent (verified bitwise). Static/kinematic bodies contribute velocity only.
  Momentum conservation and restitution/friction behaviour are covered by tests.

## Phase 3 — FEM (`Jolt/Physics/Deformable/FEMBody`)

- Tetrahedral volume mesh (`SetMesh`, plus `CreateBoxGrid` 6-tet-per-voxel generator).
- Material: compressible **Neo-Hookean** `P(F) = μ(F − F⁻ᵀ) + λ ln(J)F⁻ᵀ` (Lame
  parameters from E, ν), stable for moderate/large deformation and
  volume-preserving. Documented limitation: stiff materials need small substeps
  (`mNumSubsteps`).
- **Corotational linear elasticity** (opt-in, `Settings::mCorotational`, Phase 3.3):
  F is polar-decomposed per element (Higham scaled Newton iteration) and stress is
  linear elasticity on the Biot strain in the rotated frame,
  `P = R(λ tr(ε) I + 2μ ε)`, `ε = U − I`. Objective under rigid rotation (zero
  stress for pure rotation — verified by test) and robust for large rotations;
  falls back to Neo-Hookean per element when the decomposition fails on singular F.
  Cost ~4.7× the Neo-Hookean step on the benchmark scene (polar iteration per
  element per substep).
- **Hybrid XPBD volume projection** (opt-in, `Settings::mXPBDVolumeProjection`):
  after force integration each substep, tet volumes are projected toward rest
  volumes with one XPBD Gauss-Seidel pass (`C = V − V0`, compliance
  `α = scale·V0/K_bulk`). Deviatoric response stays with the FEM stress; the
  projection removes volumetric drift/compression (§ Phase 3.3 test: single-tet
  expansion held at ~V0 vs ~+10% free expansion).
- **Vertex self-collision** (opt-in, `Settings::mSelfCollisionThickness` > 0):
  non-adjacent vertices closer than the thickness are pushed apart positionally
  each substep (inverse-mass weights, pins immovable) using `ParticleSystem`'s
  `SpatialHashGrid`; pairs sharing a tet are excluded via a lazily rebuilt
  adjacency set. Measured overhead ~2.7× even with zero contacts (27-cell probing
  per vertex per substep).
- Force assembly `fₐ = −V·P·∇φₐ` (shape gradients = rows of `DmInv`); lumped vertex
  masses from element volumes; semi-implicit Euler + Rayleigh (mass) damping;
  ground-plane and SDF collision with friction/contact damping; pinned vertices
  (kinematic targets, e.g. skinned to a `Body` transform by the caller).
- Stress/strain/energy queries: `ComputeStress` (first Piola–Kirchhoff),
  `ComputeStrain` (Green–Lagrange), `GetElasticEnergy`, `GetKineticEnergy`.
- **Numerical safeguards** (documented, only active in ill-posed states): `F⁻ᵀ`
  column-norm clamp + `ln J` clamp when `J < 0.05` (inverted/degenerate elements,
  e.g. at impact), and a 100 m/s velocity clamp. These do not trigger in
  well-posed simulation (`J ≈ 1`).
- **Rigid-body coupling** (Phase 2.3): per-substep vertex-sphere queries against
  `PhysicsSystem` bodies; effective-mass impulses applied both ways (sensors ignored),
  positional projection weighted by inverse masses; friction/restitution either
  FEM-local or combined with the body's material (`mUseBodyMaterial`); optional
  filters. Pinned vertices transfer their prescribed velocity `(target − pos)/dt`
  to contacted bodies.
- **Inversion recovery** (Phase 2.3): after each substep, vertices of elements with
  `det(F) < 0` are restored to their previous-substep positions with damped
  velocities, so a single bad impact cannot poison the mesh (opt-out via settings).
- Independence from SoftBody is deliberate (hyperelastic FEM vs XPBD constraints);
  interoperability is via pin targets, external forces, and shared SDF colliders.

## Phase 4 — SDF (`Jolt/Physics/SDF/SignedDistanceField`)

- **Representation choice**: dense uniform grid + trilinear interpolation
  (4 bytes/node, bounded O(1) queries, no allocation after build, thread-safe reads).
  Narrow-band block storage was added in Phase 3.2 (below) for large worlds;
  hierarchical/octree storage remains future work.
- **Generation**: from an analytic SDF lambda (`BuildFromFunction`), from a closed
  triangle mesh (`BuildFromTriangles`: exact closest-point distance +
  ray-parity sign; O(grid × triangles), intended for offline/build-time use), and
  exact sampled primitives (`sCreateSphere`, `sCreateBox`).
- **Queries**: `Sample` (trilinear), `SampleGradient` (central differences,
  normalised), `PushOut` (penetration correction + normal + depth) used by both
  particle and FEM collision.
- **Native shape integration** (`SDFShape`, Phase 2.1): `Jolt/Physics/Collision/Shape/SDFShape`
  is a full `Shape` (type `Mesh`, subtype `User1`, positive scales only) with
  serializable `SDFShapeSettings` (RTTI-registered), local COM-relative frame, and
  volume/inertia from grid occupancy. Convex↔SDF contact uses support-point iteration
  along −∇SDF (penetration = −min sample, axis = −normalised gradient); ray/shape casts
  march the field minus the caster's bounding radius (exact for sphere casters).
  (Non-convex↔SDF and SDF↔SDF gained exact handlers in Phase 3.1, below.)
  Sampling outside the grid is Lipschitz-extended (distance grows beyond the border
  node), which the marching casts rely on. `CollideSoftBodyVertices` and
  `GetSubmergedVolume` (strided, ≤ ~250k samples) are provided for SoftBody/buoyancy
  style use. The field also has versioned binary state (`Save/RestoreBinaryState`,
  fails closed on mismatch).
- **Exact non-convex dispatch** (Phase 3.1): compound/decorated partners are
  decomposed per-leaf through `CollideShapeVsShapePerLeaf` (materials/sub-shape
  IDs preserved exactly); triangle-soup partners (Mesh, HeightField, SoftBody,
  Plane, user non-convex) are sampled against the field via
  `Shape::GetTriangles*` (edges subdivided to ~2 cells); SDF↔SDF samples
  near-surface grid nodes. The convex deepest-point search uses multi-start
  Frank-Wolfe with line search (pure support jumps miss box face centres).
- **Narrow-band storage** (Phase 3.2): opt-in via a band width in
  `BuildFromFunction`/`BuildFromTriangles`/`sCreateSphere`/`sCreateBox`. Only
  8×8×8 blocks intersecting ±bandWidth of the surface store exact values;
  other blocks store a sign and `Sample()` saturates to ±bandWidth. Binary
  state is v2 (band-aware; v1 streams still restore). Measured: 38% of dense
  bytes at padding 0.4 (band 0.2, cell 0.04), >4× saving at padding 1.6;
  query cost +~30% (block indirection).
- `BuildFromTriangles` sign uses a generic non-axis-aligned parity ray
  (axis-aligned rays on aligned grids systematically hit face diagonals of
  axis-aligned meshes and flip parity — latent bug fixed in Phase 3.2).

## Phase 5 — Articulations (`Jolt/Physics/Articulation/ArticulatedSystem`)

- Tree of links (branching allowed) with fixed/revolute/prismatic/spherical joints;
  bodies defined by mass, principal inertia diagonal, COM/anchor frames.
- **Solver**: reduced-coordinate dynamics `M(q)q̈ + h(q,q̇) = τ`. `M` and `h` are
  assembled from body Jacobians with recursive bias-acceleration propagation —
  algebraically the CRBA mass matrix and RNEA bias term, computed via Jacobians.
  Joint limits (clamp + optional restitution reflection), PD motors (with
  saturation), viscous joint friction, external forces/torques mapped through
  Jacobians.
- **Featherstone ABA** (Phase 2.4, now the default, O(n)): world-frame spatial
  articulated-inertia recursion sharing the propagation/integration passes with the
  dense solver — backward pass eliminates child joint accelerations
  (`D = Sᵀ·IA·S` solves, fixed joints merged rigidly), forward pass substitutes
  top-down. Handles revolute/prismatic/spherical/fixed joints and branching trees.
  Parity-verified against the dense solver (analytic pendulum + mixed 6-DOF tree
  with motor and external force agree to ~1e-6/step). **Bugfix found by parity
  testing (pre-existing)**: the dense bias force `h` omitted the rotational
  `I·α_bias` term (only Coriolis `ω×(Iω)` was included); fixed and regression-tested.
  Note both solvers share the semi-implicit Euler integrator, which drifts ~7%
  energy over 2 s on a double pendulum at 1/480 s — measured, identical for both
  solvers, not ABA-introduced.
- **Link-vs-body collision** (Phase 2.4 one-way projection; Phase 2.6 two-way):
  optional per-link collision sphere; contacts resolved with sequential impulses
  in both directions — generalized impulse `M⁻¹Jᵀλ` on the articulation (dense
  mass matrix LU-factorized once per contacting step; accelerations still use
  the selected solver) and `−λ` on the body, with latched restitution
  (max-combined), sqrt-combined friction, Baumgarte bias (capped at 3 m/s —
  generalized coordinates amplify separation-velocity targets) and
  inverse-effective-mass position splits. A graze guard skips
  ill-conditioned contacts (e.g. sphere pole on a revolute link against a
  static body) whose generalized response would scale as `1/|J_n|` and inject
  energy; systems >256 DOF or with singular `M` fall back to the legacy
  one-way projection. Momentum/restitution-split and friction-drag tests
  validate the effective-mass path.
- Verified: pendulum period & energy conservation, double-pendulum energy,
  prismatic free-fall, motor tracking + limit clamping, spherical joint stability,
  mass-matrix symmetry/positivity.

## Phase 6 — GPU compute

- Jolt already ships a backend-agnostic `ComputeSystem` (Vulkan / DirectX 12 /
  Metal / WebGPU / CPU-compute) used by Hair. This cycle adds
  `ParticleComputeBackend` (`Jolt/Physics/Particles/ParticleComputeBackend.h`):
  an explicit backend selector (CPU/Vulkan/DX12/Metal/WebGPU/CUDA/HIP) with
  **truthful fallback reporting** — CUDA/HIP are extension points that currently
  fall back to the CPU reference backend with a reason string; GPU particle
  kernels are **not yet dispatched** and no GPU acceleration is claimed.
- CPU reference kernels (`ComputeDensitiesCPU`, DEM normal force) mirror the CPU
  solver algorithms exactly for future CPU/GPU parity tests.
- **Remaining work**: HLSL/SPIR-V particle kernels (density/force passes) behind
  `ComputeSystem`, CUDA/HIP backends implementing the same interface, and
  CPU/GPU benchmark comparison. The CPU path remains the reference/fallback.

## Optimisation, coupling & validation pass (mission Phase 4)

Environment audit first: the development sandbox has 2 vCPUs (x86_64) and
**no GPU device or shader/native compute toolchain** (no NVIDIA/AMD device,
no `nvcc`/`hipcc`/`glslangValidator`/`glslc`/`vulkaninfo`, no Vulkan ICDs).
Hardware GPU execution therefore remains **UNVERIFIED** throughout this pass;
`IsGPUActive()` stays false for the CPU and emulated-device backends.

- **4.1 Compute backend + kernels (TESTED, hardware UNVERIFIED).**
  `ParticleComputeBackend` gained `EParticleComputeBackend::EmulatedDevice`:
  an explicitly software device (`EmulatedDeviceBuffer` float-word staging
  with Upload/Download, host-memory kernels, labelled "not GPU hardware"
  everywhere). Flat-buffer kernels: `KernelSPHDensity`, `KernelSPHForce`,
  `KernelPBDDistance` (sequential Gauss-Seidel XPBD), `KernelFEMStress`
  (Neo-Hookean + corotational with polar decomposition, mirroring FEMBody
  sanitizers), `KernelFEMAssemble`, `KernelSDFSample`,
  `KernelParticleSDFPushOut`, plus a neighbour CSR builder that preserves
  grid visit order. `ParticleSystem::SelectComputeBackend` runs SPH density/
  force through the emulated device when selected (runtime choice, not
  serialized; CPU path default and unchanged). Embedded GLSL 450 reference
  sources for the density and SDF-sample kernels are provided as text only —
  verified NOT compiled or executed. Parity is to float rounding (identical
  summation order; ~1e-7 trajectory drift over 120 steps from cross-TU FMA
  contraction), explicitly **not** claimed bitwise. CUDA/HIP/GPU selections
  still fall back to CPU with reason strings.
- **4.2 FEM performance.** Corotational polar decomposition + Neo-Hookean
  stress rewritten on scalar 3x3 helpers (single-pass determinant +
  inverse-transpose shared; `Mat44::Inversed3x3` recomputed the determinant
  callers also need). Measured: scalar ≈ SIMD (NH 10^3 box ≈2.3–3.1 ms/step
  either way — no regression, no invented speedup); a per-iteration-rescaled
  Newton variant was implemented, measured 5x *slower* (wrong fixed point),
  and reverted. Elastic-force buffer is now a reused member scratch
  (explicitly zeroed; `Array::resize(size,value)` only fills new elements).
  Element stress+assembly parallelises over tet ranges with per-chunk force
  buffers (race-free, fixed reduction order) behind a work-estimate gate
  (`tets * (corotational ? 5 : 1) >= 8192`, because at 6000 tets NH assembly
  is faster sequential while corotational gains ~1.35–1.5x on 2 vCPUs).
  Parallel results are deterministic for a fixed job count (bit-identical
  across repeats) and match sequential to rounding level.
- **4.3 Zero-contact self-collision + spatial hash.** FEM self-collision now
  skips full probing passes while every vertex moved < thickness/16 since
  the last pass (missed penetration bounded by thickness/8, corrected at the
  next triggered pass; sustained contact keeps passes frequent). Overhead
  on the benchmark scene fell from ~4.0 to ~0.3–0.6 ms/step (6.5 → ~3.4
  ms/step total vs ~2.4–3.1 NH). `SpatialHashGrid::ForEachNeighbor` gained
  an exact cell-AABB rejection (cells entirely outside the search radius
  are skipped without iterating occupants): neighbour sweep −12% with
  **identical visit counts** (83,804,800) and trajectories. New validation:
  neighbour-set completeness vs brute force (random clouds incl. negative
  coordinates and exact cell-boundary points, 4 cell-size/radius combos,
  ~24k assertions), SPH sequential-vs-threaded **bitwise** determinism,
  self-collision skip-gate accounting + re-trigger on motion.
- **4.4 Articulation<->FEM coupling.** `ArticulatedFEMCoupler`
  (`Jolt/Physics/Articulation/ArticulatedFEMCoupler.{h,cpp}`): link collision
  spheres vs FEM vertices, sequential impulses (accumulated normal clamping,
  Baumgarte bias capped at 3 m/s, restitution above 1 m/s approach,
  Coulomb friction, graze guard — same constants as the link-vs-body solver).
  Two-way mode transfers momentum both ways (articulation via
  `M^-1 J^T lambda`); one-way `ArticulationDrivesFEM` leaves generalized
  velocities bit-identical (kinematic pusher). Backed by new public
  `ArticulatedSystem` helpers `GetLinkPointVelocity`,
  `GetLinkPointInverseMass`, `ApplyLinkImpulse` (cached dense mass-matrix
  LU keyed by generalized positions; the DOF world-FK was extracted from
  `ComputeMassMatrix` into `ComputeDOFWorldFK` as the single source of
  truth). Pinned/inverse-mass-0 FEM vertices are skipped; fixed-base link
  spheres act as static obstacles. Also fixed here (found by the new
  FEM<->SDF test): FEM ground/SDF projection now re-applies after XPBD
  volume projection, after self-collision, and after inversion recovery —
  previously XPBD/recovery could leave vertices inside the SDF/ground at
  end of substep for spawn-overlapping meshes.
- **4.5 Long-duration / stress / robustness.** 10 s SPH settle (bounded KE,
  density in range, damped to rest), 5 s FEM drop-and-settle (volume ratio
  0.99–1.00, zero inversions at rest, bulk speed ~0 with residual contact
  jitter), 10 s 12-link articulation chain (energy drift 0.008 J measured),
  plus empty-system stepping, zero-volume tet rejection, FEM 300 m/s launch
  clamping, single-particle ballistics, absurd pendulum kicks — all finite.
  Diagnosis recorded in the chain test: a violent wrapped-chain initial
  condition shows ~40% apparent energy loss in *both* articulation solvers
  identically (truncation error of the shared semi-implicit integrator under
  extreme motion), while a gentle IC conserves to 0.002% — not a solver bug.
- **4.6 Closeout.** Benchmark refreshed (below) and this section.

## Performance / benchmarks

`PerformanceTest/AdvancedPhysicsBenchmark.cpp` (CMake target
`AdvancedPhysicsBenchmark`, `TARGET_ADVANCED_BENCHMARK=ON`). Measured on this
machine (Intel Xeon 2.60 GHz, 2 vCPU sandbox VM, Release build). Reproduce with:

```
cmake -S Build -B build -DCMAKE_BUILD_TYPE=Release -DTARGET_ADVANCED_BENCHMARK=ON \
  -DTARGET_SAMPLES=OFF -DTARGET_VIEWER=OFF -DTARGET_HELLO_WORLD=OFF
cmake --build build --target AdvancedPhysicsBenchmark && ./build/AdvancedPhysicsBenchmark
```

| Scenario | Result |
|---|---|
| SPH 8000 particles, sequential | ≈145–161 ms/step across runs (30 steps @ 1/240 s incl. 4 substeps; shared-VM variance ±20%) |
| SPH 8000 particles, emulated-device backend | ≈127–135 ms/step (**host buffers, not GPU**; KE/avgRho identical to CPU) |
| SPH 8000 particles, 4-thread JobSystem | ≈89–99 ms/step (≈1.6x on 2 vCPUs) |
| Spatial hash grid (8000 particles): build / neighbour sweep | 0.24–0.33 ms/build (1000 cells) / 6.7–7.7 ms/sweep (83,804,800 visits — unchanged by the cell-AABB skip) |
| PBD cloth 32×32 (3906 constraints, 10 iters) | 0.71–0.79 ms/step |
| FEM box 10×10×10 NH (1331 verts, 6000 tets) | ≈2.3–3.1 ms/step |
| FEM box 16×16×16 (24576 tets): sequential / parallel assembly | 11.5 / 10.0 ms/step (same run) |
| FEM box corotational 10³: sequential / parallel | 9.6 / 7.0 ms/step (same run, ≈1.35x on 2 vCPUs; warm-started polar decomposition since Phase 5.1, was 11.1 / 8.2) |
| FEM box self-collision(0.05), 0 corrections | ≈3.2–3.6 ms/step (displacement gate; overhead ~0.3–0.6 vs NH, was ~4.0 pre-gate) |
| SDF sphere build (cell 0.04) | 7.5 ms, 7,086,244 B grid |
| SDF sample+gradient | ≈307 ns/query (200k queries) |
| SDF narrow-band (0.2): memory / sample+gradient | 2,723,840 B (38.4% of dense, 672,768 stored nodes) / ≈487 ns/query |
| Articulation 30-link chain: dense Jacobian / Featherstone ABA | 0.31 / 0.066 ms/step |
| Articulation 100-link chain: dense / ABA | 46.0 / 0.141 ms/step |
| Articulation 200-link chain: dense / ABA | 810 / 0.296 ms/step (O(n³) vs O(n) scaling confirmed) |
| Articulation<->FEM coupled step (pendulum + 125-vert block) | 0.178 ms/step (113 of 240 steps in contact) |

Performance notes / known costs: profiling (isolated grid micro-benchmark)
showed pure neighbour sweeps account for ~56% of SPH step cost, but mostly
candidate gathering (cache misses on SoA position reads), not cell lookups.
The grid was nevertheless rebuilt around a flat open-addressing cell table
(load ≤ 0.5) with an LSD radix-sort build (replacing two hash maps):
build 0.332 → 0.242 ms, sweep 7.80 → 7.05 ms, SPH step 167.6 → 144.8 ms
sequential (−14%) — with bitwise-identical neighbour sets and trajectories
(same visit counts and KE in the benchmark; all physics tests unchanged).
Further gains would need cell-major particle permutation (breaks index
stability), deferred. PBD/FEM/articulation costs above are single-threaded
reference numbers. Phase 4 additions: the
cell-AABB skip cuts the neighbour sweep a further ~12% at identical visit
counts; FEM parallel assembly is work-gated (small NH assemblies stay
sequential — measured faster); the self-collision displacement gate removes
most zero-contact probing overhead. Ratios quoted from same-run pairs are
the reliable signal on this shared VM (absolute times vary ±20% run to run);
the benchmark prints `hardware_concurrency()` and every row's physics
invariants (KE, avgRho, visit counts) so regressions are visible.

## Verification

- New tests: `UnitTests/Physics/AdvancedPhysicsTests.cpp` suites ParticleTests,
  FEMTests, SDFTests, ArticulationTests (Phase 1: kernels, hashing vs brute force,
  PBD chain/plane/SDF collision, SPH settling + momentum conservation, DEM
  push-apart, lifecycle, multithreaded parity, FEM rest-state stress-free /
  stretch stress / gravity+ground settling / pinning, SDF analytic+mesh sign &
  push-out, pendulum period+energy, double pendulum, prismatic fall, motor+limits,
  spherical stability, compute-backend fallback), plus SDFShapeTests (6),
  ParticleBodyCouplingTests (7), FEMBodyCouplingTests (5), ArticulationABATests (6)
  and AdvancedSerializationTests (4) from Phases 2.1–2.5, plus
  AdvancedRobustnessTests (4) and three two-way link-collision cases in
  ArticulationABATests (Phase 2.6).
- Phase 3 (advanced collision & deformables): exact non-convex↔SDF dispatch
  (5 new SDFShapeTests: compound, mesh, SDF↔SDF, plane, compound-body-on-SDF
  terrain), narrow-band SDF (6 new SDFTests + 1 SDFShape band case: saturated
  values, >4× memory saving at large padding, triangle builds, binary v2
  round-trip, v1 compat, invalid-data rejection), FEM corotational stress
  (objectivity: zero stress under rigid rotation; rigid-spin shape
  preservation; gravity sag), hybrid XPBD volume projection (single-tet
  expansion held at V0), FEM self-collision (approaching clusters never
  interpenetrate; control passes through), settings serialization.
- Phase 4 (optimisation/coupling/validation): emulated-device kernels with
  CPU parity (density vs O(n²) reference, full-trajectory tolerance,
  PBD/FEM/SDF kernel-vs-system agreement, backend selection honesty —
  `IsGPUActive()` false for CPU and emulated device); FEM scalar-stress +
  parallel-assembly parity and repeat determinism; spatial-hash
  neighbour completeness vs brute force (~24k assertions incl. boundary and
  negative-coordinate points); SPH threaded bitwise determinism;
  self-collision skip-gate accounting; ArticulationFEMCouplingTests (5:
  two-way momentum transfer vs controls, one-way bitwise-invariant
  articulation, resting contact without tunnelling vs pass-through control,
  pinned-vertex exclusion, FEM<->SDF spawn-overlap push-out);
  AdvancedStressTests (4: 10 s SPH, 5 s FEM, 10 s articulation chain,
  empty/degenerate/extreme-parameter robustness).
- Phase 5 (model fidelity & property validation): warm-started polar
  decomposition parity (stress vs cold start <1e-3, strictly fewer Newton
  iterations, stale-seed 120° rotation parity — `TestCorotationalWarmStart`);
  exact spherical-joint external force/torque mapping vs finite-difference
  point-Jacobian oracle (`TestSphericalExternalForceMapping`, fails ~10x on
  the pre-5.2 final-frame approximation); DEM Cundall–Strack tangential
  stick-slip (mu=0.5 sticks at the pole, mu<=0.05 slides off; oblique impact
  <1e-3 momentum error, kinetic energy dissipates — 2 new tests);
  `AdvancedRandomizedTests` (4 seeded sweeps: FEM volume/inversion
  invariants across materials incl. corotational mode, 480-step stability of
  random mixed-joint articulation chains, SPH momentum in zero-g, DEM
  bounded energy); exact per-triangle sub shape IDs/materials for Mesh vs
  SDF contacts (`TestMeshVsSDFPerTriangleMaterial`, both operand orders).
- Full suite (Debug and Release): **880 test cases, all passing**
  (Debug 1,094,919 / Release 1,097,224 assertions), no regressions in
  pre-existing tests.
- Phase 2.5: `ParticleSystem`, `FEMBody`, `SignedDistanceField` and
  `ArticulatedSystem` are `SerializableObject` + `RefTarget` types with RTTI
  registration in `RegisterTypes`, round-tripping through ObjectStream (Binary
  and Text). Primary state only is stored; derived scratch (prev-positions,
  densities, DOF tables, per-link states) is rebuilt lazily on first use
  (`EnsureBuffers`/`EnsureStructure` — ObjectStream has no post-load hook), and
  live pointers (physics systems, filters, velocity fields, SDF colliders) are
  re-attached by the caller after load. Tests verify exact state round-trips and
  step-parity between original and restored systems.
- Builds: Debug and Release, warnings-as-errors clean for new code.

## Phase 5 — model fidelity & property validation

Phase 5 closed the model-fidelity gaps left in the Phase-4 remaining-work
list, each with a discriminating test verified to fail on the previous
implementation:

- **5.1 Warm-started polar decomposition** (`3a0b5d9`): corotational FEM
  caches the previous substep's rotation per tet (`mWarmRot`, transient,
  never serialized) and seeds the scaled-Newton iteration with
  `X0 = F.sPartInverse(sym(R_prev^T F))`, SPD-gated (Sylvester) and accepted
  only when near-orthogonal (`||X^T X - I||_F^2 < 1`), cold start otherwise.
  The seed is intentionally *unscaled*: rescaling a near-orthogonal seed by
  gamma destroys it (measured regression 11.07 -> 16.38 ms/step sequential,
  reverted). Any SPD seed yields the exact polar factor, so a stale seed
  costs iterations only, never correctness. Release benchmark:
  corotational 11.07 -> 9.62 ms/step sequential, 8.22 -> 6.97 parallel
  (~13-15%); Neo-Hookean unchanged.
- **5.2 Exact spherical external force/torque mapping** (`5102d69`):
  `AddExternalForce`/`AddExternalTorque` previously used the final child
  frame for every DOF (exact only for single-axis revolute). They now use
  the per-sub-axis frames from `ComputeDOFWorldFK` (`tau = axis.F`
  prismatic, `tau = (axis x (p - joint)).F` rotational, `tau = axis.T`
  torque on rotational DOFs), gated to descendants-or-self with out-of-range
  link indices ignored. The oracle test integrates one tiny step and
  compares against `M^-1 J^T F` from the finite-difference point Jacobian
  and `ComputeMassMatrix`; the old code errs ~10x on spherical sub-axes.
- **5.3 DEM tangential stick-slip** (`0524f97`): Hertz normal contact plus
  Cundall-Strack tangential springs with tangent-plane transport of the
  accumulated tangential displacement, `kt = (2/3) kn`, normal-scaled
  damping, and a Coulomb clamp `|Ft| <= mu Fn` that rescales the stored
  history consistently. Pair history lives in an open-addressing table
  (key `(min<<32)|max`, load-gated growth, stale slots swept each step) and
  is transient state, never serialized. Contact enumeration `(i<j)` runs
  parallel by chunks with a deterministic merge; the force scatter is
  equal-and-opposite (pinned partners skipped). Tests: a particle dropped
  onto a fixed sphere at mu=0.5 sticks near the pole while mu=0.05/0 slide
  off; an oblique two-particle impact conserves momentum to <1e-3 and
  dissipates kinetic energy.
- **5.4 Seeded randomized property sweeps** (`3613731`):
  `AdvancedRandomizedTests` drives all four advanced systems with a local
  deterministic LCG (no `<random>` engine dependence): FEM volume-ratio /
  inversion-frequency invariants across random materials and both stress
  modes; 480-step finite-state and energy-boundedness checks on random
  mixed-joint articulation chains; SPH total-momentum conservation in zero
  gravity; DEM kinetic-energy boundedness over random particle clouds.
- **5.5 Exact Mesh-vs-SDF per-triangle IDs** (`c62dcf7`): the triangle-soup
  handler now shares one emission helper; when the partner is a `MeshShape`
  it walks the mesh tree through the new public `MeshShape::CollideTriangles`
  visitor (local vertices + exact per-triangle `SubShapeID`, per-triangle
  shape-filter checks), so contacts resolve per-triangle materials via
  `MeshShape::GetMaterial` in both operand orders. Other triangle-soup
  partners (HeightField, SoftBody, Plane) keep the whole-shape ID. The
  known approximations in the old remaining-work list (DEM tangential
  surrogate, spherical force mapping, SDF mesh materials) are thereby
  closed; randomized sweeps (5.4) also landed.

## Files

Created: `Jolt/Physics/Particles/ParticleSystem.{h,cpp}`,
`Jolt/Physics/Particles/ParticleBodyCoupler.{h,cpp}`,
`Jolt/Physics/Particles/ParticleComputeBackend.{h,cpp}`,
`Jolt/Physics/Deformable/FEMBody.{h,cpp}`,
`Jolt/Physics/SDF/SignedDistanceField.{h,cpp}`,
`Jolt/Physics/Collision/Shape/SDFShape.{h,cpp}`,
`Jolt/Physics/Articulation/ArticulatedSystem.{h,cpp}`,
`Jolt/Physics/Articulation/ArticulatedFEMCoupler.{h,cpp}`,
`UnitTests/Physics/AdvancedPhysicsTests.cpp`,
`PerformanceTest/AdvancedPhysicsBenchmark.cpp`, this document.
Modified: `Jolt/Jolt.cmake` (source list), `UnitTests/UnitTests.cmake`,
`Build/CMakeLists.txt` (benchmark target), `Jolt/RegisterTypes.cpp` (RTTI for
`SDFShapeSettings` and the four advanced systems).

## Remaining work (prioritised)

1. **GPU hardware execution** via existing `ComputeSystem` (Vulkan/DX12/Metal)
   and/or CUDA/HIP backends, with CPU/GPU parity tests and benchmarks. The
   emulated-device kernels (Phase 4.1) define the flat-buffer algorithms and
   parity tolerances; embedded GLSL references still need compilation against
   a real device/toolchain. Only when GPU hardware is available to measure —
   no GPU support is claimed today (the development sandbox has no GPU
   device, compiler toolchain, or Vulkan ICD; `IsGPUActive()` stays false
   for the CPU and emulated-device backends).
2. SPH cell-major particle permutation for cache locality (known to break
   index stability; needs an index-remapping layer at the API boundary).
3. Hierarchical/octree SDF storage for very large worlds (narrow-band block
   storage shipped in Phase 3.2 covers the common case).
4. Broader still: long-horizon (minute-scale) soak tests and cross-checks
   against published DEM/SPH reference data where available.

Closed in Phase 5: FEM warm-started polar decomposition (5.1), exact
spherical-joint external force/torque mapping (5.2), DEM tangential
stick-slip with Coulomb clamp (5.3), seeded randomized property sweeps
(5.4), and exact per-triangle materials for Mesh vs SDF contacts (5.5).
