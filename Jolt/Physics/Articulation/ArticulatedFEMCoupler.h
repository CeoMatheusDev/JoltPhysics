// Jolt Physics Library (https://github.com/CeoMatheusDev/JoltPhysics)
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Physics/Articulation/ArticulatedSystem.h>
#include <Jolt/Physics/Deformable/FEMBody.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h> // Ref<SphereShape> member in ArticulatedSystem.h

JPH_NAMESPACE_BEGIN

/// Direction of articulation <-> FEM velocity coupling.
enum class EArticulatedFEMCouplingDirection
{
	TwoWay,				///< Equal-and-opposite impulses: FEM vertices push the
						///< articulation (through M^-1 J^T) and link spheres push
						///< FEM vertices. Linear/angular momentum transfer is
						///< consistent (action = -reaction at the contact point).
	ArticulationDrivesFEM, ///< One-way kinematic: link motion drives FEM vertices,
						///< but the articulation receives no impulse (its generalized
						///< velocities are left untouched, bit-identical).
};

/// Impulse coupling between an ArticulatedSystem and an FEMBody.
///
/// Collision detection approximates each articulation link that has
/// mCollisionRadius > 0 (see ArticulatedLink) by its world-space collision
/// sphere, and each FEM vertex by a point (optionally a sphere of
/// Settings::mVertexRadius). A contact exists when a vertex penetrates a
/// link sphere; the contact point on the link is the sphere surface point
/// along the center-to-vertex axis.
///
/// Contacts are solved with sequential impulses (mirroring the constants
/// and graze guard of ArticulatedSystem's link-vs-body solver):
///  - normal impulses with accumulation clamping, Baumgarte penetration
///    recovery (capped) and restitution above an approach-speed threshold,
///  - Coulomb-clamped friction impulses,
///  - full articulation effective mass (dir^T J M^-1 J^T dir with a cached
///    dense mass-matrix LU) plus the FEM vertex inverse mass,
///  - impulses applied equal-and-opposite (FEM vertex velocity += lambda *
///    invMass along +normal; articulation impulse -lambda along normal at
///    the contact point), so no hidden energy is injected: restitution is
///    clamped to [0,1] and separation velocity targets are capped.
///
/// Resolution is velocity-level only (no positional projection on either
/// side): penetration is recovered through the Baumgarte bias over
/// subsequent steps, like the FEM body's own rigid-body coupling.
///
/// Pinned FEM vertices and vertices with inverse mass 0 are skipped
/// (they neither receive impulses nor push the articulation). Link 0
/// (fixed base) spheres act as static obstacles that still push FEM.
///
/// Workflow: step both systems first, then call Resolve() once per step
/// (outside their Step calls), using the same delta time as the FEM step:
///
///     articulation.Step(dt);
///     fem.Step(dt);
///     coupler.Resolve(articulation, fem, dt);
///
/// Detection is O(numLinks * numVertices); the mass-matrix LU is cached
/// inside ArticulatedSystem while generalized positions are unchanged.
class JPH_EXPORT ArticulatedFEMCoupler : public NonCopyable
{
public:
	JPH_OVERRIDE_NEW_DELETE

	struct Settings
	{
		EArticulatedFEMCouplingDirection mDirection = EArticulatedFEMCouplingDirection::TwoWay;
		float			mRestitution = 0.0f;		///< Coefficient of restitution, clamped to [0, 1]
		float			mFriction = 0.3f;		///< Coulomb friction coefficient
		float			mVertexRadius = 0.0f;	///< FEM vertices are spheres of this radius (point = 0)
		uint			mIterations = 2;			///< Sequential impulse iterations per Resolve
	};

						ArticulatedFEMCoupler() = default;

	void				SetSettings(const Settings &inSettings) { mSettings = inSettings; }
	const Settings &	GetSettings() const { return mSettings; }

	/// Resolve all link-sphere/FEM-vertex contacts for this step.
	/// Returns the number of active contacts solved.
	uint				Resolve(ArticulatedSystem &inArticulation, FEMBody &inFEM, float inDeltaTime);

	/// Number of active contacts solved by the last Resolve().
	uint				GetLastContactCount() const { return mLastContactCount; }

private:
	Settings			mSettings;
	uint				mLastContactCount = 0;
};

JPH_NAMESPACE_END
