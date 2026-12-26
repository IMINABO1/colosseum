/* SPDX-License-Identifier: GPL-2.0-or-later */

/* Contacts, friction and joints from Bullet, for scripts/modules/atlas/mech/engine.py. Every other force
 * (gravity, drag, lift from a fluid, magnets) is worked out there and handed in at each step.
 * Lengths are in whatever unit the caller scaled to; poses are x y z, then the quaternion x y z w. */

#include <map>
#include <memory>
#include <set>
#include <vector>

#include "btBulletDynamicsCommon.h"

#ifdef _WIN32
#  define API extern "C" __declspec(dllexport)
#else
#  define API extern "C" __attribute__((visibility("default")))
#endif

struct Surface {
  double friction, bounce;
};

/* A joint that is geared to a rotor. The rotor has its own inertia and friction, and turns at the joint's speed after the step.
 * Working out both in one row is exact; as rows of their own a heavy rotor and its friction would take thousands of rounds to agree. */
struct Rotor {
  double softness = 0; /* how much an impulse changes its speed */
  double rubs = 0;     /* the most its friction can do, as a force or torque */
};

static btScalar solve_row(btSolverBody &a, btSolverBody &b, const btSolverConstraint &row)
{
  static const btSingleConstraintRowSolver usual = btSequentialImpulseConstraintSolver().getActiveConstraintRowSolverGeneric();
  if (row.m_cfm >= 0) {
    return usual(a, b, row);
  }
  /* m_rhs: how fast the joint went before. m_rhsPenetration: how fast the rotor would go on by itself. */
  const btScalar soft = -row.m_cfm, yields = 1 / row.m_jacDiagABInv, had = row.m_appliedImpulse, most = row.m_friction;
  const btScalar now = row.m_rhs + row.m_contactNormal1.dot(a.internalGetDeltaLinearVelocity()) + row.m_relpos1CrossNormal.dot(a.internalGetDeltaAngularVelocity()) +
                       row.m_contactNormal2.dot(b.internalGetDeltaLinearVelocity()) + row.m_relpos2CrossNormal.dot(b.internalGetDeltaAngularVelocity());
  const auto slipping = [&](btScalar rub) { return (row.m_rhsPenetration - soft * (had + rub) - now) / (yields + soft); };
  btScalar change = slipping(most);
  if (now + yields * change < 0) {
    change = slipping(-most);
    if (now + yields * change > 0) {
      change = -now / yields;
    }
  }
  row.m_appliedImpulse = had + change;
  a.internalApplyImpulse(row.m_contactNormal1 * a.internalGetInvMass(), row.m_angularComponentA, change);
  b.internalApplyImpulse(row.m_contactNormal2 * b.internalGetInvMass(), row.m_angularComponentB, change);
  return change * yields;
}

class RotorSolver : public btSequentialImpulseConstraintSolver {
 public:
  std::map<const btTypedConstraint *, Rotor> rotors;

 private:
  void convertJoints(btTypedConstraint **constraints, int count, const btContactSolverInfo &info) override
  {
    btSequentialImpulseConstraintSolver::convertJoints(constraints, count, info);
    setConstraintRowSolverGeneric(solve_row); /* Bullet picks its own again at the start of every step */
    for (int i = 0; i < m_tmpSolverNonContactConstraintPool.size() && !rotors.empty(); i++) {
      btSolverConstraint &row = m_tmpSolverNonContactConstraintPool[i];
      auto found = rotors.find(static_cast<const btTypedConstraint *>(row.m_originalContactPoint));
      if (row.m_cfm > 0 && found != rotors.end()) {
        const btSolverBody &a = m_tmpSolverBodyPool[row.m_solverBodyIdA], &b = m_tmpSolverBodyPool[row.m_solverBodyIdB];
        const btScalar before = row.m_contactNormal1.dot(a.m_linearVelocity + a.m_externalForceImpulse) + row.m_relpos1CrossNormal.dot(a.m_angularVelocity + a.m_externalTorqueImpulse) +
                                row.m_contactNormal2.dot(b.m_linearVelocity + b.m_externalForceImpulse) + row.m_relpos2CrossNormal.dot(b.m_angularVelocity + b.m_externalTorqueImpulse);
        row.m_rhsPenetration = before + row.m_rhs / row.m_jacDiagABInv;
        row.m_rhs = before;
        row.m_cfm = -btScalar(found->second.softness);
        row.m_friction = btScalar(found->second.rubs * info.m_timeStep);
      }
    }
  }
};

/* The flanks of two teeth, pressed together: at one place and along one direction the bodies move as fast as each other. */
class Teeth : public btTypedConstraint {
 public:
  btVector3 spot{0, 0, 0}, way{0, 0, 1};
  btScalar speed = 0;

  Teeth(btRigidBody &a, btRigidBody &b) : btTypedConstraint(GEAR_CONSTRAINT_TYPE, a, b) {}

  void getInfo1(btConstraintInfo1 *info) override
  {
    info->m_numConstraintRows = 1;
    info->nub = 5;
  }

  void getInfo2(btConstraintInfo2 *info) override
  {
    const btVector3 a = (spot - m_rbA.getCenterOfMassPosition()).cross(way), b = way.cross(spot - m_rbB.getCenterOfMassPosition());
    for (int i = 0; i < 3; i++) {
      info->m_J1linearAxis[i] = way[i];
      info->m_J1angularAxis[i] = a[i];
      info->m_J2linearAxis[i] = -way[i];
      info->m_J2angularAxis[i] = b[i];
    }
    info->m_constraintError[0] = speed;
  }

  void setParam(int, btScalar, int) override {}
  btScalar getParam(int, int) const override { return 0; }
};

struct World {
  btDefaultCollisionConfiguration config;
  btCollisionDispatcher dispatcher{&config};
  btDbvtBroadphase broadphase;
  RotorSolver solver;
  btDiscreteDynamicsWorld dynamics{&dispatcher, &broadphase, &solver, &config};
  std::vector<std::unique_ptr<btCollisionShape>> shapes;
  std::vector<std::unique_ptr<btRigidBody>> bodies;
  std::vector<std::unique_ptr<btGeneric6DofSpring2Constraint>> joints;
  std::vector<std::unique_ptr<btJointFeedback>> efforts;
  std::vector<std::unique_ptr<Teeth>> teeth;
  std::map<std::pair<int, int>, Surface> pairs;
  std::set<std::pair<int, int>> met;
};

/* Bullet's hook has no user pointer. Each thread steps one world at a time. */
static thread_local World *stepping = nullptr;

static bool contact_added(btManifoldPoint &point,
                          const btCollisionObjectWrapper *a, int, int,
                          const btCollisionObjectWrapper *b, int, int)
{
  int i = a->getCollisionShape()->getUserIndex(), k = b->getCollisionShape()->getUserIndex();
  if (stepping) {
    stepping->met.insert({btMin(i, k), btMax(i, k)});
    auto hit = stepping->pairs.find({btMin(i, k), btMax(i, k)});
    if (hit != stepping->pairs.end()) {
      point.m_combinedFriction = hit->second.friction;
      point.m_combinedRestitution = hit->second.bounce;
    }
  }
  return true;
}

static btTransform pose(const double *p)
{
  return btTransform(btQuaternion(p[3], p[4], p[5], p[6]).normalized(), btVector3(p[0], p[1], p[2]));
}

API World *ap_new(double bounce_above, double touching)
{
  gContactAddedCallback = contact_added;
  gContactBreakingThreshold = touching;
  World *w = new World();
  w->dynamics.setGravity(btVector3(0, 0, 0));
  btContactSolverInfo &info = w->dynamics.getSolverInfo();
  info.m_numIterations = 60;
  info.m_restitutionVelocityThreshold = bounce_above;
  /* Correct overlap through position alone, or a deep contact would throw the parts apart. */
  info.m_splitImpulse = true;
  info.m_splitImpulsePenetrationThreshold = 0;
  return w;
}

API void ap_free(World *w)
{
  for (auto &j : w->joints) {
    w->dynamics.removeConstraint(j.get());
  }
  for (auto &t : w->teeth) {
    w->dynamics.removeConstraint(t.get());
  }
  for (auto &b : w->bodies) {
    w->dynamics.removeRigidBody(b.get());
  }
  delete w;
}

API void ap_pair(World *w, int a, int b, double friction, double bounce)
{
  w->pairs[{btMin(a, b), btMax(a, b)}] = {friction, bounce};
}

static int add_body(World *w, btCollisionShape *shape, double mass, const btVector3 &inertia, const btTransform &at)
{
  /* A body that can't move but has an inertia would still give way to joints. */
  btRigidBody::btRigidBodyConstructionInfo info(mass, nullptr, shape, mass > 0 ? inertia : btVector3(0, 0, 0));
  info.m_startWorldTransform = at;
  auto body = std::make_unique<btRigidBody>(info);
  body->setCollisionFlags(body->getCollisionFlags() | btCollisionObject::CF_CUSTOM_MATERIAL_CALLBACK);
  body->setActivationState(DISABLE_DEACTIVATION);
  body->setFlags(BT_ENABLE_GYROSCOPIC_FORCE_IMPLICIT_BODY);
  body->setRestitution(1);
  body->setUserIndex(int(w->bodies.size()));
  w->dynamics.addRigidBody(body.get());
  w->bodies.push_back(std::move(body));
  return int(w->bodies.size()) - 1;
}

/* counts[i] points make hull i, in the body's own frame: centre of mass at the origin, principal axes. mass 0 can't move. */
API int ap_body(World *w, double mass, const double *inertia, const double *at, int hulls, const int *counts,
                const int *surfaces, const double *points, double margin)
{
  w->shapes.push_back(std::make_unique<btCompoundShape>());
  btCompoundShape *all = static_cast<btCompoundShape *>(w->shapes.back().get());
  for (int i = 0; i < hulls; i++) {
    auto hull = std::make_unique<btConvexHullShape>();
    for (int k = 0; k < counts[i]; k++, points += 3) {
      hull->addPoint(btVector3(points[0], points[1], points[2]), false);
    }
    hull->recalcLocalAabb();
    hull->initializePolyhedralFeatures();
    hull->setMargin(margin);
    hull->setUserIndex(surfaces[i]);
    all->addChildShape(btTransform::getIdentity(), hull.get());
    w->shapes.push_back(std::move(hull));
  }
  return add_body(w, all, mass, btVector3(inertia[0], inertia[1], inertia[2]), pose(at));
}

/* low and high hold three slides, then three turns. low > high leaves that one free, equal locks it. */
API int ap_joint(World *w, int a, int b, const double *in_a, const double *in_b, const double *low, const double *high, int collide)
{
  auto j = std::make_unique<btGeneric6DofSpring2Constraint>(*w->bodies[a], *w->bodies[b], pose(in_a), pose(in_b), RO_XYZ);
  for (int i = 0; i < 6; i++) {
    j->setLimit(i, low[i], high[i]);
    j->setParam(BT_CONSTRAINT_STOP_ERP, 0.4, i);
  }
  w->efforts.push_back(std::make_unique<btJointFeedback>());
  j->setJointFeedback(w->efforts.back().get());
  w->dynamics.addConstraint(j.get(), !collide);
  w->joints.push_back(std::move(j));
  return int(w->joints.size()) - 1;
}

/* The joint pushes along one of its directions towards a speed, never harder than most. Speed 0 is dry friction, or a brake. */
API void ap_motor(World *w, int joint, int direction, double speed, double most)
{
  btGeneric6DofSpring2Constraint *j = w->joints[joint].get();
  j->enableMotor(direction, most > 0);
  j->setTargetVelocity(direction, speed);
  j->setMaxMotorForce(direction, most);
  j->setParam(BT_CONSTRAINT_CFM, 0, direction);
  w->solver.rotors.erase(j);
}

/* The joint is geared to a rotor that would go on at this speed. rubs: the friction in it, and in the joint. */
API void ap_rotor(World *w, int joint, int direction, double speed, double softness, double rubs)
{
  btGeneric6DofSpring2Constraint *j = w->joints[joint].get();
  j->enableMotor(direction, true);
  j->setTargetVelocity(direction, speed);
  j->setMaxMotorForce(direction, BT_LARGE_FLOAT);
  j->setParam(BT_CONSTRAINT_CFM, softness, direction);
  w->solver.rotors[j] = {softness, rubs};
}

/* Two bodies whose teeth mesh. They stop colliding with each other. */
API int ap_teeth(World *w, int a, int b)
{
  w->teeth.push_back(std::make_unique<Teeth>(*w->bodies[a], *w->bodies[b]));
  w->dynamics.addConstraint(w->teeth.back().get(), true);
  return int(w->teeth.size()) - 1;
}

/* Where the teeth touch, which way they push, and how much faster a goes that way than b. */
API void ap_mesh(World *w, int teeth, const double *spot, const double *way, double speed)
{
  Teeth *t = w->teeth[teeth].get();
  t->spot = btVector3(spot[0], spot[1], spot[2]);
  t->way = btVector3(way[0], way[1], way[2]);
  t->speed = speed;
}

/* How hard the teeth pushed a along that way over the last step, times the step. */
API double ap_pushed(World *w, int teeth)
{
  return w->teeth[teeth]->getAppliedImpulse();
}

/* The two have come apart, and can hit each other again. */
API void ap_part(World *w, int teeth)
{
  w->dynamics.removeConstraint(w->teeth[teeth].get());
}

/* The force and the torque about its centre of mass that a joint put on its second body over the last step. */
API void ap_effort(World *w, int joint, double *out)
{
  const btJointFeedback &f = *w->efforts[joint];
  for (int i = 0; i < 3; i++) {
    out[i] = f.m_appliedForceBodyB[i];
    out[i + 3] = f.m_appliedTorqueBodyB[i];
  }
}

/* 13 numbers a body: pose, velocity of the centre of mass, turning speed. */
API void ap_state(World *w, double *out)
{
  for (auto &b : w->bodies) {
    const btTransform &t = b->getWorldTransform();
    const btQuaternion q = t.getRotation();
    const btVector3 &p = t.getOrigin(), &v = b->getLinearVelocity(), &s = b->getAngularVelocity();
    const double all[13] = {p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w(), v.x(), v.y(), v.z(), s.x(), s.y(), s.z()};
    out = std::copy(all, all + 13, out);
  }
}

API void ap_velocity(World *w, int body, const double *v)
{
  w->bodies[body]->setLinearVelocity(btVector3(v[0], v[1], v[2]));
  w->bodies[body]->setAngularVelocity(btVector3(v[3], v[4], v[5]));
}

/* loads: force on the centre of mass, then torque, six numbers a body. */
API void ap_step(World *w, const double *loads, double dt)
{
  for (auto &b : w->bodies) {
    if (!b->isStaticObject()) {
      b->applyCentralForce(btVector3(loads[0], loads[1], loads[2]));
      b->applyTorque(btVector3(loads[3], loads[4], loads[5]));
    }
    loads += 6;
  }
  stepping = w;
  w->dynamics.stepSimulation(dt, 0);
  stepping = nullptr;
}

/* Pairs of surfaces that have touched so far. Returns how many there are. */
API int ap_met(World *w, int room, int *who)
{
  int n = 0;
  for (const auto &p : w->met) {
    if (n < room) {
      who[2 * n] = p.first;
      who[2 * n++ + 1] = p.second;
    }
  }
  return n;
}

/* Every spot where two bodies push on each other: both bodies and the hull of each, then the place, the direction
 * from the second to the first, and the impulse over the last step. Returns how many there are. */
API int ap_contacts(World *w, int room, int *who, double *what)
{
  int n = 0;
  for (int i = 0; i < w->dispatcher.getNumManifolds(); i++) {
    const btPersistentManifold *m = w->dispatcher.getManifoldByIndexInternal(i);
    for (int k = 0; k < m->getNumContacts(); k++) {
      const btManifoldPoint &c = m->getContactPoint(k);
      if (c.getAppliedImpulse() <= 0 || n == room) {
        continue;
      }
      const btVector3 &p = c.getPositionWorldOnB(), &d = c.m_normalWorldOnB;
      const int ids[4] = {m->getBody0()->getUserIndex(), m->getBody1()->getUserIndex(), c.m_index0, c.m_index1};
      const double all[7] = {p.x(), p.y(), p.z(), d.x(), d.y(), d.z(), c.getAppliedImpulse()};
      std::copy(ids, ids + 4, who + 4 * n);
      std::copy(all, all + 7, what + 7 * n++);
    }
  }
  return n;
}
