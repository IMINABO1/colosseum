/* SPDX-License-Identifier: GPL-2.0-or-later */

/* Contacts, friction and joints from Bullet, for scripts/modules/atlas/mech/engine.py. Every other force
 * (gravity, drag, lift from a fluid, magnets) is worked out there and handed in at each step.
 * Lengths are in whatever unit the caller scaled to; poses are x y z, then the quaternion x y z w. */

#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <vector>

#include "BulletCollision/CollisionDispatch/btInternalEdgeUtility.h"
#include "btBulletDynamicsCommon.h"

#ifdef _WIN32
#  define API extern "C" __declspec(dllexport)
#else
#  define API extern "C" __attribute__((visibility("default")))
#endif

/* rest: the friction until it slips. */
struct Surface {
  double friction, bounce, rest;
};

/* A joint that is geared to a rotor. The rotor has its own inertia and friction, and turns at the joint's speed after the step.
 * Working out both in one row is exact; as rows of their own a heavy rotor and its friction would take thousands of rounds to agree. */
struct Rotor {
  double softness = 0; /* how much an impulse changes its speed */
  double rubs = 0;     /* the most its friction can do, as a force or torque */
  double own = 0;      /* the same for the joint */
  double low = 0, high = 0; /* with play: how much slower and faster the joint can go than the rotor before their teeth touch */
};

/* The speed at which a push that falls evenly with speed (push - speed * stiff) meets two dry frictions, each of which turns round at its own speed. */
static double settle(double push, double stiff, std::pair<double, double> one, std::pair<double, double> two)
{
  if (two.first < one.first) {
    std::swap(one, two);
  }
  double rub = -one.second - two.second;
  for (const auto &[turns, most] : {one, two}) {
    if ((push - rub) / stiff < turns) {
      break;
    }
    rub += 2 * most;
    if ((push - rub) / stiff <= turns) {
      return turns;
    }
  }
  return (push - rub) / stiff;
}

/* How fast the joint goes when its rotor can move a little by itself. goes and alone: how fast the rotor and the joint would go without each other or friction.
 * Here the frictions are impulses. */
static double with_play(const Rotor &r, double goes, double alone, double yields)
{
  const double rotor = settle(goes / r.softness, 1 / r.softness, {0, r.rubs}, {0, 0}), joint = settle(alone / yields, 1 / yields, {0, r.own}, {0, 0});
  if (joint - rotor >= r.low && joint - rotor <= r.high) {
    return joint;
  }
  const double apart = joint - rotor < r.low ? r.low : r.high;
  return settle((goes + apart) / r.softness + alone / yields, 1 / r.softness + 1 / yields, {apart, r.rubs}, {0, r.own});
}

static thread_local std::vector<Rotor> playing;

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
  btScalar change;
  if (row.m_frictionIndex > 0) {
    const btScalar alone = now - yields * had;
    change = btScalar((with_play(playing[row.m_frictionIndex - 1], row.m_rhsPenetration, alone, yields) - alone) / yields) - had;
  }
  else {
    change = slipping(most);
    if (now + yields * change < 0) {
      change = slipping(-most);
      if (now + yields * change > 0) {
        change = -now / yields;
      }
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
  void convertContacts(btPersistentManifold **manifolds, int count, const btContactSolverInfo &info) override;

  void convertJoints(btTypedConstraint **constraints, int count, const btContactSolverInfo &info) override
  {
    btSequentialImpulseConstraintSolver::convertJoints(constraints, count, info);
    setConstraintRowSolverGeneric(solve_row); /* Bullet picks its own again at the start of every step */
    playing.clear();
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
        Rotor r = found->second;
        r.rubs *= info.m_timeStep;
        r.own *= info.m_timeStep;
        row.m_friction = btScalar(r.rubs + r.own);
        row.m_frictionIndex = 0;
        if (r.low < r.high) {
          playing.push_back(r);
          row.m_frictionIndex = int(playing.size());
        }
      }
    }
  }
};

/* The flanks of two teeth. Without play they stay pressed together: at one place and along one direction the bodies move as fast as each other.
 * With play there is one flank that pushes a along ways[0], and one that pushes it back along ways[1], and between them the bodies move freely. */
class Teeth : public btTypedConstraint {
 public:
  btVector3 spot{0, 0, 0}, ways[2]{{0, 0, 1}, {0, 0, 1}};
  btScalar speeds[2]{0, 0};
  bool plays = false;

  Teeth(btRigidBody &a, btRigidBody &b) : btTypedConstraint(GEAR_CONSTRAINT_TYPE, a, b) {}

  void getInfo1(btConstraintInfo1 *info) override
  {
    info->m_numConstraintRows = plays ? 2 : 1;
    info->nub = 6 - info->m_numConstraintRows;
  }

  void getInfo2(btConstraintInfo2 *info) override
  {
    for (int k = 0; k < (plays ? 2 : 1); k++) {
      const btVector3 &way = ways[k];
      const btVector3 a = (spot - m_rbA.getCenterOfMassPosition()).cross(way), b = way.cross(spot - m_rbB.getCenterOfMassPosition());
      const int at = k * info->rowskip;
      for (int i = 0; i < 3; i++) {
        info->m_J1linearAxis[at + i] = way[i];
        info->m_J1angularAxis[at + i] = a[i];
        info->m_J2linearAxis[at + i] = -way[i];
        info->m_J2angularAxis[at + i] = b[i];
      }
      info->m_constraintError[at] = speeds[k];
      if (plays) {
        (k ? info->m_upperLimit : info->m_lowerLimit)[at] = 0;
      }
    }
  }

  void setParam(int, btScalar, int) override {}
  btScalar getParam(int, int) const override { return 0; }
};

/* Something fixed made of triangles, such as a scanned room, each with its own surface. It outlives the worlds it is in. */
struct Ground {
  std::vector<btScalar> corners;
  std::vector<int> triangles, surfaces;
  std::unique_ptr<btTriangleIndexVertexArray> mesh;
  std::unique_ptr<btBvhTriangleMeshShape> shape;
  btTriangleInfoMap edges;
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
  double creeps = 0; /* the speed around which friction falls from its value at rest to that of sliding */
};

/* Bullet's hook has no user pointer. Each thread steps one world at a time. */
static thread_local World *stepping = nullptr;

/* Friction falls smoothly while a contact begins to slide, as the Stribeck curve does. */
void RotorSolver::convertContacts(btPersistentManifold **manifolds, int count, const btContactSolverInfo &info)
{
  for (int i = 0; i < count; i++) {
    const btRigidBody *a = btRigidBody::upcast(manifolds[i]->getBody0()), *b = btRigidBody::upcast(manifolds[i]->getBody1());
    for (int k = 0; k < manifolds[i]->getNumContacts(); k++) {
      btManifoldPoint &c = manifolds[i]->getContactPoint(k);
      const Surface *met = static_cast<const Surface *>(c.m_userPersistentData);
      if (met && met->rest > met->friction && stepping) {
        const btVector3 v = a->getVelocityInLocalPoint(c.getPositionWorldOnA() - a->getCenterOfMassPosition()) - b->getVelocityInLocalPoint(c.getPositionWorldOnB() - b->getCenterOfMassPosition());
        const btScalar along = (v - c.m_normalWorldOnB * v.dot(c.m_normalWorldOnB)).length2();
        c.m_combinedFriction = btScalar(met->friction + (met->rest - met->friction) * std::exp(-along / (stepping->creeps * stepping->creeps)));
      }
    }
  }
  btSequentialImpulseConstraintSolver::convertContacts(manifolds, count, info);
}

static int surface_of(const btCollisionObjectWrapper *side, int triangle)
{
  const Ground *ground = static_cast<const Ground *>(side->getCollisionObject()->getUserPointer());
  return ground ? ground->surfaces[triangle] : side->getCollisionShape()->getUserIndex();
}

static bool contact_added(btManifoldPoint &point,
                          const btCollisionObjectWrapper *a, int part_a, int in_a,
                          const btCollisionObjectWrapper *b, int part_b, int in_b)
{
  /* Without this a wheel would trip over the seams between triangles that lie in one plane. Bullet always has the triangle second. */
  if (b->getCollisionObject()->getUserPointer()) {
    btAdjustInternalEdgeContacts(point, b, a, part_b, in_b, BT_TRIANGLE_CONCAVE_DOUBLE_SIDED);
  }
  int i = surface_of(a, in_a), k = surface_of(b, in_b);
  if (stepping) {
    stepping->met.insert({btMin(i, k), btMax(i, k)});
    auto hit = stepping->pairs.find({btMin(i, k), btMax(i, k)});
    if (hit != stepping->pairs.end()) {
      point.m_combinedFriction = hit->second.friction;
      point.m_combinedRestitution = hit->second.bounce;
      point.m_userPersistentData = &hit->second;
    }
  }
  return true;
}

static btTransform pose(const double *p)
{
  return btTransform(btQuaternion(p[3], p[4], p[5], p[6]).normalized(), btVector3(p[0], p[1], p[2]));
}

API World *ap_new(double bounce_above, double touching, double creeps)
{
  gContactAddedCallback = contact_added;
  gContactBreakingThreshold = touching;
  World *w = new World();
  w->creeps = creeps;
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

API void ap_pair(World *w, int a, int b, double friction, double bounce, double rest)
{
  w->pairs[{btMin(a, b), btMax(a, b)}] = {friction, bounce, rest};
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

/* corners: x y z each. triangles: three corners each, with one surface for each triangle. */
API Ground *ap_ground(int corners, const double *at, int triangles, const int *of, const int *surfaces, double margin)
{
  Ground *g = new Ground();
  g->corners.assign(at, at + 3 * size_t(corners));
  g->triangles.assign(of, of + 3 * size_t(triangles));
  g->surfaces.assign(surfaces, surfaces + triangles);
  g->mesh = std::make_unique<btTriangleIndexVertexArray>(triangles, g->triangles.data(), int(3 * sizeof(int)), corners, g->corners.data(), int(3 * sizeof(btScalar)));
  g->shape = std::make_unique<btBvhTriangleMeshShape>(g->mesh.get(), true);
  g->shape->setMargin(margin);
  btGenerateInternalEdgeInfo(g->shape.get(), &g->edges);
  return g;
}

/* Only once no world has it any more. */
API void ap_ground_free(Ground *g)
{
  delete g;
}

API int ap_stand(World *w, Ground *g, const double *at)
{
  const int body = add_body(w, g->shape.get(), 0, btVector3(0, 0, 0), pose(at));
  w->bodies[body]->setUserPointer(g);
  return body;
}

/* How far along each ray, from 0 to 1, the first thing is that belongs to body first or a later one; 2 when there is nothing. A ray is its start and its end. */
API void ap_rays(World *w, int first, int rays, const double *ends, double *out)
{
  for (int i = 0; i < rays; i++, ends += 6) {
    const btVector3 from(ends[0], ends[1], ends[2]), to(ends[3], ends[4], ends[5]);
    btTransform a(btQuaternion::getIdentity(), from), b(btQuaternion::getIdentity(), to);
    btCollisionWorld::ClosestRayResultCallback hit(from, to);
    for (size_t k = size_t(first); k < w->bodies.size(); k++) {
      btRigidBody *body = w->bodies[k].get();
      btVector3 low, high, normal;
      btScalar part = hit.m_closestHitFraction;
      body->getAabb(low, high);
      if (btRayAabb(from, to, low, high, part, normal)) {
        btCollisionWorld::rayTestSingle(a, b, body, body->getCollisionShape(), body->getWorldTransform(), hit);
      }
    }
    out[i] = hit.hasHit() ? hit.m_closestHitFraction : 2;
  }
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

/* The joint is geared to a rotor that would go on at this speed. rubs: the friction in it, own: in the joint.
 * low and high: how much faster than the rotor the joint may go over this step before the teeth between them touch, the same number when there is no play. */
API void ap_rotor(World *w, int joint, int direction, double speed, double softness, double rubs, double own, double low, double high)
{
  btGeneric6DofSpring2Constraint *j = w->joints[joint].get();
  j->enableMotor(direction, true);
  j->setTargetVelocity(direction, speed);
  j->setMaxMotorForce(direction, BT_LARGE_FLOAT);
  j->setParam(BT_CONSTRAINT_CFM, softness, direction);
  w->solver.rotors[j] = {softness, rubs, own, low, high};
}

/* Two bodies whose teeth mesh. They stop colliding with each other. */
API int ap_teeth(World *w, int a, int b)
{
  w->teeth.push_back(std::make_unique<Teeth>(*w->bodies[a], *w->bodies[b]));
  w->dynamics.addConstraint(w->teeth.back().get(), true);
  return int(w->teeth.size()) - 1;
}

/* Where the teeth touch, which way each of their two flanks pushes, and how much faster a goes that way than b.
 * With play, that is the least for the first flank and the most for the second; without, only the first counts, and it holds both ways. */
API void ap_mesh(World *w, int teeth, const double *spot, const double *ways, const double *speeds, int plays)
{
  Teeth *t = w->teeth[teeth].get();
  t->spot = btVector3(spot[0], spot[1], spot[2]);
  for (int k = 0; k < 2; k++, ways += 3) {
    t->ways[k] = btVector3(ways[0], ways[1], ways[2]);
    t->speeds[k] = speeds[k];
  }
  t->plays = plays;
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
