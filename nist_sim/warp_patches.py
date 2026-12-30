"""Two corrections that make MuJoCo Warp 3.11.0 behave like MuJoCo on the CPU. Both are set before a simulation is built.

`fix_free_bodies`: the `implicitfast` integrator of MuJoCo Warp leaves out the velocity derivative of the gyroscopic force of a free body, so
the spin of a thin, light part grows without limit. Here the 6 x 6 block of a free body is solved with the full derivative, as on the CPU:

    (M66 + dt D + dt dbias/dqvel) qacc6 = (M qacc)6

    f_lin = R m w x (w x c),     f_rot = w x (I w) + m c x (w x (w x c))        c, I: centre of mass and inertia in the body frame
    d/dw[w x (w x c)] = w c^T + (w.c) Id - 2 c w^T,      d/dw[w x (I w)] = [w]x I - [I w]x

`clean_box_contacts`: when two boxes barely touch, MuJoCo Warp now and then returns a contact point with an overlap of several millimetres
that does not exist. MuJoCo on the CPU removes such points after the same calculation; so does this.
"""
from __future__ import annotations

import warp as wp
from mujoco_warp._src import collision_primitive as _cp
from mujoco_warp._src import forward as _fwd
from mujoco_warp._src import math as _mjmath
from mujoco_warp._src.types import MJ_MAXVAL as _MAXVAL
from mujoco_warp._src.types import GeomType, IntegratorType, vec5


@wp.func
def _skew(v: wp.vec3) -> wp.mat33:
    return wp.mat33(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0)


@wp.kernel
def _free_body_implicit(
    opt_timestep: wp.array(dtype=float),
    nbody: int,
    jnt_type: wp.array(dtype=int),
    body_rootid: wp.array(dtype=int),
    body_dofnum: wp.array(dtype=int),
    jnt_bodyid: wp.array(dtype=int),
    jnt_dofadr: wp.array(dtype=int),
    body_mass: wp.array2d(dtype=float),
    body_ipos: wp.array2d(dtype=wp.vec3),
    body_iquat: wp.array2d(dtype=wp.quat),
    body_inertia: wp.array2d(dtype=wp.vec3),
    dof_armature: wp.array2d(dtype=float),
    dof_damping: wp.array2d(dtype=float),
    xmat: wp.array2d(dtype=wp.mat33),
    qvel: wp.array2d(dtype=float),
    Ma: wp.array2d(dtype=float),
    qacc: wp.array2d(dtype=float),
):
    worldid, j = wp.tid()
    if jnt_type[j] != 0:          # mjJNT_FREE
        return
    b = jnt_bodyid[j]
    if body_dofnum[b] != 6:
        return
    # the 6x6 block is decoupled only if no descendant of this (root) body has dofs
    for b2 in range(nbody):
        if b2 != b and body_rootid[b2] == b and body_dofnum[b2] > 0:
            return
    a = jnt_dofadr[j]
    dt = opt_timestep[worldid % opt_timestep.shape[0]]
    m = body_mass[worldid % body_mass.shape[0], b]
    c = body_ipos[worldid % body_ipos.shape[0], b]
    Ri = _mjmath.quat_to_mat(body_iquat[worldid % body_iquat.shape[0], b])
    Id = body_inertia[worldid % body_inertia.shape[0], b]
    I = Ri @ wp.diag(Id) @ wp.transpose(Ri)
    R = xmat[worldid, b]
    w = wp.vec3(qvel[worldid, a + 3], qvel[worldid, a + 4], qvel[worldid, a + 5])
    eye = wp.identity(3, dtype=float)
    Sc = _skew(c)
    Dw = wp.outer(w, c) + wp.dot(w, c) * eye - 2.0 * wp.outer(c, w)
    aw = worldid % dof_armature.shape[0]
    dw = worldid % dof_damping.shape[0]
    dl = wp.vec3(dof_armature[aw, a] + dt * dof_damping[dw, a], dof_armature[aw, a + 1] + dt * dof_damping[dw, a + 1],
                 dof_armature[aw, a + 2] + dt * dof_damping[dw, a + 2])
    da = wp.vec3(dof_armature[aw, a + 3] + dt * dof_damping[dw, a + 3],
                 dof_armature[aw, a + 4] + dt * dof_damping[dw, a + 4],
                 dof_armature[aw, a + 5] + dt * dof_damping[dw, a + 5])
    A11 = m * eye + wp.diag(dl)
    A12 = -m * (R @ Sc) + dt * m * (R @ Dw)
    A21 = m * (Sc @ wp.transpose(R))
    A22 = I + m * (wp.dot(c, c) * eye - wp.outer(c, c)) + wp.diag(da) \
        + dt * (_skew(w) @ I - _skew(I @ w) + m * (Sc @ Dw))
    r1 = wp.vec3(Ma[worldid, a], Ma[worldid, a + 1], Ma[worldid, a + 2])
    r2 = wp.vec3(Ma[worldid, a + 3], Ma[worldid, a + 4], Ma[worldid, a + 5])
    A11i = wp.inverse(A11)
    S = A22 - A21 @ A11i @ A12
    x2 = wp.inverse(S) @ (r2 - A21 @ (A11i @ r1))
    x1 = A11i @ (r1 - A12 @ x2)
    for i in range(3):
        qacc[worldid, a + i] = x1[i]
        qacc[worldid, a + 3 + i] = x2[i]


def _advance_patched(m, d, qacc, qvel=None):
    if m.opt.integrator == IntegratorType.IMPLICITFAST:
        if m.njnt:
            wp.launch(_free_body_implicit, dim=(d.nworld, m.njnt),
                      inputs=[m.opt.timestep, m.nbody, m.jnt_type, m.body_rootid, m.body_dofnum, m.jnt_bodyid,
                              m.jnt_dofadr, m.body_mass, m.body_ipos, m.body_iquat, m.body_inertia, m.dof_armature,
                              m.dof_damping, d.xmat, d.qvel, d.efc.Ma],
                      outputs=[qacc])
    return _ORIG_ADVANCE(m, d, qacc, qvel)


_ORIG_ADVANCE = _fwd._advance


def fix_free_bodies() -> None:
    _fwd._advance = _advance_patched


_REMOVE_RATIO = 1.01          # mjc_BoxBox kRemoveRatio
_BOX_BOX = (GeomType.BOX, GeomType.BOX)
_ORIG_BOX_BOX = _cp._PRIMITIVE_COLLISIONS[_BOX_BOX]


@wp.func
def _outside_box(point: wp.vec3, pos: wp.vec3, mat: wp.mat33, size: wp.vec3) -> int:
    """mju_outsideBox: 1 outside the box inflated by the ratio, -1 inside the deflated box, 0 in between."""
    v = wp.transpose(mat) @ (point - pos)
    if wp.abs(v[0]) > size[0] * _REMOVE_RATIO or wp.abs(v[1]) > size[1] * _REMOVE_RATIO \
            or wp.abs(v[2]) > size[2] * _REMOVE_RATIO:
        return 1
    if wp.abs(v[0]) < size[0] / _REMOVE_RATIO and wp.abs(v[1]) < size[1] / _REMOVE_RATIO \
            and wp.abs(v[2]) < size[2] / _REMOVE_RATIO:
        return -1
    return 0


@wp.func
def box_box_clean(p1: wp.vec3, R1: wp.mat33, s1: wp.vec3, p2: wp.vec3, R2: wp.mat33, s2: wp.vec3, margin: float):
    """MuJoCo Warp's box_box followed by the clean-up of CPU MuJoCo's mjc_BoxBox. Removed points get dist MJ_MAXVAL."""
    dist, pos, normal = _cp.box_box(p1, R1, s1, p2, R2, s2, margin)
    m = wp.vec3(margin, margin, margin)
    for i in range(8):
        if dist[i] < _MAXVAL:
            o1 = _outside_box(pos[i], p1, R1, s1 + m)
            o2 = _outside_box(pos[i], p2, R2, s2 + m)
            if (o1 == 1 and o2 != -1) or (o2 == 1 and o1 != -1):
                dist[i] = _MAXVAL
    for i in range(7):
        for j in range(i + 1, 8):
            if dist[i] < _MAXVAL and dist[j] < _MAXVAL and pos[i][0] == pos[j][0] and pos[i][1] == pos[j][1] \
                    and pos[i][2] == pos[j][2]:
                dist[i] = _MAXVAL
    return dist, pos, normal


@wp.func
def _box_box_wrapper_clean(
    naconmax_in: int, box1: _cp.Geom, box2: _cp.Geom, worldid: int, margin: float, gap: float, condim: int,
    friction: vec5, solref: wp.vec2, solreffriction: wp.vec2, solimp: vec5, geoms: wp.vec2i, pairid: wp.vec2i,
    contact_dist_out: wp.array(dtype=float), contact_pos_out: wp.array(dtype=wp.vec3),
    contact_frame_out: wp.array(dtype=wp.mat33), contact_includemargin_out: wp.array(dtype=float),
    contact_friction_out: wp.array(dtype=vec5), contact_solref_out: wp.array(dtype=wp.vec2),
    contact_solreffriction_out: wp.array(dtype=wp.vec2), contact_solimp_out: wp.array(dtype=vec5),
    contact_dim_out: wp.array(dtype=int), contact_geom_out: wp.array(dtype=wp.vec2i),
    contact_efc_address_out: wp.array2d(dtype=int), contact_worldid_out: wp.array(dtype=int),
    contact_type_out: wp.array(dtype=int), contact_geomcollisionid_out: wp.array(dtype=int),
    nacon_out: wp.array(dtype=int),
):
    """MuJoCo Warp's box_box_wrapper with box_box_clean."""
    dist, pos, normal = box_box_clean(box1.pos, box1.rot, box1.size, box2.pos, box2.rot, box2.size, margin)
    for i in range(8):
        _cp.write_contact(
            naconmax_in, i, dist[i], pos[i], _cp.make_frame(normal[i]), margin, gap, condim, friction, solref,
            solreffriction, solimp, geoms, pairid, worldid, contact_dist_out, contact_pos_out, contact_frame_out,
            contact_includemargin_out, contact_friction_out, contact_solref_out, contact_solreffriction_out,
            contact_solimp_out, contact_dim_out, contact_geom_out, contact_efc_address_out, contact_worldid_out,
            contact_type_out, contact_geomcollisionid_out, nacon_out)


def clean_box_contacts(on: bool) -> None:
    _cp._PRIMITIVE_COLLISIONS[_BOX_BOX] = _box_box_wrapper_clean if on else _ORIG_BOX_BOX
    for name in ("_PRIMITIVE_COLLISION_TYPES", "_PRIMITIVE_COLLISION_FUNC"):        # lists MuJoCo Warp fills on first use
        if hasattr(_cp, name):
            getattr(_cp, name).clear()
