"""The reBot Arm B601-DM for the simulator, made from Seeed's own model (thirdparty/reBot-DevArm, downloaded by setup.sh).

Kinematics, inertias and visual meshes are Seeed's. Added here, because the source has none: position servos with torque limits, collision
shapes of the arm (convex hulls of the collision meshes) and flat pads on the inner faces of the fingers.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from assembly_policy.sim.scene import ARM, ENV, GRIP, PART, _add

from .robots import ROOT

SOURCE = ROOT / "thirdparty/reBot-DevArm/Rebot_Arm_description/DM"
MESHES = SOURCE / "meshes"
BASE_POS = "0.24 0 0"                         # robot base on the table (m); the board centre is at x = 0.5
LINKS = [f"link{i}" for i in range(1, 7)]
KP = (48.1, 98.9, 75.5, 17.9, 7.95, 4.21)     # servo gains
KD = (4.81, 9.89, 7.55, 1.79, 0.795, 0.421)
TORQUE = (27.0, 27.0, 27.0, 7.0, 7.0, 7.0)    # Nm
TCP_X = -0.010                                # tool centre point: 10 mm behind the fingertips
PAD, RECESS = 0.002, 0.001                    # pad thickness; the finger hulls lie this far behind the pad faces (m)
# finger segments: name, collision mesh, pad (x from, x to, half height)
SEGMENTS = (("front", "mujoco_collision/{}_finger_front.stl", (-0.0300, 0.0, 0.0105)),
            ("mid", "mujoco_collision/{}_finger_mid.stl", (-0.0490, -0.0300, 0.0165)),
            ("rear", "mujoco_collision/{}_finger_rear.stl", (-0.0648, -0.0490, 0.0196)))
BOXES = ("shared/colored_{}_finger_carriage_grey.stl", "shared/colored_{}_finger_travel_stop_yellow.stl")


def _quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


TCP_QUAT = _quat([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])          # z: approach, y: closing direction


def _bounds(path):
    """Corners of a mesh's bounding box in the frame of its file."""
    spec = mujoco.MjSpec()
    spec.add_mesh(name="m", file=str(path))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m")
    m = spec.compile()
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[0])
    v = m.mesh_vert @ R.reshape(3, 3).T + m.geom_pos[0]
    return v.min(0), v.max(0)


def elements(physics, visual):
    """The robot's parts of the scene: {section: elements}. physics: the contact settings of the task."""
    src = ET.parse(SOURCE / "mjcf/rebotarm_b601_colored.xml").getroot()
    assets, materials = [], set()
    base = src.find(".//body[@name='base_link']")
    base.attrib.update(name="rebot_base", pos=BASE_POS)
    rename = {"end_link": "hand", "finger_left_link": "left_finger", "finger_right_link": "right_finger"}
    for body in base.iter("body"):
        body.set("name", rename.get(body.get("name"), body.get("name")))
        j = body.find("joint")
        if j is not None and j.get("type") == "hinge":
            j.attrib.update(damping="0.8", armature="0.01")
        for e in list(body):
            if e.tag == "site" or (e.tag == "geom" and (not visual or e.get("name", "").endswith("_collision"))):
                body.remove(e)
            elif e.tag == "geom":                                   # looks only: no contact, no mass
                e.attrib.pop("mass", None)
                materials.add(e.get("material", ""))
                e.attrib.update(contype="0", conaffinity="0", group="2", density="0", mesh="look_" + e.get("mesh"))
                if e.get("material"):
                    e.set("material", "look_" + e.get("material"))
    if visual:
        used = {g.get("mesh") for g in base.iter("geom")}
        assets += [ET.Element("mesh", name="look_" + m.get("name"), file=str(MESHES / m.get("file")))
                   for m in src.find("asset").findall("mesh") if "look_" + m.get("name") in used]
        urdf = ET.parse(SOURCE / "urdf/ReBot_Arm_DM.urdf").getroot()        # the colours are only in the URDF
        colour = {m.get("name") + "_mat": m.find("color").get("rgba") for m in urdf.findall("material") if m.find("color") is not None}
        for m in src.find("asset").findall("material"):
            if m.get("name") in materials:
                if not m.get("rgba") and m.get("name") in colour:
                    m.set("rgba", colour[m.get("name")])
                m.set("name", "look_" + m.get("name"))
                assets.append(m)
    bodies = {b.get("name"): b for b in base.iter("body")}

    def mesh(name, file):
        assets.append(ET.Element("mesh", name=name, file=str(MESHES / file), maxhullvert="48"))
        return name

    arm = dict(contype=ARM, conaffinity=ENV | PART, condim=3, friction=physics.env_friction, group=3)
    grip = dict(arm, contype=GRIP)
    pad = dict(contype=GRIP, conaffinity=ENV | PART, condim=4, priority=2, friction=physics.finger_friction, solref=physics.solref,
               solimp=physics.solimp, group=3)
    _add(base, "geom", name="rebot_base_c", type="mesh", mesh=mesh("c_base", "collision/base_link.STL"), **arm)
    for b in LINKS:
        _add(bodies[b], "geom", name=b + "_c", type="mesh", mesh=mesh("c_" + b, f"collision/{b}.STL"), **arm)
        bodies[b].set("gravcomp", "1")
    hand = bodies["hand"]
    hand.set("gravcomp", "1")
    _add(hand, "geom", name="palm_c", type="mesh", mesh=mesh("c_palm", "collision/gripper_base.stl"), **grip)
    _add(hand, "site", name="tcp", pos=[TCP_X, 0, 0], quat=TCP_QUAT, size=[0.002], group=4)
    for side, sign, joint in (("left", 1.0, "finger_joint1"), ("right", -1.0, "finger_joint2")):
        finger = bodies[side + "_finger"]
        j = finger.find("joint")
        j.attrib.clear()
        j.attrib.update(name=joint, type="slide", axis=f"0 {sign:g} 0", range="0 0.05", damping=str(physics.finger_damping), armature="0.1",
                        solreflimit="0.005 1", solimplimit="0.99 0.9999 0.001")
        for name, file, (x0, x1, half) in SEGMENTS:
            _add(finger, "geom", name=f"{side}_{name}_c", type="mesh", pos=[0, sign * RECESS, 0], mesh=mesh(f"c_{side}_{name}", file.format(side)), **grip)
            _add(finger, "geom", name=f"{side}_{name}_pad", type="box", size=[(x1 - x0) / 2, PAD / 2, half], pos=[(x0 + x1) / 2, sign * PAD / 2, 0], **pad)
        for k, file in enumerate(BOXES):
            lo, hi = _bounds(MESHES / file.format(side))
            _add(finger, "geom", name=f"{side}_box{k}_c", type="box", size=(hi - lo) / 2, pos=(hi + lo) / 2, **grip)
    # the two fingers move together, driven by one servo
    tendon, equality, actuator, contact = (ET.Element(t) for t in ("tendon", "equality", "actuator", "contact"))
    split = _add(tendon, "fixed", name="split")
    for j in ("finger_joint1", "finger_joint2"):
        _add(split, "joint", joint=j, coef=0.5)
    _add(equality, "joint", joint1="finger_joint1", joint2="finger_joint2", solimp="0.95 0.99 0.001", solref="0.005 1")
    for i, b in enumerate(LINKS):
        _add(actuator, "general", name=f"actuator{i + 1}", joint=f"joint{i + 1}", gainprm=KP[i], biasprm=f"0 {-KP[i]} {-KD[i]}",
             forcerange=f"{-TORQUE[i]} {TORQUE[i]}", ctrlrange=bodies[b].find("joint").get("range"), biastype="affine")
    _add(actuator, "general", name="actuator7", tendon="split", ctrlrange="-0.01 0.04", gainprm=physics.gripper_kp,
         biasprm=f"0 {-physics.gripper_kp} {-physics.gripper_kv}", forcerange=f"{-physics.gripper_force} {physics.gripper_force}", biastype="affine")
    _add(contact, "exclude", body1="rebot_base", body2="link1")
    _add(contact, "exclude", body1="left_finger", body2="right_finger")
    return dict(asset=assets, worldbody=[base], tendon=list(tendon), equality=list(equality), actuator=list(actuator), contact=list(contact))
