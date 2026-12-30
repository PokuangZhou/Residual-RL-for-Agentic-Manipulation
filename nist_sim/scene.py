"""The scene of one task: board, fixture and part of AssembleNIST (thirdparty/assembly-nist) with our robot in place of its Franka arm."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco

from assembly_policy.sim import scene as upstream


def physics(task):
    """Contact settings and time step of the task (gears: 0.5 ms, rods and pegs: 2.5 ms)."""
    return upstream.task_physics(task, upstream.PhysicsConfig(fine_families="gear"))


def build_model(robot, task, visual=False) -> mujoco.MjModel:
    """visual: for the viewer and videos (same bodies and joints, plus the shapes that are only for looks)."""
    cfg = physics(task)
    root = ET.fromstring(upstream.build_xml(task, cfg, visual))
    # take the Franka out: its bodies, its meshes (the only ones read from files), its servos
    world, asset = root.find("worldbody"), root.find("asset")
    world.remove(world.find("body[@name='link0']"))
    for m in [m for m in asset.findall("mesh") if m.get("file")]:
        asset.remove(m)
    for tag in ("tendon", "equality", "actuator", "contact"):
        if root.find(tag) is not None:
            root.remove(root.find(tag))
    for tag, new in robot.elements(cfg, visual).items():
        section = root.find(tag) if root.find(tag) is not None else ET.SubElement(root, tag)
        if tag == "worldbody":
            section.insert(0, new[0])
        else:
            section.extend(new)
    if visual:
        _studio(root)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.opt.ccd_iterations = 35
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)      # box against box with up to 8 contact points, as MuJoCo on the CPU
    return m


def _studio(root):
    """Light, floor and colours for the viewer and videos."""
    def child(parent, tag, **attrs):
        e = parent.find(tag)
        e = ET.SubElement(parent, tag) if e is None else e
        e.attrib.update(attrs)
        return e

    vis, asset, world = child(root, "visual"), root.find("asset"), root.find("worldbody")
    child(vis, "quality", offsamples="8", shadowsize="8192")
    child(vis, "headlight", ambient="0.22 0.22 0.22", diffuse="0.18 0.18 0.18", specular="0.02 0.02 0.02")
    child(vis, "map", haze="0", shadowclip="0.5", znear="0.005")
    child(vis, "global", offwidth="1920", offheight="1080", fovy="38")
    ET.SubElement(asset, "texture", name="sky", type="skybox", builtin="gradient", rgb1="0.80 0.84 0.89", rgb2="0.20 0.22 0.25", width="800", height="800")
    ET.SubElement(asset, "texture", name="floor", type="2d", builtin="checker", rgb1="0.25 0.27 0.30", rgb2="0.23 0.25 0.28", width="512", height="512")
    ET.SubElement(asset, "material", name="floor", texture="floor", texrepeat="12 12", texuniform="true", reflectance="0.12", specular="0.2", shininess="0.4")
    for g in world.findall("geom"):
        if g.get("name") == "table":
            g.attrib.pop("rgba", None)
            g.set("material", "floor")
        elif g.get("name") == "board":
            g.set("rgba", "0.74 0.75 0.77 1")
    for g in world.find("body[@name='fixture']").iter("geom"):
        g.set("rgba", "0.35 0.55 0.80 1")
    light = {e.get("name"): e for e in world.iter("light")}
    light["key"].attrib.update(diffuse="0.62 0.61 0.58", specular="0.25 0.25 0.25")
    light["fill1"].set("diffuse", "0.22 0.23 0.25")
    ET.SubElement(world, "light", name="rim", pos="-0.6 0 1.4", dir="0.6 0 -0.8", directional="true", castshadow="false", diffuse="0.18 0.18 0.2", specular="0.15 0.15 0.15")
