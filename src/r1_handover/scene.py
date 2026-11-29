"""Build a portable MJCF from pinned R1 MJCF and O6 collision URDFs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]
ARM_SUFFIXES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll"]
HAND_SUFFIXES = ["thumb_cmc_pitch", "thumb_cmc_yaw", "index_mcp_pitch", "middle_mcp_pitch", "ring_mcp_pitch", "pinky_mcp_pitch"]
FINGERS = ["palm", "thumb", "index", "middle", "ring", "pinky"]
DEFAULT_TABLE_RGBA = [0.42, 0.28, 0.17, 1.0]
CAMERA_NAMES = ["head", "left_wrist", "right_wrist"]


def enabled_cameras(config):
    """Virtual cameras compiled into the scene; task 009 compiles head only."""
    cameras = config["cameras"]
    enabled = list(cameras.get("enabled", CAMERA_NAMES))
    if not enabled or len(set(enabled)) != len(enabled):
        raise ValueError("Camera enable list must be non-empty and duplicate-free")
    unknown = set(enabled)-set(CAMERA_NAMES)
    if unknown:
        raise ValueError(f"Unknown enabled cameras: {sorted(unknown)}")
    if "head" not in enabled:
        raise ValueError("The head preview camera is mandatory for every task profile")
    for side in ("left", "right"):
        if f"{side}_wrist" in enabled and "wrist_mounts" not in cameras and "wrist_pos_in_hand" not in cameras:
            raise ValueError(f"Enabled {side} wrist camera requires an explicit mount")
        if f"{side}_wrist" in enabled and "wrist_mounts" in cameras and side not in cameras["wrist_mounts"]:
            raise ValueError(f"Enabled {side} wrist camera has no wrist_mounts entry")
    return enabled


def numbers(value):
    return [float(x) for x in value.split()]


def fmt(values):
    return " ".join(f"{float(x):.12g}" for x in values)


def quat(rpy):
    return fmt(Rotation.from_euler("xyz", rpy).as_quat()[[3, 0, 1, 2]])


def element(parent, tag, **attributes):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attributes.items()})


def named(parent, tag, name):
    found = parent.find(f".//{tag}[@name='{name}']")
    if found is None:
        raise ValueError(f"Official model missing {tag}: {name}")
    return found


def add_hand(scene, wrist, side, config, channels):
    prefix = "lh" if side == "left" else "rh"
    directory = ROOT / "vendor/o6/O6" / side
    robot = ET.parse(directory / f"linkerhand_o6_{side}.urdf").getroot()
    links = {link.get("name"): link for link in robot.findall("link")}
    mount = config["hands"][side]
    base = element(wrist, "body", name=f"{side}_o6_mount", pos=fmt(mount["pos"]), quat=quat(mount["rpy"]))
    asset = scene.find("asset")
    actuator = scene.find("actuator")
    equality = scene.find("equality")
    body_map = {}

    def add_link(link_name, parent, origin=None):
        attrs = {"name": link_name}
        if origin is not None:
            attrs.update(pos=origin.get("xyz", "0 0 0"), quat=quat(numbers(origin.get("rpy", "0 0 0"))))
        body = element(parent, "body", **attrs)
        body_map[link_name] = body
        link = links[link_name]
        inertial = link.find("inertial")
        origin_i = inertial.find("origin")
        inertia = inertial.find("inertia")
        vals = {k: float(v) for k, v in inertia.attrib.items()}
        matrix = np.array([[vals['ixx'], vals['ixy'], vals['ixz']], [vals['ixy'], vals['iyy'], vals['iyz']], [vals['ixz'], vals['iyz'], vals['izz']]])
        rotation = Rotation.from_euler("xyz", numbers(origin_i.get("rpy", "0 0 0"))).as_matrix()
        matrix = rotation @ matrix @ rotation.T
        element(body, "inertial", mass=inertial.find("mass").get("value"), pos=origin_i.get("xyz", "0 0 0"),
                fullinertia=fmt([matrix[0, 0], matrix[1, 1], matrix[2, 2], matrix[0, 1], matrix[0, 2], matrix[1, 2]]))
        for index, collision in enumerate(link.findall("collision")):
            mesh_file = directory / collision.find("geometry/mesh").get("filename")
            mesh_name = f"{link_name}_collision_{index}"
            element(asset, "mesh", name=mesh_name, file=str(mesh_file.resolve()))
            origin_c = collision.find("origin")
            geom_attrs = {} if origin_c is None else {"pos": origin_c.get("xyz", "0 0 0"), "quat": quat(numbers(origin_c.get("rpy", "0 0 0")))}
            element(body, "geom", name=f"{link_name}_contact_{index}", type="mesh", mesh=mesh_name,
                    rgba="0.74 0.76 0.79 1", friction=fmt(config["hands"]["friction"]), condim="4", **geom_attrs)
        return body

    add_link(f"{prefix}_hand_base_link", base)
    pending = list(robot.findall("joint"))
    while pending:
        progressed = False
        for joint in pending[:]:
            parent_name = joint.find("parent").get("link")
            if parent_name not in body_map:
                continue
            body = add_link(joint.find("child").get("link"), body_map[parent_name], joint.find("origin"))
            limit = joint.find("limit")
            element(body, "joint", name=joint.get("name"), type="hinge", axis=joint.find("axis").get("xyz"),
                    range=f"{limit.get('lower')} {limit.get('upper')}", damping="0.035", armature="0.0001", frictionloss="0.005")
            mimic = joint.find("mimic")
            if mimic is not None:
                element(equality, "joint", name=joint.get("name") + "_coupling", joint1=joint.get("name"), joint2=mimic.get("joint"),
                        polycoef=f"{mimic.get('offset', '0')} {mimic.get('multiplier', '1')} 0 0 0", solref="0.01 1")
            pending.remove(joint)
            progressed = True
        if not progressed:
            raise ValueError("Disconnected O6 URDF tree")
    for suffix in HAND_SUFFIXES:
        joint_name = f"{prefix}_{suffix}"
        limit = named(robot, "joint", joint_name).find("limit")
        limits = [float(limit.get("lower")), float(limit.get("upper"))]
        element(actuator, "position", name=f"{side}_{suffix}", joint=joint_name, kp=config["hands"]["kp"], kv=config["hands"]["kv"],
                ctrlrange=fmt(limits), forcerange=fmt([-config["hands"]["force_limit"], config["hands"]["force_limit"]]))
        channels.append({"name": f"{side}_{suffix}", "joint": joint_name, "unit": "joint_fraction", "range": [0, 1], "joint_range_rad": limits})
    cameras = config['cameras']
    if f'{side}_wrist' in enabled_cameras(config):
        if 'wrist_mounts' in cameras:
            camera_mount = cameras['wrist_mounts'][side]
        else:
            # Preserve historical saved configs; replaying an old run must not
            # silently replace its camera pose with the new photo-based estimate.
            camera_mount = {'pos': cameras['wrist_pos_in_hand'], 'xyaxes': cameras['wrist_xyaxes']}
        element(base, "camera", name=f"{side}_wrist_preview", pos=fmt(camera_mount['pos']),
                xyaxes=fmt(camera_mount['xyaxes']), fovy=cameras["wrist_fovy"])
    # Allow interpenetration in the assembled thumb bearing, not arbitrary finger self collisions.
    element(scene.find("contact"), "exclude", body1=f"{prefix}_hand_base_link", body2=f"{prefix}_thumb_metacarpals")
    return robot


def world_vertices(model, data, geom_id):
    mesh = model.geom_dataid[geom_id]
    vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    return vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]


def build(config_path=ROOT / "configs/scene.yaml", output_dir=ROOT / "generated"):
    config_path, output_dir = Path(config_path).resolve(), Path(output_dir).resolve()
    config = yaml.safe_load(config_path.read_text())
    if min(config['table']['top_z'], config['bottle']['mass'], config['bottle']['height'], config['bottle']['circumference']) <= 0:
        raise ValueError("Table height and bottle dimensions/mass must be positive")
    source_path = ROOT / "vendor/r1/unitree_robots/r1/R1_C++.xml"
    if not source_path.exists():
        raise FileNotFoundError("Official models missing; run scripts/fetch_models.py first")
    scene = ET.parse(source_path).getroot()
    scene.set("model", "R1_5DOF_dual_O6_fixed_base_"+config['task']['stage'])
    scene.find("compiler").attrib.update(meshdir="", angle="radian", autolimits="true")
    for mesh in scene.find("asset").findall("mesh"):
        mesh.set("file", str((source_path.parent / "meshes" / mesh.get("file")).resolve()))
    for tag in ["actuator", "sensor", "keyframe", "equality"]:
        old = scene.find(tag)
        if old is not None:
            scene.remove(old)
    actuator = element(scene, "actuator")
    element(scene, "equality")
    contact = scene.find("contact")
    if contact is None:
        contact = element(scene, "contact")
    channels = []
    world = scene.find("worldbody")
    pelvis = named(world, "body", "pelvis")
    # Upstream includes detached, nonphysical placeholder bodies at z=20 m.
    for body in list(world.findall("body")):
        if body is not pelvis:
            world.remove(body)
    arm_names = {f"{side}_{suffix}_joint" for side in ['left', 'right'] for suffix in ARM_SUFFIXES}
    for body in scene.iter("body"):
        for joint in list(body.findall("joint")):
            if joint.get("name") not in arm_names:
                body.remove(joint)
    for side in ['left', 'right']:
        for suffix in ARM_SUFFIXES:
            jname = f"{side}_{suffix}_joint"
            joint = named(world, "joint", jname)
            joint.set("damping", "0.2")
            joint.set("armature", "0.02")
            limits = numbers(joint.get("range"))
            element(actuator, "position", name=f"{side}_{suffix}", joint=jname, kp=config['robot']['arm_kp'], kv=config['robot']['arm_kv'], ctrlrange=fmt(limits), forcerange="-25 25")
            channels.append({"name": f"{side}_{suffix}", "joint": jname, "unit": "rad", "range": limits})
        wrist = named(world, "body", f"{side}_wrist_roll_link")
        # The upstream wrist mesh includes the original model hand. Replace it, keeping the wrist joint.
        for geom in list(wrist.findall("geom")):
            wrist.remove(geom)
        element(wrist, "geom", name=f"{side}_wrist_stub", type="capsule", fromto="0 0 0 0.065 0 0", size="0.024", rgba="0.85 0.86 0.9 1")
        # Supplement upstream visual-only forearm links with simple physical collision volumes.
        elbow = named(world, "body", f"{side}_elbow_link")
        element(elbow, "geom", name=f"{side}_forearm_proxy", type="capsule", fromto="0.015 0 0 0.105 0 -0.01", size="0.027", rgba="0.82 0.84 0.88 1")
    hands = [add_hand(scene, named(world, "body", f"{side}_wrist_roll_link"), side, config, channels) for side in ['left', 'right']]
    option = scene.find("option")
    if option is None:
        option = element(scene, "option")
    option.attrib.update(timestep=str(config['simulation']['timestep']), gravity="0 0 -9.81", integrator="implicitfast", cone="elliptic", iterations="100",
                         noslip_iterations=str(config['simulation'].get('noslip_iterations', 0)))
    element(scene, "visual")
    element(scene.find("visual"), "global", offwidth="1280", offheight="960")
    element(scene.find("visual"), "headlight", ambient="0.4 0.4 0.4", diffuse="0.7 0.7 0.7", specular="0.15 0.15 0.15")
    element(scene.find("asset"), "texture", name="sky", type="skybox", builtin="gradient", rgb1="0.5 0.6 0.7", rgb2="0.15 0.18 0.22", width="256", height="1536")
    # Measure the visual head top from compiled geometry, then place the suspended robot.
    temporary = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    data = mujoco.MjData(temporary)
    mujoco.mj_forward(temporary, data)
    head_tops, head_fronts, fronts = [], [], []
    for gid in range(temporary.ngeom):
        if temporary.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_name = mujoco.mj_id2name(temporary, mujoco.mjtObj.mjOBJ_MESH, temporary.geom_dataid[gid])
            if mesh_name in ['head_pitch_link', 'head_yaw_link']:
                vertices = world_vertices(temporary, data, gid)
                head_tops.append(vertices[:, 2].max())
                head_fronts.append(vertices[:, 0].max())
            if mesh_name == 'waist_yaw_link':
                fronts.append(world_vertices(temporary, data, gid)[:, 0].max())
    if not head_tops or not fronts:
        raise ValueError("Could not derive R1 head top and torso front from official geometry")
    pos = numbers(pelvis.get("pos"))
    pos[2] += config['robot']['head_top_z'] - max(head_tops)
    pelvis.set("pos", fmt(pos))
    front_x = config['table'].get('front_x')
    if front_x is None:
        front_x = float(max(fronts)) + config['table']['gap_to_robot_front']
    table = config['table']
    table_center = [front_x + table['length_x'] / 2, 0, table['top_z'] - table['thickness'] / 2]
    # Surface colour is presentation only: default keeps the historical brown
    # tabletop, while task 008 opts into an explicit black RGBA in its config.
    table_rgba = table.get('rgba', DEFAULT_TABLE_RGBA)
    if len(table_rgba) != 4 or not np.all(np.isfinite(table_rgba)) or not np.all(
            (np.asarray(table_rgba) >= 0) & (np.asarray(table_rgba) <= 1)):
        raise ValueError('Table RGBA must be four finite values in [0, 1]')
    element(world, "geom", name="floor", type="plane", size="3 3 0.1", rgba="0.2 0.23 0.27 1", friction="0.8 0.005 0.0001")
    element(world, "geom", name="table_top", type="box", pos=fmt(table_center), size=fmt([table['length_x']/2, table['width_y']/2, table['thickness']/2]), rgba=fmt(table_rgba), friction="0.7 0.005 0.0001", condim="4")
    for x in [front_x + 0.07, front_x + table['length_x'] - 0.07]:
        for y in [-table['width_y']/2 + 0.07, table['width_y']/2 - 0.07]:
            h = (table['top_z'] - table['thickness'])/2
            element(world, "geom", type="box", pos=fmt([x,y,h]), size=fmt([0.025,0.025,h]), rgba="0.2 0.2 0.23 1")
    bottle = config['bottle']
    radius = bottle['circumference']/(2*np.pi)
    bx = bottle.get('x')
    if bx is None:
        bx = front_x + bottle['edge_distance']
    if not (front_x + radius < bx < front_x + table['length_x'] - radius and abs(bottle['y']) + radius < table['width_y']/2):
        raise ValueError("Bottle initial position is outside the usable tabletop")
    bz = table['top_z'] + bottle['height']/2 + bottle['spawn_clearance']
    obj = element(world, "body", name="bottle", pos=fmt([bx,bottle['y'],bz]))
    element(obj, "freejoint", name="bottle_free")
    element(obj, "geom", name="bottle_collision", type="cylinder", size=fmt([radius,bottle['height']/2]), mass=bottle['mass'], rgba="0.08 0.09 0.07 1", friction=fmt(bottle['friction']), condim="4")
    # Visual cap and label have no mass/contact: total contact geometry remains a simple cylinder.
    element(obj, "geom", name="bottle_label", type="cylinder", size=fmt([radius+0.0002,bottle['height']*0.29]), rgba="0.35 0.8 0.05 1", contype="0", conaffinity="0", mass="0", group="1")
    element(obj, "geom", name="bottle_cap", type="cylinder", pos=fmt([0,0,bottle['height']*0.42+0.0002]), size=fmt([radius+0.001,bottle['height']*0.08]), rgba="0.32 0.9 0.03 1", contype="0", conaffinity="0", mass="0", group="1")
    # Static debug marker only: not a target actuator, weld, or hidden bottle attachment.
    element(world, "site", name="handover_reference", group="4", pos=fmt([front_x+0.12,0,table['top_z']+0.20]), type="sphere", size="0.012", rgba="0.9 0.5 0.05 0.4")
    for position in [[0,-1.5,2.5],[1.5,1,2.5]]:
        element(world, "light", pos=fmt(position), dir="0 0 -1", diffuse="0.7 0.7 0.7")
    head = named(world, "body", "torso_link")
    torso_id = mujoco.mj_name2id(temporary,mujoco.mjtObj.mjOBJ_BODY,'torso_link')
    preview_pos = [max(head_fronts)-data.xpos[torso_id,0]+config['cameras']['head_front_clearance'],0,max(head_tops)-data.xpos[torso_id,2]-config['cameras']['head_top_offset']]
    if 'head_pitch_down_deg' in config['cameras']:
        pitch = float(config['cameras']['head_pitch_down_deg'])
        if not np.isfinite(pitch) or not 0 <= pitch < 90:
            raise ValueError('Head camera downward pitch must be finite and in [0,90) degrees')
        radians = np.deg2rad(pitch)
        head_axes = fmt([0, -1, 0, np.sin(radians), 0, np.cos(radians)])
    else:
        # Exact historical pose for saved configurations, not the new default.
        head_axes = '0 -1 0 0.5 0 0.8660254'
    element(head, "camera", name="head_preview", pos=fmt(preview_pos), xyaxes=head_axes, fovy=config['cameras']['preview_fovy'])
    enabled_cameras(config)  # fail early on an inconsistent enable list
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir/'scene.xml'
    ET.indent(scene)
    ET.ElementTree(scene).write(path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(path))
    qpos = model.qpos0.copy()
    for side in ['left', 'right']:
        for suffix, angle in zip(ARM_SUFFIXES, config['robot'][f'home_{side}'], strict=True):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_{suffix}_joint')
            if not model.jnt_range[jid, 0] <= angle <= model.jnt_range[jid, 1]:
                raise ValueError(f"Home angle outside range: {side}_{suffix}")
            qpos[model.jnt_qposadr[jid]] = angle
    for c in channels[10:]:
        side = c['name'].split('_')[0]
        values = config['hands'].get(f'home_{side}', [0]*6)
        idx = HAND_SUFFIXES.index(c['name'][len(side)+1:])
        fraction = values[idx]
        if not 0 <= fraction <= 1:
            raise ValueError('Hand home fractions must be within [0,1]')
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, c['joint'])
        lo, hi = c['joint_range_rad']
        qpos[model.jnt_qposadr[jid]] = lo+fraction*(hi-lo)
    # Initial dependent joints must match the configured preshape, without a startup snap.
    for hand in hands:
        for j in hand.findall('joint'):
            mimic = j.find('mimic')
            if mimic is None:
                continue
            a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j.get('name'))
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, mimic.get('joint'))
            qpos[model.jnt_qposadr[a]] = float(mimic.get('offset',0))+float(mimic.get('multiplier',1))*qpos[model.jnt_qposadr[b]]
    home_ctrl = [float(qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, c['joint'])]]) for c in channels]
    keyframe = element(scene, "keyframe")
    element(keyframe, "key", name="home", qpos=fmt(qpos), ctrl=fmt(home_ctrl))
    ET.indent(scene)
    ET.ElementTree(scene).write(path, encoding="utf-8", xml_declaration=True)
    metadata = {
        'phase': config['task']['stage'], 'config': config, 'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'model_sources': json.loads((ROOT/'configs/models.lock.json').read_text()),
        'channels': channels, 'pelvis_world_pos': pos, 'table_front_x': front_x,
        'bottle_radius_m': radius, 'bottle_initial_pos': [bx,bottle['y'],bz],
        'table_top_rgba': [float(v) for v in table_rgba],
        'camera_calibration': 'UNVERIFIED_PREVIEW_ONLY', 'mount_calibration': 'PROVISIONAL',
        'tactile': {'type': 'simulated_contact_normal_force', 'unit': 'N', 'regions': FINGERS, 'hardware_equivalent': False},
        'hand_geometry': 'official convex collision meshes used for both rendering and collisions',
        'robot_wrist_geometry': 'original stock-hand mesh replaced with a wrist capsule; original wrist inertia is provisional',
        'stand_geometry': 'fixed-base constraint represents support; stand shape not measured or modelled',
        'mimic_joints': [{**j.attrib, **j.find('mimic').attrib} for hand in hands for j in hand.findall('joint') if j.find('mimic') is not None],
    }
    (output_dir/'scene_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return path, metadata
