"""Render the task 008 black-table scene without collecting or training."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import yaml

from r1_handover.collect import source_hashes, validate_config
from r1_handover.pick_place import prepare
from r1_handover.pipeline_checks import TASK8_PROFILE, TASK8_TABLE_RGBA, check_profile
from r1_handover.scene import ROOT

TITLE = 'task 008 black-table preview / static scene only, not a policy result'


def labelled(frame, text):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 34), fill='#15202b')
    draw.text((8, 9), text, fill='white')
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/task8_collect.yaml')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    validate_config(cfg)
    if cfg.get('task_profile') != TASK8_PROFILE:
        raise ValueError('Use the dedicated task008 collection configuration')
    task = yaml.safe_load((ROOT/cfg['task_config']).read_text())
    scene_cfg = yaml.safe_load((ROOT/cfg['scene_config']).read_text())
    check_profile(task, scene_cfg, TASK8_PROFILE)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene = prepare(ROOT/cfg['scene_config'], task, out/'prepared')
    model, data = scene.model, scene.data
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'table_top')
    rgba = [float(v) for v in model.geom_rgba[gid]]
    if not np.allclose(rgba, TASK8_TABLE_RGBA, atol=1e-6):
        raise ValueError(f'Compiled table_top RGBA {rgba} is not the configured black table')
    video = task['video']
    wide_cam = mujoco.MjvCamera()
    wide_cam.lookat[:] = [.3, 0, .97]
    wide_cam.distance, wide_cam.azimuth, wide_cam.elevation = 2.15, 135, -18
    near_cam = mujoco.MjvCamera()
    near_cam.distance = video['closeup_distance']
    near_cam.azimuth = video['closeup_azimuth']
    near_cam.elevation = -15
    near_cam.lookat[:] = video.get('closeup_lookat', [.33, .06, .98])
    with mujoco.Renderer(model, 480, 640) as observer:
        for name, path in [('head_preview', 'head_preview.png'), ('left_wrist_preview', 'left_wrist_preview.png')]:
            observer.update_scene(data, camera=name)
            labelled(observer.render(), f'{name} / {TITLE}').save(out/path)
    with mujoco.Renderer(model, 720, 960) as wide:
        wide.update_scene(data, camera=wide_cam)
        labelled(wide.render(), f'external overview / {TITLE}').save(out/'overview.png')
    with mujoco.Renderer(model, 480, 640) as detail:
        detail.update_scene(data, camera=near_cam)
        labelled(detail.render(), f'hand closeup / {TITLE}').save(out/'hand_closeup.png')
    report = {
        'kind': 'static black-table scene preview; no physics steps, data, or checkpoint',
        'task_profile': TASK8_PROFILE,
        'compiled_table_top_rgba': rgba,
        'configured_table_rgba': TASK8_TABLE_RGBA,
        'table_xml_rgba': (out/'prepared/generated/scene.xml').read_text().split('name="table_top"')[1].split('rgba="')[1].split('"')[0],
        'images': ['head_preview.png', 'left_wrist_preview.png', 'overview.png', 'hand_closeup.png'],
        'source_hashes': source_hashes(),
        'human_review_required': True,
        'not_a_calibration': True,
    }
    (out/'preview.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'output': str(out), 'table_top_rgba': rgba, 'passed': True}), flush=True)


if __name__ == '__main__':
    main()
