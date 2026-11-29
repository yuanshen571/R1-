"""A single head-only black-table centre teacher pilot; simulation only."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .collect import run_attempt, source_hashes, validate_config, write_json
from .pipeline_checks import TASK9_PROFILE, check_profile
from .scene import ROOT, enabled_cameras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/task9_collect.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--physics-only', action='store_true',
                        help='Explicit local diagnosis only; does not satisfy video/data gates')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    validate_config(cfg)
    if cfg.get('task_profile') != TASK9_PROFILE:
        raise ValueError('Use the dedicated task009 collection configuration')
    task = yaml.safe_load((ROOT/cfg['task_config']).read_text())
    scene = yaml.safe_load((ROOT/cfg['scene_config']).read_text())
    if enabled_cameras(scene) != ['head'] or list(cfg['cameras']) != ['head']:
        raise ValueError('Task 009 compiles and collects the head preview only')
    check_profile(task, scene, TASK9_PROFILE)
    output = (args.output/datetime.now(timezone.utc).strftime('center_%Y%m%dT%H%M%S_%fZ')).resolve()
    result = run_attempt(output, cfg, task, scene, task['scene']['fixed_left_home'],
                         np.zeros(2), 'center_pilot_only', export=not args.physics_only)
    result.update(task_profile=TASK9_PROFILE, source_hashes=source_hashes(),
                  diagnostic_physics_only=args.physics_only, counts_toward_formal_100=False,
                  output=str(output))
    write_json(output/'pilot_report.json', result)
    passed = result['physics_passed'] and (args.physics_only or
             result.get('data_validated') and result.get('videos_completed'))
    print(f'Task009 center: {output}; passed={passed}; failure={result["failure"]}', flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
