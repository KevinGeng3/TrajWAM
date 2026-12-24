"""Read real samples through the training loader without building the GPU model."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from trajwam.runtime import build_datasets
from trajwam.utils import misc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['teacher', 'video', 'adapter', 'action'], default='teacher')
    stage = parser.parse_args().stage
    task = 'domino_trajwam' if stage == 'teacher' else f'domino_{stage}'
    configs = Path(__file__).resolve().parents[1] / 'configs'
    with initialize_config_dir(version_base='1.3', config_dir=str(configs)):
        cfg = compose(config_name='train', overrides=[f'task={task}'])
        OmegaConf.resolve(cfg)
    shapes = {'video': (3, 9, 384, 320), 'action': (32, 14), 'proprio': (32, 14), 'context': (128, 4096)}
    if stage != 'video':
        shapes.update(trajectory_mask=(1, 9, 384, 320), trajectory_control_gate=(1, 9, 1, 1))
    with TemporaryDirectory() as temp:
        misc.register_work_dir(temp)
        train, val = build_datasets(cfg.data)
        expected = [('train', train, 285497), ('val', val, 31729)] if stage == 'teacher' else [('train', train, 317226)]
        for name, dataset, count in expected:
            if len(dataset) != count:
                raise ValueError(f'{name}: expected {count} windows, got {len(dataset)}')
            for index in (0, count - 1):
                sample = dataset[index]
                for key, shape in shapes.items():
                    if tuple(sample[key].shape) != shape:
                        raise ValueError(f'{name}[{index}].{key}: expected {shape}, got {sample[key].shape}')
            print(f'{stage}/{name}: {count} windows; first and last samples OK')


if __name__ == '__main__':
    main()
