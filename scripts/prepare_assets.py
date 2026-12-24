"""Fetch and verify the DOMINO release, or use previously downloaded files."""

import argparse
import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download


FILES = {
    'domino.tar.gz': 'c15d80e196d7c9d2d5b2b7c8f2e72665ee5af8e81e9bdba004be37ba687cfcd9',
    'text_embeddings.tar.gz': 'e889f2afed6b9db2a40eb2340b1aac89b6d989f1fc15dc858aebe44dce87cd6d',
    'robotwin_uncond_3cam_384_joint.pt': '556122ca38938fd43158304ee54757bde4b0b0c6fa8fc280f8d4fa1485e17c2b',
    'robotwin_uncond_3cam_384_dataset_stats.json': '7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095',
    'robotwin_uncond_3cam_384.pt': '776475b22566a791854ecf31cf3b50f25e7d8d94c343132ec16eb94994aa9e63',
}


def verify(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    if digest.hexdigest() != FILES[path.name]:
        raise ValueError(f'SHA256 mismatch: {path}. Check the release version.')
    print(f'Verified {path.name}', flush=True)


def prepare(args):
    base = Path('checkpoints/fastwam_release')
    data = Path('datasets/domino')
    downloads = Path('.cache/TrajWAM-DOMINO')
    if not args.discriminator_only and data.exists():
        raise FileExistsError(f'{data} already exists; use a clean directory or run scripts/check_data.py')
    archives = []
    for name in FILES:
        discriminator = name == 'robotwin_uncond_3cam_384.pt'
        if discriminator != args.discriminator_only or (args.skip_text and name == 'text_embeddings.tar.gz'):
            continue
        dataset = name.endswith('.tar.gz')
        if args.predictor_only and name != 'domino.tar.gz':
            continue
        folder = downloads if dataset else base
        repo = 'KevinGeng3/TrajWAM-DOMINO' if dataset else 'KevinGeng3/TrajWAM-Base'
        if discriminator:
            repo = 'yuanty/fastwam'
        if args.local:
            path = args.local / ('dataset' if dataset else 'model') / name
        else:
            path = Path(hf_hub_download(repo, name, repo_type='dataset' if dataset else 'model', local_dir=folder))
        verify(path)
        if dataset:
            archives.append(path)
        elif path.resolve() != (base / name).resolve():
            base.mkdir(parents=True, exist_ok=True)
            if (base / name).exists():
                verify(base / name)
            else:
                shutil.copyfile(path, base / name)
    if not archives:
        return
    data.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data.parent) as temp:
        for path in archives:
            with tarfile.open(path, 'r:gz') as archive:
                for member in archive:
                    parts = Path(member.name).parts
                    if not parts or parts[0] != 'domino' or '..' in parts:
                        raise ValueError(f'Unexpected archive member: {member.name}')
                    if member.isdir():
                        (Path(temp) / member.name).mkdir(parents=True, exist_ok=True)
                        continue
                    if not member.isfile():
                        raise ValueError(f'Unexpected archive member: {member.name}')
                    archive.extract(member, temp)
        (Path(temp) / 'domino').rename(data)
    print(f'Prepared {data}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', type=Path, help='Offline parent containing dataset/ and model/')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--skip-text', action='store_true', help='Rebuild text embeddings separately')
    mode.add_argument('--predictor-only', action='store_true', help='Only download and extract domino.tar.gz')
    mode.add_argument('--discriminator-only', action='store_true', help='Fetch the separate Fast-WAM discriminator for distillation')
    prepare(parser.parse_args())
