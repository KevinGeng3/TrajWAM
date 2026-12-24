"""Start a local policy server and a DOMINO simulator client for one task."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def configuration(args):
    fast = args.policy == 'fast'
    steps = 1 if fast else 10
    runs = ROOT / 'runs'
    base = ROOT / 'checkpoints/fastwam_release'
    paths = {
        'motionwam_config_path': Path(os.getenv('TRAJWAM_CONFIG', runs / ('action' if fast else 'teacher') / 'config.yaml')),
        'base_checkpoint_path': base / 'robotwin_uncond_3cam_384_joint.pt',
        'dataset_stats_path': base / 'robotwin_uncond_3cam_384_dataset_stats.json',
        'trajectory_mask_expert_checkpoint': Path(os.getenv('MASK_EXPERT_CHECKPOINT', runs / 'domino_mask_predictor/checkpoints/best.pt')),
        'trajectory_control_checkpoint_path': Path(os.getenv('TRAJWAM_TEACHER', runs / 'teacher/checkpoints/weights/step_004906.pt')),
    }
    if fast:
        paths.update(
            video_checkpoint_path=Path(os.getenv('TRAJWAM_VIDEO', runs / 'video/checkpoints/weights/step_005000.pt')),
            trajectory_control_checkpoint_path=Path(os.getenv('TRAJWAM_ADAPTER', runs / 'adapter/checkpoints/weights/step_001000.pt')),
            action_checkpoint_path=Path(os.getenv('TRAJWAM_ACTION', runs / 'action/checkpoints/weights/step_002000.pt')),
        )
    if args.sam3:
        paths['sam3_checkpoint_path'] = args.sam3
    config = {key: str(path.expanduser().resolve()) for key, path in paths.items()}
    if not args.dry_run:
        for key, path in config.items():
            if not Path(path).is_file():
                raise FileNotFoundError(f'{key}: {path}')
    config.update(
        task_name=args.task, policy_name='TrajWAM', task_config='demo_clean_dynamic',
        ckpt_setting=args.policy, instruction_type='unseen', seed=args.seed,
        eval_episodes=args.episodes, eval_video_log=False, fastwam_port=args.port,
        fastwam_host='127.0.0.1', fastwam_server_host='127.0.0.1',
        motionwam_root=str(ROOT), model_base_path=os.getenv('DIFFSYNTH_MODEL_BASE_PATH', str(ROOT / 'checkpoints')),
        skip_model_download=False, mixed_precision='bf16', device='cuda',
        motionwam_action_inference_mode='joint_control', num_inference_steps=steps,
        video_num_inference_steps=steps, action_num_inference_steps=steps, num_video_frames=9,
        fastwam_action_type='qpos', fastwam_action_executor='planned', fastwam_action_exec_sim_steps=15,
        replan_steps=8, skip_get_obs_within_replan=True, trajectory_control_use_online_masks=True,
        trajectory_mask_observe_enabled=True, trajectory_mask_observe_stride=4,
        trajectory_mask_segmentation_mode='sam3_text' if args.sam3 else 'gt_actor',
        grounding_text=args.prompts[args.task], grounding_text_source='instruction' if args.sam3 else 'fixed',
        trajectory_control_gate_mode=args.gate, trajectory_control_gate_contact_consecutive=1,
        trajectory_mask_missing_detection='previous', trajectory_mask_conditioning='real',
        trajectory_control_alignment_video_enabled=False, trajectory_mask_expert_video_enabled=False,
    )
    return config


def main():
    prompts = json.loads((HERE / 'prompts.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=sorted(prompts))
    parser.add_argument('--policy', choices=['teacher', 'fast'], default='teacher')
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--port', type=int, default=29057)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sam3', type=Path, help='Use an installed SAM3 predictor instead of simulator actor masks')
    parser.add_argument('--gate', choices=['oracle_contact_window', 'none'], default='oracle_contact_window')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    args.prompts = prompts
    if args.episodes < 1 or args.seed < 0 or not 1 <= args.port <= 65535:
        parser.error('Expected positive episode count, nonnegative seed and valid TCP port')
    cfg = configuration(args)
    if args.dry_run:
        print(yaml.safe_dump(cfg))
        return
    if not os.environ.get('DOMINO_ROOT') or not os.environ.get('DOMINO_PYTHON'):
        parser.error('Set DOMINO_ROOT and DOMINO_PYTHON; see Inference in README.md')
    simulator = Path(os.environ['DOMINO_ROOT']).expanduser().resolve()
    client = simulator / 'script/eval_policy.py'
    if not client.is_file() or 'eval_episodes' not in client.read_text():
        parser.error('Expected the patched DOMINO evaluation checkout; see Inference in README.md')
    interpreter = Path(os.environ['DOMINO_PYTHON']).expanduser()
    if not interpreter.is_absolute() or not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        parser.error('DOMINO_PYTHON must be an absolute path to the simulator Python executable')
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(('127.0.0.1', args.port))
        except OSError as error:
            parser.error(f'Cannot use port {args.port}: {error}. Choose another --port.')
    output = ROOT / 'runs/eval' / args.policy / args.task / f'seed{args.seed}_{time.time_ns()}'
    output.mkdir(parents=True)
    cfg['eval_output_dir'] = str(output)
    config = output / 'evaluation.yaml'
    config.write_text(yaml.safe_dump(cfg))
    print(f'Output: {output}', flush=True)
    server_env = dict(os.environ, DOMINO_ROOT=str(simulator))
    server_env.setdefault('DIFFSYNTH_DOWNLOAD_SOURCE', 'huggingface')
    client_env = os.environ.copy()
    client_env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(HERE / 'policy'), client_env.get('PYTHONPATH'))))
    server = [sys.executable, str(HERE / 'policy/TrajWAM/motionwam_server.py'), '--config', str(config)]
    with subprocess.Popen(server, cwd=ROOT, env=server_env) as process:
        try:
            deadline = time.monotonic() + 900
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with socket.create_connection(('127.0.0.1', args.port), timeout=1):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError('Server exited or failed to start in 900 seconds. Check the model paths and CUDA logs.')
            subprocess.run([str(interpreter), str(client), '--config', str(config)],
                           cwd=simulator, env=client_env, check=True)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == '__main__':
    main()
