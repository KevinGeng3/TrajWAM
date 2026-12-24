from __future__ import annotations

from typing import Any

import numpy as np


def normalize_ee_action(action: np.ndarray) -> np.ndarray:
    arr = np.asarray(action, dtype=np.float32).copy()
    if arr.shape != (16,):
        raise ValueError(f"Expected 16D ee action, got shape {arr.shape}")
    for start in (3, 11):
        quat = arr[start:start + 4]
        norm = float(np.linalg.norm(quat))
        if norm > 1e-8:
            quat = quat / norm
        else:
            quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if quat[0] < 0.0:
            quat = -quat
        arr[start:start + 4] = quat
    arr[7] = float(np.clip(arr[7], 0.0, 1.0))
    arr[15] = float(np.clip(arr[15], 0.0, 1.0))
    return arr


def _interp(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    return (1.0 - alpha) * a + alpha * b


def _quat_lerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    q = _interp(q0, q1, alpha)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def _plan_ee_target(env: Any, target_ee16: np.ndarray) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    target_ee16 = normalize_ee_action(target_ee16)
    left_result = env.robot.left_plan_path(target_ee16[:7])
    right_result = env.robot.right_plan_path(target_ee16[8:15])
    if left_result.get("status") != "Success":
        left_result = None
    if right_result.get("status") != "Success":
        right_result = None
    return left_result, right_result


def _sample_plan_position(plan: dict[str, Any], alpha: float) -> np.ndarray:
    positions = np.asarray(plan["position"], dtype=np.float64)
    if positions.shape[0] <= 1:
        return positions[-1]
    pos = float(np.clip(alpha, 0.0, 1.0)) * float(positions.shape[0] - 1)
    lo = int(np.floor(pos))
    hi = min(lo + 1, positions.shape[0] - 1)
    w = pos - lo
    return _interp(positions[lo], positions[hi], w)


def _current_qpos(env: Any, arm_tag: str) -> np.ndarray:
    if arm_tag == "left":
        return np.asarray(env.robot.get_left_arm_jointState()[:-1], dtype=np.float64)
    return np.asarray(env.robot.get_right_arm_jointState()[:-1], dtype=np.float64)


def _fixed_step_control_loop(
    env: Any,
    left_positions: np.ndarray,
    right_positions: np.ndarray,
    left_gripper_target: float,
    right_gripper_target: float,
    sim_steps: int,
    check_success_each_sim_step: bool,
) -> None:
    sim_steps = max(1, int(sim_steps))
    left_positions = np.asarray(left_positions, dtype=np.float64)
    right_positions = np.asarray(right_positions, dtype=np.float64)
    left_gripper_start = float(env.robot.get_left_gripper_val())
    right_gripper_start = float(env.robot.get_right_gripper_val())
    dt = float(env.scene.get_timestep())
    dt = max(dt, 1e-8)
    prev_left = _current_qpos(env, "left")
    prev_right = _current_qpos(env, "right")

    for step_idx in range(sim_steps):
        alpha = float(step_idx + 1) / float(sim_steps)
        left_idx = min(step_idx, left_positions.shape[0] - 1)
        right_idx = min(step_idx, right_positions.shape[0] - 1)
        left_target = left_positions[left_idx]
        right_target = right_positions[right_idx]
        left_vel = (left_target - prev_left) / dt
        right_vel = (right_target - prev_right) / dt
        env.robot.set_arm_joints(left_target, left_vel, "left")
        env.robot.set_arm_joints(right_target, right_vel, "right")
        env.robot.set_gripper(_interp(left_gripper_start, left_gripper_target, alpha), "left")
        env.robot.set_gripper(_interp(right_gripper_start, right_gripper_target, alpha), "right")
        env._update_kinematic_tasks()
        env.scene.step()
        if not env.transient_event:
            env._update_transient_checks()
        env._update_render()
        if check_success_each_sim_step and env.check_success():
            env.eval_success = True
            env.get_obs()
            if env.eval_video_path is not None:
                env._write_eval_video_frame()
            env._record_metrics_step()
            return
        prev_left = left_target
        prev_right = right_target

    if env.check_success():
        env.eval_success = True
        env.get_obs()
        if env.eval_video_path is not None:
            env._write_eval_video_frame()
    env._record_metrics_step()


def execute_fixed_step_action(
    env: Any,
    action: np.ndarray,
    action_type: str,
    sim_steps: int,
    check_success_each_sim_step: bool = False,
) -> None:
    if env.take_action_cnt == env.step_lim or env.eval_success:
        return

    if env.eval_video_path is not None:
        env._write_eval_video_frame()

    env.take_action_cnt += 1
    print(f"step: \033[92m{env.take_action_cnt} / {env.step_lim}\033[0m", end="\r")
    env._update_render()
    if env.render_freq:
        env.viewer.render()

    action_type = str(action_type).strip().lower()
    if action_type == "qpos":
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (14,):
            raise ValueError(f"Expected 14D qpos action, got shape {action.shape}")
        left_start = _current_qpos(env, "left")
        right_start = _current_qpos(env, "right")
        left_target = action[:6]
        left_gripper_target = float(action[6])
        right_target = action[7:13]
        right_gripper_target = float(action[13])
        alphas = (np.arange(int(sim_steps), dtype=np.float64) + 1.0) / float(max(1, int(sim_steps)))
        left_positions = np.stack([_interp(left_start, left_target, alpha) for alpha in alphas], axis=0)
        right_positions = np.stack([_interp(right_start, right_target, alpha) for alpha in alphas], axis=0)
    elif action_type == "ee":
        action = normalize_ee_action(np.asarray(action, dtype=np.float32))
        left_plan, right_plan = _plan_ee_target(env, action)
        left_start = _current_qpos(env, "left")
        right_start = _current_qpos(env, "right")
        alphas = (np.arange(int(sim_steps), dtype=np.float64) + 1.0) / float(max(1, int(sim_steps)))
        if left_plan is None:
            left_positions = np.repeat(left_start[None, :], max(1, int(sim_steps)), axis=0)
        else:
            left_positions = np.stack([_sample_plan_position(left_plan, alpha) for alpha in alphas], axis=0)
        if right_plan is None:
            right_positions = np.repeat(right_start[None, :], max(1, int(sim_steps)), axis=0)
        else:
            right_positions = np.stack([_sample_plan_position(right_plan, alpha) for alpha in alphas], axis=0)
        left_gripper_target = float(action[7])
        right_gripper_target = float(action[15])
    else:
        raise ValueError(f"Unsupported action_type={action_type!r}")

    _fixed_step_control_loop(
        env,
        left_positions=left_positions,
        right_positions=right_positions,
        left_gripper_target=left_gripper_target,
        right_gripper_target=right_gripper_target,
        sim_steps=max(1, int(sim_steps)),
        check_success_each_sim_step=bool(check_success_each_sim_step),
    )
