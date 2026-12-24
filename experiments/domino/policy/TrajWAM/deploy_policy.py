import json
import logging
import socket
import struct
import time
from collections import deque
from typing import Any, Dict, Optional

import numpy as np

from .action_execution import execute_fixed_step_action, normalize_ee_action

try:
    import msgpack
except ImportError:  # pragma: no cover
    msgpack = None

logger = logging.getLogger(__name__)


_STAGE_SPLIT_TASKS = frozenset(
    {
        "adjust_bottle",
        "dump_bin_bigbin",
        "grab_roller",
        "handover_block",
        "handover_mic",
        "hanging_mug",
        "move_can_pot",
        "move_playingcard_away",
        "place_a2b_left",
        "place_a2b_right",
        "place_bread_skillet",
        "place_can_basket",
        "place_object_basket",
        "put_bottles_dustbin",
        "put_object_cabinet",
        "rotate_qrcode",
        "scan_object",
        "shake_bottle",
        "shake_bottle_horizontally",
    }
)


def _debug_print(message: str) -> None:
    print(f"[MotionWAM] {message}", flush=True)


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported dtype: {obj.dtype}")
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }

    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }

    return obj


def _unpack_array(obj: Dict[bytes, Any]) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])

    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])

    return obj


def _make_packer() -> "msgpack.Packer":
    if msgpack is None:
        raise ImportError("Missing dependency `msgpack`. Please install it in the DOMINO environment.")
    return msgpack.Packer(default=_pack_array, use_bin_type=True)


def _unpackb(raw: bytes) -> Any:
    if msgpack is None:
        raise ImportError("Missing dependency `msgpack`. Please install it in the DOMINO environment.")
    return msgpack.unpackb(raw, object_hook=_unpack_array, raw=False)


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return default


def _parse_optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    return int(value)


def _is_valid_startup_mask_observation(
    result: Dict[str, Any],
    *,
    min_area: float,
    max_area: float,
) -> bool:
    if not bool(result.get("observed", False)):
        return False
    source = str(result.get("source", "")).strip().lower()
    if not source or source.startswith("fallback_"):
        return False
    area = float(result.get("mask_area", 0.0))
    return min_area <= area <= max_area


def _format_obs(observation: Dict[str, Any], prompt: str, task_name: Optional[str] = None) -> Dict[str, Any]:
    return {
        "observation.images.cam_high": np.asarray(
            observation["observation"]["head_camera"]["rgb"],
            dtype=np.uint8,
        ),
        "observation.images.cam_left_wrist": np.asarray(
            observation["observation"]["left_camera"]["rgb"],
            dtype=np.uint8,
        ),
        "observation.images.cam_right_wrist": np.asarray(
            observation["observation"]["right_camera"]["rgb"],
            dtype=np.uint8,
        ),
        "observation.state": np.asarray(observation["joint_action"]["vector"], dtype=np.float32),
        "task": str(prompt),
        "task_name": "" if task_name is None else str(task_name),
    }


def _extract_gripper_closure_state(
    observation: Dict[str, Any],
) -> tuple[float, float]:
    try:
        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "gripper_closure_window requires observation['joint_action']['vector'] "
            "to contain the 14-D qpos state."
        ) from exc
    if state.shape != (14,):
        raise ValueError(
            "gripper_closure_window requires a 14-D qpos state at "
            f"observation['joint_action']['vector']; got shape {state.shape}."
        )
    if not np.isfinite(state).all():
        raise ValueError(
            "gripper_closure_window requires finite values in the 14-D qpos state."
        )
    return float(state[6]), float(state[13])


def _resolve_trajectory_mask_target_actor(
    task_env: Any,
    actor_source: str = "target_actor",
) -> tuple[Optional[Any], str]:
    try:
        config = task_env.get_dynamic_motion_config()
    except Exception:
        config = None
    missing_dynamic_config = not isinstance(config, dict)
    if missing_dynamic_config:
        config = {}

    source = str(actor_source or "target_actor").strip().lower()
    if source == "check_z_actor":
        candidates = [
            ("check_z_actor", config.get("check_z_actor")),
            ("target_actor", config.get("target_actor")),
            ("eval_target_actor", getattr(task_env, "_eval_target_actor", None)),
        ]
    elif source == "eval_target_actor":
        candidates = [
            ("eval_target_actor", getattr(task_env, "_eval_target_actor", None)),
            ("target_actor", config.get("target_actor")),
            ("check_z_actor", config.get("check_z_actor")),
        ]
    else:
        candidates = [
            ("target_actor", config.get("target_actor")),
            ("eval_target_actor", getattr(task_env, "_eval_target_actor", None)),
            ("check_z_actor", config.get("check_z_actor")),
        ]

    if task_env.__class__.__name__ == "click_bell":
        candidates.append(("task_bell", getattr(task_env, "bell", None)))

    for label, actor in candidates:
        if actor is not None:
            return actor, label
    if missing_dynamic_config:
        return None, "missing_dynamic_config"
    return None, f"{source}_unresolved"


def _actor_name(actor: Any) -> Optional[str]:
    for candidate in (actor, getattr(actor, "actor", None)):
        if candidate is None:
            continue
        get_name = getattr(candidate, "get_name", None)
        name = get_name() if callable(get_name) else getattr(candidate, "name", None)
        if name is not None and str(name).strip():
            return str(name).strip()
    return None


def _target_gripper_contact(
    task_env: Any,
    actor_source: str = "target_actor",
) -> tuple[bool, Dict[str, Any]]:
    actor, source = _resolve_trajectory_mask_target_actor(task_env, actor_source)
    actor_name = _actor_name(actor)
    if actor_name is None:
        return False, {
            "actor_source": source,
            "actor_name": None,
            "contact_count": 0,
            "error": "target_actor_unresolved",
        }
    try:
        positions = task_env.get_gripper_actor_contact_position(actor_name)
        contact_count = len(positions)
    except Exception as exc:
        return False, {
            "actor_source": source,
            "actor_name": actor_name,
            "contact_count": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return contact_count > 0, {
        "actor_source": source,
        "actor_name": actor_name,
        "contact_count": int(contact_count),
        "error": None,
    }


def _binary_actor_mask(
    segmentation: np.ndarray,
    entity_id: int,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    labels = np.asarray(segmentation)
    if labels.ndim != 3 or labels.shape[2] < 2:
        raise ValueError(f"Expected SAPIEN Segmentation [H,W,>=2], got {labels.shape}.")
    if tuple(labels.shape[:2]) != tuple(expected_shape):
        raise ValueError(
            "SAPIEN segmentation/RGB shape mismatch: "
            f"segmentation={labels.shape[:2]}, rgb={expected_shape}."
        )
    return (labels[..., 1].astype(np.uint32) == np.uint32(entity_id)).astype(np.float32)


def _extract_gt_actor_mask(
    task_env: Any,
    observation: Dict[str, Any],
    actor_source: str,
) -> tuple[np.ndarray, Dict[str, Any]]:
    actor, source = _resolve_trajectory_mask_target_actor(task_env, actor_source)
    if actor is None:
        raise RuntimeError(f"Unable to resolve GT trajectory-mask actor: source={source}.")
    entity = getattr(actor, "actor", actor)
    entity_id = int(getattr(entity, "per_scene_id"))

    cameras = getattr(task_env, "cameras", None)
    camera_list = list(getattr(cameras, "static_camera_list", ()))
    camera_names = list(getattr(cameras, "static_camera_name", ()))
    head_camera = next(
        (camera for camera, name in zip(camera_list, camera_names) if name == "head_camera"),
        None,
    )
    if head_camera is None:
        raise RuntimeError("Unable to find DOMINO head_camera for GT actor segmentation.")

    rgb = np.asarray(observation["observation"]["head_camera"]["rgb"])
    segmentation = np.asarray(head_camera.get_picture("Segmentation"))
    mask = _binary_actor_mask(segmentation, entity_id, tuple(rgb.shape[:2]))
    get_name = getattr(actor, "get_name", None)
    actor_name = get_name() if callable(get_name) else getattr(entity, "name", "")
    return mask, {
        "actor_source": source,
        "actor_name": str(actor_name),
        "entity_id": entity_id,
        "area": float(mask.mean()),
    }


def _resolve_dynamic_target_world_position(task_env: Any) -> Optional[np.ndarray]:
    try:
        config = task_env.get_dynamic_motion_config()
    except Exception:
        config = None
    if not isinstance(config, dict):
        return None

    target_actor = getattr(task_env, "_eval_target_actor", None) or config.get("target_actor")
    if target_actor is None:
        return None
    return _actor_world_position(task_env, target_actor)


def _actor_world_position(task_env: Any, actor: Any) -> Optional[np.ndarray]:
    if actor is None:
        return None
    task_name = task_env.__class__.__name__
    try:
        if task_name == "click_bell" and hasattr(actor, "get_contact_point"):
            contact_point = actor.get_contact_point(0)
            if contact_point is not None and len(contact_point) >= 3:
                return np.asarray(contact_point[:3], dtype=np.float64)
    except Exception:
        pass
    try:
        return np.asarray(actor.get_pose().p, dtype=np.float64)
    except Exception:
        pass
    try:
        return np.asarray(actor.actor.get_pose().p, dtype=np.float64)
    except Exception:
        return None


def _resolve_trajectory_mask_target_world_position(
    task_env: Any,
    actor_source: str = "target_actor",
) -> tuple[Optional[np.ndarray], str]:
    actor, source = _resolve_trajectory_mask_target_actor(task_env, actor_source)
    world_position = _actor_world_position(task_env, actor)
    if world_position is not None and np.isfinite(world_position).all():
        return world_position, source
    return None, source


def _project_world_position_to_cam_high(
    world_position: np.ndarray,
    observation: Dict[str, Any],
) -> tuple[np.ndarray, bool]:
    camera_obs = observation["observation"]["head_camera"]
    rgb = np.asarray(camera_obs["rgb"])
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    intrinsic = np.asarray(camera_obs["intrinsic_cv"], dtype=np.float64)
    extrinsic = np.asarray(camera_obs["extrinsic_cv"], dtype=np.float64)

    point_h = np.concatenate([np.asarray(world_position, dtype=np.float64).reshape(3), np.ones(1)])
    cam_point = extrinsic @ point_h
    z = float(cam_point[2])
    valid = bool(np.isfinite(z) and z > 1e-8)
    if valid:
        uvw = intrinsic @ cam_point[:3]
        denom = float(uvw[2])
        valid = bool(abs(denom) > 1e-8 and np.all(np.isfinite(uvw)))
    if valid:
        u = float(uvw[0] / denom)
        v = float(uvw[1] / denom)
        valid = bool(0.0 <= u <= max(width - 1, 0) and 0.0 <= v <= max(height - 1, 0))
    else:
        u = float(width) / 2.0
        v = float(height) / 2.0

    center = np.array(
        [
            np.clip(u, 0.0, max(width - 1, 0)) / max(float(width - 1), 1.0),
            np.clip(v, 0.0, max(height - 1, 0)) / max(float(height - 1), 1.0),
        ],
        dtype=np.float32,
    )
    return center, valid


class MotionWAMTcpClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 29057,
        connect_timeout: float = 300.0,
        request_timeout: float = 600.0,
        retry_interval: float = 2.0,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.connect_timeout = float(connect_timeout)
        self.request_timeout = float(request_timeout)
        self.retry_interval = float(retry_interval)
        self._packer = _make_packer()
        self._sock: Optional[socket.socket] = None
        self.metadata: Dict[str, Any] = {}
        self._connect()

    def _connect(self) -> None:
        deadline = time.time() + self.connect_timeout
        last_err: Optional[BaseException] = None
        while time.time() < deadline:
            try:
                sock = socket.create_connection(
                    (self.host, self.port),
                    timeout=min(10.0, self.request_timeout),
                )
                sock.settimeout(self.request_timeout)
                self._sock = sock
                ret = self.call({"cmd": "health"})
                self.metadata = dict(ret.get("metadata", {}) or {})
                _debug_print(
                    "connected to server "
                    f"{self.host}:{self.port} | metadata={self.metadata}"
                )
                return
            except Exception as err:
                last_err = err
                self.close()
                time.sleep(self.retry_interval)

        raise ConnectionError(
            f"Failed to connect to MotionWAM server at {self.host}:{self.port} "
            f"within {self.connect_timeout:.1f}s. Last error: {last_err}"
        )

    @staticmethod
    def _recv_exact(sock: socket.socket, num_bytes: int) -> bytes:
        chunks = []
        remaining = int(num_bytes)
        while remaining > 0:
            chunk = sock.recv(remaining)
            if not chunk:
                raise ConnectionError("Connection closed while receiving data.")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._sock is None:
            self._connect()
        assert self._sock is not None

        try:
            body = self._packer.pack(payload)
            self._sock.sendall(struct.pack(">I", len(body)))
            self._sock.sendall(body)
            header = self._recv_exact(self._sock, 4)
            response_size = struct.unpack(">I", header)[0]
            response = _unpackb(self._recv_exact(self._sock, response_size))
        except Exception:
            self.close()
            raise

        if not response.get("ok", False):
            traceback_text = response.get("traceback", "")
            raise RuntimeError(
                "MotionWAM server returned an error:\n"
                f"{response.get('error', 'unknown error')}\n{traceback_text}"
            )
        return response

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class MotionWAMTcpPolicy:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 29057,
        connect_timeout: float = 300.0,
        request_timeout: float = 600.0,
        retry_once: bool = True,
        robot_history_enabled: bool = False,
        robot_history_num_steps: int = 5,
        robot_history_stride: int = 4,
        action_type: str = "qpos",
        action_executor: str = "planned",
        action_exec_sim_steps: int = 15,
        action_check_success_each_sim_step: bool = False,
        trajectory_mask_observe_enabled: bool = True,
        trajectory_mask_observe_stride: int = 4,
        trajectory_mask_target_hint_enabled: bool = False,
        trajectory_mask_target_hint_actor_source: str = "target_actor",
        trajectory_mask_segmentation_mode: str = "grounded_sam2",
        trajectory_mask_bootstrap_mode: str = "none",
        trajectory_mask_startup_gate_enabled: bool = False,
        trajectory_mask_startup_gate_min_area: float = 1e-4,
        trajectory_mask_startup_gate_max_area: float = 0.25,
        trajectory_mask_startup_gate_consecutive: int = 1,
        trajectory_control_gate_mode: str = "none",
        trajectory_control_gate_contact_consecutive: int = 1,
        trajectory_control_gate_gripper_close_threshold: float = 0.95,
        trajectory_control_gate_gripper_close_consecutive: int = 1,
        trajectory_control_gate_gripper_poll_stride: int = 0,
        trajectory_control_gate_gripper_immediate_replan: bool = False,
    ) -> None:
        self.client = MotionWAMTcpClient(
            host=host,
            port=port,
            connect_timeout=connect_timeout,
            request_timeout=request_timeout,
        )
        self.retry_once = bool(retry_once)
        self.pending_actions: deque[np.ndarray] = deque()
        self._needs_reset = True
        self._prompt: Optional[str] = None
        self._logged_first_request = False
        self._logged_first_response = False
        self.action_type = str(action_type).strip().lower()
        if self.action_type not in {"qpos", "ee"}:
            raise ValueError(f"Unsupported MotionWAM action_type={action_type!r}. Expected 'qpos' or 'ee'.")
        self.action_dim = 14 if self.action_type == "qpos" else 16
        self.action_executor = str(action_executor).strip().lower()
        if self.action_executor not in {"planned", "fixed_step"}:
            raise ValueError(
                f"Unsupported MotionWAM action_executor={action_executor!r}. "
                "Expected 'planned' or 'fixed_step'."
            )
        self.action_exec_sim_steps = int(max(1, action_exec_sim_steps))
        self.action_check_success_each_sim_step = bool(action_check_success_each_sim_step)
        server_action_type = str(self.client.metadata.get("action_type", "")).strip().lower()
        server_action_dim = self.client.metadata.get("action_dim")
        if server_action_type and server_action_type != self.action_type:
            raise ValueError(
                "MotionWAM client/server action type mismatch: "
                f"client={self.action_type!r}, server={server_action_type!r}. "
                "Set MOTIONWAM_ACTION_TYPE to match the checkpoint."
            )
        if server_action_dim not in {None, ""} and int(server_action_dim) != self.action_dim:
            raise ValueError(
                "MotionWAM client/server action dim mismatch: "
                f"client={self.action_dim}, server={server_action_dim}."
            )
        self.robot_history_enabled = bool(robot_history_enabled)
        self.robot_history_num_steps = int(max(1, robot_history_num_steps))
        self.robot_history_stride = int(max(1, robot_history_stride))
        self.robot_history: deque[Dict[str, Any]] = deque(maxlen=4096)
        self.robot_history_by_step: Dict[int, Dict[str, Any]] = {}
        self.last_executed_action: Optional[np.ndarray] = None
        self.trajectory_mask_observe_enabled = bool(trajectory_mask_observe_enabled)
        self.trajectory_mask_observe_stride = int(max(1, trajectory_mask_observe_stride))
        self.trajectory_mask_target_hint_enabled = bool(trajectory_mask_target_hint_enabled)
        self.trajectory_mask_target_hint_actor_source = str(
            trajectory_mask_target_hint_actor_source or "target_actor"
        ).strip().lower()
        self.trajectory_mask_segmentation_mode = str(
            trajectory_mask_segmentation_mode or "grounded_sam2"
        ).strip().lower()
        self.trajectory_mask_segmentation_mode = {
            "gt": "gt_actor",
            "oracle": "gt_actor",
            "actor_segmentation": "gt_actor",
        }.get(self.trajectory_mask_segmentation_mode, self.trajectory_mask_segmentation_mode)
        self.trajectory_mask_bootstrap_mode = str(
            trajectory_mask_bootstrap_mode or "none"
        ).strip().lower()
        if self.trajectory_mask_bootstrap_mode not in {"none", "linear_velocity"}:
            raise ValueError(
                "trajectory_mask_bootstrap_mode must be one of: none, linear_velocity."
            )
        if self.trajectory_mask_bootstrap_mode == "linear_velocity":
            if self.action_type != "qpos" or self.action_executor != "planned":
                raise ValueError(
                    "linear_velocity mask bootstrap currently requires qpos + planned execution."
                )
        self.trajectory_mask_startup_gate_enabled = bool(
            trajectory_mask_startup_gate_enabled
        )
        self.trajectory_mask_startup_gate_min_area = float(
            trajectory_mask_startup_gate_min_area
        )
        self.trajectory_mask_startup_gate_max_area = float(
            trajectory_mask_startup_gate_max_area
        )
        self.trajectory_mask_startup_gate_consecutive = int(
            trajectory_mask_startup_gate_consecutive
        )
        if not (
            0.0 <= self.trajectory_mask_startup_gate_min_area
            < self.trajectory_mask_startup_gate_max_area
            <= 1.0
        ):
            raise ValueError(
                "trajectory mask startup gate areas must satisfy "
                "0 <= min_area < max_area <= 1."
            )
        if self.trajectory_mask_startup_gate_consecutive <= 0:
            raise ValueError(
                "trajectory_mask_startup_gate_consecutive must be positive."
            )
        if self.trajectory_mask_startup_gate_enabled and self.action_type != "qpos":
            raise ValueError("trajectory mask startup gate currently requires qpos actions.")
        self._trajectory_mask_startup_acquired = not self.trajectory_mask_startup_gate_enabled
        self._trajectory_mask_startup_valid_streak = 0
        self._trajectory_mask_bootstrap_warmup_complete = False
        self._last_mask_observe_step: Optional[int] = None
        self.trajectory_control_gate_mode = str(
            trajectory_control_gate_mode or "none"
        ).strip().lower()
        if self.trajectory_control_gate_mode not in {
            "none",
            "oracle_contact_window",
            "gripper_closure_window",
        }:
            raise ValueError(
                "trajectory_control_gate_mode must be one of: none, "
                "oracle_contact_window, gripper_closure_window."
            )
        self.trajectory_control_gate_contact_consecutive = int(
            trajectory_control_gate_contact_consecutive
        )
        if self.trajectory_control_gate_contact_consecutive <= 0:
            raise ValueError("trajectory_control_gate_contact_consecutive must be positive.")
        self.trajectory_control_gate_gripper_close_threshold = float(
            trajectory_control_gate_gripper_close_threshold
        )
        if not 0.0 <= self.trajectory_control_gate_gripper_close_threshold <= 1.0:
            raise ValueError(
                "trajectory_control_gate_gripper_close_threshold must be in [0, 1]."
            )
        self.trajectory_control_gate_gripper_close_consecutive = int(
            trajectory_control_gate_gripper_close_consecutive
        )
        if self.trajectory_control_gate_gripper_close_consecutive <= 0:
            raise ValueError(
                "trajectory_control_gate_gripper_close_consecutive must be positive."
            )
        self.trajectory_control_gate_gripper_poll_stride = int(
            trajectory_control_gate_gripper_poll_stride
        )
        if self.trajectory_control_gate_gripper_poll_stride < 0:
            raise ValueError(
                "trajectory_control_gate_gripper_poll_stride must be non-negative."
            )
        self.trajectory_control_gate_gripper_immediate_replan = bool(
            trajectory_control_gate_gripper_immediate_replan
        )
        if (
            self.trajectory_control_gate_mode == "gripper_closure_window"
            and self.action_type != "qpos"
        ):
            raise ValueError("gripper_closure_window requires qpos actions.")
        self._trajectory_control_handoff_latched = False
        self._trajectory_control_contact_streak = 0
        self._trajectory_control_closure_streak = 0
        self._last_trajectory_control_closure_poll_step: Optional[int] = None
        _debug_print(
            "policy initialized | "
            f"action_type={self.action_type} | action_dim={self.action_dim} | "
            f"action_executor={self.action_executor} | "
            f"action_exec_sim_steps={self.action_exec_sim_steps} | "
            f"action_check_success_each_sim_step={self.action_check_success_each_sim_step} | "
            f"robot_history={self.robot_history_enabled} | "
            f"trajectory_mask_observe={self.trajectory_mask_observe_enabled} | "
            f"trajectory_mask_observe_stride={self.trajectory_mask_observe_stride} | "
            f"trajectory_mask_bootstrap={self.trajectory_mask_bootstrap_mode} | "
            f"trajectory_mask_startup_gate={self.trajectory_mask_startup_gate_enabled} | "
            f"trajectory_mask_startup_gate_area="
            f"[{self.trajectory_mask_startup_gate_min_area:.6f}, "
            f"{self.trajectory_mask_startup_gate_max_area:.6f}] | "
            f"trajectory_mask_startup_gate_consecutive="
            f"{self.trajectory_mask_startup_gate_consecutive} | "
            f"trajectory_mask_target_hint={self.trajectory_mask_target_hint_enabled} | "
            f"trajectory_mask_target_hint_actor_source={self.trajectory_mask_target_hint_actor_source} | "
            f"trajectory_mask_segmentation_mode={self.trajectory_mask_segmentation_mode} | "
            f"trajectory_control_gate_mode={self.trajectory_control_gate_mode} | "
            f"trajectory_control_gate_contact_consecutive="
            f"{self.trajectory_control_gate_contact_consecutive} | "
            f"trajectory_control_gate_gripper_close_threshold="
            f"{self.trajectory_control_gate_gripper_close_threshold:.4f} | "
            f"trajectory_control_gate_gripper_close_consecutive="
            f"{self.trajectory_control_gate_gripper_close_consecutive} | "
            f"trajectory_control_gate_gripper_poll_stride="
            f"{self.trajectory_control_gate_gripper_poll_stride} | "
            f"trajectory_control_gate_gripper_immediate_replan="
            f"{self.trajectory_control_gate_gripper_immediate_replan}"
        )

    def _call_server(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return self.client.call(payload)
        except (ConnectionError, OSError, TimeoutError, socket.timeout):
            if not self.retry_once:
                raise
            _debug_print("server connection failed; reconnecting once")
            self.client.close()
            self.client._connect()
            return self.client.call(payload)

    def mark_reset(self) -> None:
        self.pending_actions.clear()
        self._needs_reset = True
        self._prompt = None
        self._logged_first_request = False
        self._logged_first_response = False
        self.robot_history.clear()
        self.robot_history_by_step.clear()
        self.last_executed_action = None
        self._last_mask_observe_step = None
        self._trajectory_mask_bootstrap_warmup_complete = False
        self._trajectory_mask_startup_acquired = not self.trajectory_mask_startup_gate_enabled
        self._trajectory_mask_startup_valid_streak = 0
        self._trajectory_control_handoff_latched = False
        self._trajectory_control_contact_streak = 0
        self._trajectory_control_closure_streak = 0
        self._last_trajectory_control_closure_poll_step = None

    @staticmethod
    def _normalize_ee_action(action: np.ndarray) -> np.ndarray:
        return normalize_ee_action(action)

    def _ensure_initialized(self, task_env: Any) -> None:
        if not self._needs_reset:
            return

        self._prompt = task_env.get_instruction()
        episode_idx = int(getattr(task_env, "test_num", 0))
        ret = self._call_server({
            "cmd": "reset",
            "prompt": self._prompt,
            "episode_index": episode_idx,
        })
        _debug_print(f"episode reset | prompt={self._prompt} | server={ret.get('result', {})}")
        self._needs_reset = False

    def finalize_episode(self) -> None:
        try:
            ret = self._call_server({"cmd": "finalize_episode"})
        except Exception as exc:
            logger.warning("Failed to finalize MotionWAM mask expert video: %s", exc)
            return
        result = ret.get("result", {})
        if result.get("written", False):
            _debug_print(
                "trajectory mask expert video saved | "
                f"frames={result.get('frames')} | path={result.get('video_path')}"
            )

    def needs_observation(self, task_env: Any) -> bool:
        """Return whether the next queued action needs a freshly rendered observation."""
        if self._needs_reset or not self.pending_actions:
            return True
        if (
            self.trajectory_mask_startup_gate_enabled
            and not self._trajectory_mask_startup_acquired
        ):
            return True
        if self.robot_history_enabled:
            return True
        if (
            self.trajectory_mask_bootstrap_mode != "none"
            and not self._trajectory_mask_bootstrap_warmup_complete
        ):
            return True
        if self._should_poll_gripper_closure(task_env):
            return True
        if not self.trajectory_mask_observe_enabled:
            return False

        step = int(getattr(task_env, "take_action_cnt", 0))
        return (
            self._last_mask_observe_step is None
            or step - int(self._last_mask_observe_step) >= self.trajectory_mask_observe_stride
        )

    def _should_poll_gripper_closure(self, task_env: Any) -> bool:
        if (
            self.trajectory_control_gate_mode != "gripper_closure_window"
            or self.trajectory_control_gate_gripper_poll_stride <= 0
            or self._trajectory_control_handoff_latched
            or not self.pending_actions
            or task_env.__class__.__name__ not in _STAGE_SPLIT_TASKS
        ):
            return False
        step = int(getattr(task_env, "take_action_cnt", 0))
        return (
            self._last_trajectory_control_closure_poll_step is None
            or step - int(self._last_trajectory_control_closure_poll_step)
            >= self.trajectory_control_gate_gripper_poll_stride
        )

    def _poll_gripper_closure(
        self,
        task_env: Any,
        observation: Dict[str, Any],
    ) -> bool:
        if not self._should_poll_gripper_closure(task_env):
            return False
        step = int(getattr(task_env, "take_action_cnt", 0))
        was_latched = self._trajectory_control_handoff_latched
        payload: Dict[str, Any] = {}
        self._attach_trajectory_control_gate(payload, task_env, observation)
        self._last_trajectory_control_closure_poll_step = step
        metadata = payload["trajectory_control_gate_metadata"]
        newly_latched = not was_latched and self._trajectory_control_handoff_latched
        discarded_actions = 0
        if newly_latched and self.trajectory_control_gate_gripper_immediate_replan:
            discarded_actions = len(self.pending_actions)
            self.pending_actions.clear()
        _debug_print(
            "trajectory control gate poll | "
            f"step={step} | task={metadata.get('task')} | "
            f"left_gripper={metadata.get('left_gripper')} | "
            f"right_gripper={metadata.get('right_gripper')} | "
            f"closure_trigger={metadata.get('closure_trigger')} | "
            f"closure_streak={metadata.get('closure_streak')} | "
            f"handoff_latched={metadata.get('handoff_latched')} | "
            f"newly_latched={newly_latched} | "
            f"immediate_replan={self.trajectory_control_gate_gripper_immediate_replan} | "
            f"discarded_actions={discarded_actions}"
        )
        return newly_latched

    def _record_robot_history(self, task_env: Any, observation: Dict[str, Any]) -> None:
        if not self.robot_history_enabled:
            return
        step = int(getattr(task_env, "take_action_cnt", len(self.robot_history)))
        if step in self.robot_history_by_step:
            return
        state = np.asarray(_format_obs(observation, self._prompt or "").get("observation.state"), dtype=np.float32)
        prev_action = (
            np.zeros((self.action_dim,), dtype=np.float32)
            if self.last_executed_action is None
            else np.asarray(self.last_executed_action, dtype=np.float32)
        )
        if prev_action.shape != (self.action_dim,):
            prev_action = np.zeros((self.action_dim,), dtype=np.float32)
        if self.action_type == "ee":
            prev_action = self._normalize_ee_action(prev_action)
        row = {
            "step": step,
            "state": state,
            "prev_action": prev_action,
            "valid": True,
        }
        self.robot_history.append(row)
        self.robot_history_by_step[step] = row

    def _find_robot_history_row(self, target_step: int) -> Optional[Dict[str, Any]]:
        row = self.robot_history_by_step.get(int(target_step))
        if row is not None:
            return row
        for item in reversed(self.robot_history):
            if int(item["step"]) <= int(target_step):
                return item
        return None

    def _build_robot_history_payload(self, step: int) -> Dict[str, np.ndarray]:
        if not self.robot_history_enabled:
            return {}
        offsets = [
            -(self.robot_history_num_steps - 1 - i) * self.robot_history_stride
            for i in range(self.robot_history_num_steps)
        ]
        rows = [self._find_robot_history_row(int(step + offset)) for offset in offsets]
        first_valid = next((row for row in rows if row is not None), None)
        if first_valid is None:
            return {}
        state_dim = int(np.asarray(first_valid["state"]).shape[-1])
        action_dim = int(np.asarray(first_valid["prev_action"]).shape[-1])
        states = np.zeros((len(offsets), state_dim), dtype=np.float32)
        actions = np.zeros((len(offsets), action_dim), dtype=np.float32)
        mask = np.zeros((len(offsets),), dtype=bool)
        for idx, row in enumerate(rows):
            if row is None:
                continue
            states[idx] = np.asarray(row["state"], dtype=np.float32)
            actions[idx] = np.asarray(row["prev_action"], dtype=np.float32)
            mask[idx] = bool(row.get("valid", False))
        return {
            "robot_history_state": states,
            "robot_history_action": actions,
            "robot_history_time_s": np.asarray([offset / 30.0 for offset in offsets], dtype=np.float32),
            "robot_history_mask": mask,
        }

    def _attach_trajectory_mask_target_hint(
        self,
        payload_obs: Dict[str, Any],
        task_env: Any,
        observation: Dict[str, Any],
    ) -> None:
        if not self.trajectory_mask_target_hint_enabled:
            payload_obs["trajectory_mask_target_center_valid"] = False
            return
        world_position, source = _resolve_trajectory_mask_target_world_position(
            task_env,
            actor_source=self.trajectory_mask_target_hint_actor_source,
        )
        if world_position is None:
            payload_obs["trajectory_mask_target_center_valid"] = False
            payload_obs["trajectory_mask_target_center_source"] = source
            return
        center, valid = _project_world_position_to_cam_high(world_position, observation)
        payload_obs["trajectory_mask_target_center"] = center.astype(np.float32)
        payload_obs["trajectory_mask_target_center_valid"] = bool(valid)
        payload_obs["trajectory_mask_target_center_source"] = source
        payload_obs["trajectory_mask_target_world_position"] = np.asarray(
            world_position,
            dtype=np.float32,
        )

    def _attach_trajectory_mask_inputs(
        self,
        payload_obs: Dict[str, Any],
        task_env: Any,
        observation: Dict[str, Any],
    ) -> None:
        self._attach_trajectory_mask_target_hint(payload_obs, task_env, observation)
        if self.trajectory_mask_segmentation_mode != "gt_actor":
            return
        mask, metadata = _extract_gt_actor_mask(
            task_env,
            observation,
            self.trajectory_mask_target_hint_actor_source,
        )
        payload_obs["trajectory_mask_gt_actor"] = mask
        payload_obs["trajectory_mask_gt_actor_metadata"] = metadata

    def _attach_trajectory_control_gate(
        self,
        payload_obs: Dict[str, Any],
        task_env: Any,
        observation: Dict[str, Any],
    ) -> None:
        if self.trajectory_control_gate_mode == "none":
            return

        task_name = task_env.__class__.__name__
        stage_split = task_name in _STAGE_SPLIT_TASKS
        contact = False
        contact_info: Dict[str, Any] = {
            "actor_source": None,
            "actor_name": None,
            "contact_count": 0,
            "error": None,
        }
        left_gripper: Optional[float] = None
        right_gripper: Optional[float] = None
        closure_trigger = False
        if self.trajectory_control_gate_mode == "gripper_closure_window":
            left_gripper, right_gripper = _extract_gripper_closure_state(observation)
            closure_trigger = (
                left_gripper < self.trajectory_control_gate_gripper_close_threshold
                or right_gripper < self.trajectory_control_gate_gripper_close_threshold
            )

        if (
            self.trajectory_control_gate_mode == "oracle_contact_window"
            and stage_split
            and not self._trajectory_control_handoff_latched
        ):
            contact, contact_info = _target_gripper_contact(
                task_env,
                self.trajectory_mask_target_hint_actor_source,
            )
            self._trajectory_control_contact_streak = (
                self._trajectory_control_contact_streak + 1 if contact else 0
            )
            if (
                self._trajectory_control_contact_streak
                >= self.trajectory_control_gate_contact_consecutive
            ):
                self._trajectory_control_handoff_latched = True
        elif (
            self.trajectory_control_gate_mode == "gripper_closure_window"
            and stage_split
            and not self._trajectory_control_handoff_latched
        ):
            self._trajectory_control_closure_streak = (
                self._trajectory_control_closure_streak + 1 if closure_trigger else 0
            )
            if (
                self._trajectory_control_closure_streak
                >= self.trajectory_control_gate_gripper_close_consecutive
            ):
                self._trajectory_control_handoff_latched = True

        window_enabled = not (stage_split and self._trajectory_control_handoff_latched)
        payload_obs["trajectory_control_window_gate"] = float(window_enabled)
        payload_obs["trajectory_control_gate_metadata"] = {
            "mode": self.trajectory_control_gate_mode,
            "policy": "window_start_all_or_none",
            "task": task_name,
            "phase_class": "stage_split" if stage_split else "always_mask",
            "window_control_enabled": bool(window_enabled),
            "handoff_latched": bool(self._trajectory_control_handoff_latched),
            "contact": bool(contact),
            "contact_streak": int(self._trajectory_control_contact_streak),
            "contact_consecutive_required": int(
                self.trajectory_control_gate_contact_consecutive
            ),
            "left_gripper": left_gripper,
            "right_gripper": right_gripper,
            "closure_trigger": bool(closure_trigger),
            "closure_streak": int(self._trajectory_control_closure_streak),
            "gripper_close_threshold": float(
                self.trajectory_control_gate_gripper_close_threshold
            ),
            "gripper_close_consecutive_required": int(
                self.trajectory_control_gate_gripper_close_consecutive
            ),
            **contact_info,
        }

    def _fill_action_queue(self, task_env: Any, observation: Dict[str, Any]) -> None:
        if self._prompt is None:
            raise RuntimeError("MotionWAM prompt is not initialized.")
        start_step = int(getattr(task_env, "take_action_cnt", len(self.robot_history)))
        self._record_robot_history(task_env, observation)
        payload_obs = _format_obs(
            observation,
            self._prompt,
            task_name=getattr(task_env, "__class__", type(task_env)).__name__,
        )
        payload_obs["trajectory_mask_step"] = int(start_step)
        self._attach_trajectory_mask_inputs(payload_obs, task_env, observation)
        self._attach_trajectory_control_gate(payload_obs, task_env, observation)
        if self.trajectory_control_gate_mode == "gripper_closure_window":
            self._last_trajectory_control_closure_poll_step = int(start_step)
        payload_obs.update(self._build_robot_history_payload(start_step))
        if not self._logged_first_request:
            _debug_print("sending first observation chunk")
            self._logged_first_request = True

        ret = self._call_server({"cmd": "infer", "obs": payload_obs})
        self._last_mask_observe_step = int(start_step)
        mask_debug = ret.get("trajectory_mask_debug")
        if isinstance(mask_debug, dict):
            observe_debug = mask_debug.get("observe", {})
            if not isinstance(observe_debug, dict):
                observe_debug = {}
            segment_info = observe_debug.get("segment_info", {})
            if not isinstance(segment_info, dict):
                segment_info = {}
            _debug_print(
                "trajectory mask diagnostic | "
                f"step={start_step} | source={observe_debug.get('source')} | "
                f"current_area={float(observe_debug.get('mask_area', 0.0)):.4f} | "
                f"target_valid={bool(observe_debug.get('target_center_valid', False))} | "
                f"target_source={observe_debug.get('target_center_source')} | "
                f"trajectory_source={mask_debug.get('trajectory_source')} | "
                f"history_complete={mask_debug.get('history_complete')} | "
                f"velocity={mask_debug.get('bootstrap_velocity_xy_px_per_step')} | "
                f"switch_step={mask_debug.get('bootstrap_switch_step')} | "
                f"history_area={mask_debug.get('history_area')} | "
                f"future_area={mask_debug.get('future_area')} | "
                f"control_area={mask_debug.get('control_area')} | "
                f"error={segment_info.get('error')!r}"
            )
        gate_debug = ret.get("trajectory_control_gate_debug")
        if isinstance(gate_debug, dict):
            _debug_print(
                "trajectory control gate | "
                f"step={start_step} | task={gate_debug.get('task')} | "
                f"phase={gate_debug.get('phase_class')} | "
                f"enabled={gate_debug.get('window_control_enabled')} | "
                f"handoff_latched={gate_debug.get('handoff_latched')} | "
                f"contact={gate_debug.get('contact')} | "
                f"contact_streak={gate_debug.get('contact_streak')} | "
                f"left_gripper={gate_debug.get('left_gripper')} | "
                f"right_gripper={gate_debug.get('right_gripper')} | "
                f"closure_trigger={gate_debug.get('closure_trigger')} | "
                f"closure_streak={gate_debug.get('closure_streak')} | "
                f"mode={gate_debug.get('mode')} | "
                f"gripper_close_threshold={gate_debug.get('gripper_close_threshold')}"
            )
        action_output_diagnostic = ret.get("action_output_diagnostic")
        if isinstance(action_output_diagnostic, dict):
            _debug_print(
                "action output diagnostic | "
                f"step={start_step} | "
                f"norm=[{float(action_output_diagnostic.get('normalized_min', 0.0)):.4f}, "
                f"{float(action_output_diagnostic.get('normalized_max', 0.0)):.4f}] | "
                f"denorm=[{float(action_output_diagnostic.get('denormalized_min', 0.0)):.4f}, "
                f"{float(action_output_diagnostic.get('denormalized_max', 0.0)):.4f}] | "
                f"max_target_current_delta="
                f"{float(action_output_diagnostic.get('max_abs_target_current_delta', float('nan'))):.4f}"
            )
            _debug_print(
                "action output diagnostic detail | "
                f"step={start_step} | "
                + json.dumps(action_output_diagnostic, separators=(",", ":"))
            )
        action_chunk = np.asarray(ret["action"], dtype=np.float32)
        if action_chunk.ndim != 2:
            raise ValueError(f"Expected MotionWAM action shape [T, A], got {action_chunk.shape}")
        if action_chunk.shape[1] != self.action_dim:
            raise ValueError(
                f"Expected {self.action_dim}D {self.action_type} action, got {action_chunk.shape}"
            )
        for action in action_chunk:
            if self.action_type == "ee":
                action = self._normalize_ee_action(action)
            self.pending_actions.append(np.asarray(action, dtype=np.float32))

        if not self._logged_first_response:
            _debug_print(
                "first action chunk received | "
                f"shape={tuple(action_chunk.shape)} | server_timing={ret.get('server_timing')}"
            )
            self._logged_first_response = True

    def _run_mask_bootstrap_warmup(self, task_env: Any, observation: Dict[str, Any]) -> bool:
        if self.trajectory_mask_bootstrap_mode != "linear_velocity":
            return False
        if self._trajectory_mask_bootstrap_warmup_complete:
            return False
        if self._prompt is None:
            raise RuntimeError("MotionWAM prompt is not initialized.")

        step = int(getattr(task_env, "take_action_cnt", 0))
        payload_obs = _format_obs(
            observation,
            self._prompt,
            task_name=getattr(task_env, "__class__", type(task_env)).__name__,
        )
        payload_obs["trajectory_mask_step"] = step
        self._attach_trajectory_mask_inputs(payload_obs, task_env, observation)
        ret = self._call_server({"cmd": "observe_mask", "obs": payload_obs, "step": step})
        result = ret.get("result", {})
        if not result.get("observed", False):
            raise RuntimeError(f"Failed to collect bootstrap mask at step {step}: {result}")
        self._last_mask_observe_step = step

        hold_action = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        if hold_action.shape != (self.action_dim,):
            raise ValueError(
                f"Expected {self.action_dim}D qpos hold action, got {hold_action.shape}."
            )
        task_env.take_action(hold_action, action_type="qpos")
        self.last_executed_action = hold_action.copy()
        self._trajectory_mask_bootstrap_warmup_complete = True
        _debug_print(
            "trajectory mask bootstrap warmup | "
            f"observed_step={step} | source={result.get('source')} | "
            f"area={float(result.get('mask_area', 0.0)):.4f} | "
            f"next_step={int(getattr(task_env, 'take_action_cnt', step + 1))}"
        )
        return True

    def _run_trajectory_mask_startup_gate(
        self,
        task_env: Any,
        observation: Dict[str, Any],
    ) -> bool:
        if (
            not self.trajectory_mask_startup_gate_enabled
            or self._trajectory_mask_startup_acquired
        ):
            return False
        if self._prompt is None:
            raise RuntimeError("MotionWAM prompt is not initialized.")

        step = int(getattr(task_env, "take_action_cnt", 0))
        payload_obs = _format_obs(
            observation,
            self._prompt,
            task_name=getattr(task_env, "__class__", type(task_env)).__name__,
        )
        payload_obs["trajectory_mask_step"] = step
        self._attach_trajectory_mask_inputs(payload_obs, task_env, observation)
        ret = self._call_server({"cmd": "observe_mask", "obs": payload_obs, "step": step})
        result = ret.get("result", {})
        self._last_mask_observe_step = step

        valid = _is_valid_startup_mask_observation(
            result,
            min_area=self.trajectory_mask_startup_gate_min_area,
            max_area=self.trajectory_mask_startup_gate_max_area,
        )
        self._trajectory_mask_startup_valid_streak = (
            self._trajectory_mask_startup_valid_streak + 1 if valid else 0
        )
        _debug_print(
            "trajectory mask startup gate | "
            f"step={step} | source={result.get('source')} | "
            f"area={float(result.get('mask_area', 0.0)):.4f} | "
            f"valid={valid} | streak={self._trajectory_mask_startup_valid_streak}/"
            f"{self.trajectory_mask_startup_gate_consecutive}"
        )
        if (
            self._trajectory_mask_startup_valid_streak
            >= self.trajectory_mask_startup_gate_consecutive
        ):
            self._trajectory_mask_startup_acquired = True
            _debug_print(f"trajectory mask startup gate acquired | step={step}")
            return False

        hold_action = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        if hold_action.shape != (self.action_dim,):
            raise ValueError(
                f"Expected {self.action_dim}D qpos hold action, got {hold_action.shape}."
            )
        task_env.take_action(hold_action, action_type="qpos")
        self.last_executed_action = hold_action.copy()
        return True

    def eval_once(self, task_env: Any, observation: Dict[str, Any]) -> None:
        self._ensure_initialized(task_env)
        self._record_robot_history(task_env, observation)
        if self._run_trajectory_mask_startup_gate(task_env, observation):
            return
        if self._run_mask_bootstrap_warmup(task_env, observation):
            return
        self._poll_gripper_closure(task_env, observation)
        if self.trajectory_mask_observe_enabled and self.pending_actions:
            step = int(getattr(task_env, "take_action_cnt", 0))
            should_observe = (
                self._last_mask_observe_step is None
                or step - int(self._last_mask_observe_step) >= self.trajectory_mask_observe_stride
            )
            if should_observe:
                payload_obs = _format_obs(
                    observation,
                    self._prompt or "",
                    task_name=getattr(task_env, "__class__", type(task_env)).__name__,
                )
                payload_obs["trajectory_mask_step"] = int(step)
                self._attach_trajectory_mask_inputs(payload_obs, task_env, observation)
                ret = self._call_server({"cmd": "observe_mask", "obs": payload_obs, "step": int(step)})
                self._last_mask_observe_step = int(step)
                result = ret.get("result", {})
                if result.get("observed", False):
                    segment_info = result.get("segment_info", {})
                    if not isinstance(segment_info, dict):
                        segment_info = {}
                    _debug_print(
                        "trajectory mask observed | "
                        f"step={step} | source={result.get('source')} | "
                        f"area={float(result.get('mask_area', 0.0)):.4f} | "
                        f"target_valid={bool(result.get('target_center_valid', False))} | "
                        f"target_source={result.get('target_center_source')} | "
                        f"error={segment_info.get('error')!r}"
                    )
        if not self.pending_actions:
            self._fill_action_queue(task_env, observation)

        if not self.pending_actions:
            logger.warning("No MotionWAM action generated; skipping this step.")
            return

        action = self.pending_actions.popleft()
        if self.action_executor == "fixed_step":
            execute_fixed_step_action(
                task_env,
                action,
                action_type=self.action_type,
                sim_steps=self.action_exec_sim_steps,
                check_success_each_sim_step=self.action_check_success_each_sim_step,
            )
        else:
            task_env.take_action(action, action_type=self.action_type)
        self.last_executed_action = np.asarray(action, dtype=np.float32)


def encode_obs(observation: Dict[str, Any]) -> Dict[str, Any]:
    return observation


def get_model(usr_args: Dict[str, Any]) -> MotionWAMTcpPolicy:
    host = usr_args.get("fastwam_host", "127.0.0.1")
    port = int(usr_args.get("fastwam_port", usr_args.get("port", 29057)))
    connect_timeout = float(usr_args.get("fastwam_connect_timeout", 300.0))
    request_timeout = float(usr_args.get("fastwam_request_timeout", 600.0))
    retry_once = _parse_bool(usr_args.get("fastwam_retry_once"), default=True)
    action_type = str(usr_args.get("fastwam_action_type", usr_args.get("action_type", "qpos"))).strip().lower()
    action_executor = str(usr_args.get("fastwam_action_executor", "planned")).strip().lower()
    action_exec_sim_steps = _parse_optional_int(usr_args.get("fastwam_action_exec_sim_steps")) or 15
    action_check_success_each_sim_step = _parse_bool(
        usr_args.get("fastwam_action_check_success_each_sim_step"),
        default=False,
    )
    robot_history_enabled = _parse_bool(usr_args.get("robot_history_enabled"), default=False)
    trajectory_mask_observe_enabled = _parse_bool(
        usr_args.get("trajectory_mask_observe_enabled"),
        default=True,
    )
    trajectory_mask_observe_stride = (
        _parse_optional_int(usr_args.get("trajectory_mask_observe_stride")) or 4
    )
    trajectory_mask_target_hint_enabled = _parse_bool(
        usr_args.get("trajectory_mask_target_hint_enabled"),
        default=False,
    )
    trajectory_mask_target_hint_actor_source = str(
        usr_args.get("trajectory_mask_target_hint_actor_source", "target_actor")
    )
    trajectory_mask_segmentation_mode = str(
        usr_args.get("trajectory_mask_segmentation_mode", "grounded_sam2")
    )
    trajectory_mask_bootstrap_mode = str(
        usr_args.get("trajectory_mask_bootstrap_mode", "none")
    )
    trajectory_mask_startup_gate_enabled = _parse_bool(
        usr_args.get("trajectory_mask_startup_gate_enabled"),
        default=False,
    )
    trajectory_control_gate_mode = str(
        usr_args.get("trajectory_control_gate_mode", "none")
    )
    return MotionWAMTcpPolicy(
        host=host,
        port=port,
        connect_timeout=connect_timeout,
        request_timeout=request_timeout,
        retry_once=retry_once,
        robot_history_enabled=robot_history_enabled,
        robot_history_num_steps=_parse_optional_int(usr_args.get("robot_history_num_steps")) or 5,
        robot_history_stride=_parse_optional_int(usr_args.get("robot_history_stride")) or 4,
        action_type=action_type,
        action_executor=action_executor,
        action_exec_sim_steps=action_exec_sim_steps,
        action_check_success_each_sim_step=action_check_success_each_sim_step,
        trajectory_mask_observe_enabled=trajectory_mask_observe_enabled,
        trajectory_mask_observe_stride=trajectory_mask_observe_stride,
        trajectory_mask_target_hint_enabled=trajectory_mask_target_hint_enabled,
        trajectory_mask_target_hint_actor_source=trajectory_mask_target_hint_actor_source,
        trajectory_mask_segmentation_mode=trajectory_mask_segmentation_mode,
        trajectory_mask_bootstrap_mode=trajectory_mask_bootstrap_mode,
        trajectory_mask_startup_gate_enabled=trajectory_mask_startup_gate_enabled,
        trajectory_mask_startup_gate_min_area=float(
            usr_args.get("trajectory_mask_startup_gate_min_area", 1e-4)
        ),
        trajectory_mask_startup_gate_max_area=float(
            usr_args.get("trajectory_mask_startup_gate_max_area", 0.25)
        ),
        trajectory_mask_startup_gate_consecutive=(
            _parse_optional_int(usr_args.get("trajectory_mask_startup_gate_consecutive")) or 1
        ),
        trajectory_control_gate_mode=trajectory_control_gate_mode,
        trajectory_control_gate_contact_consecutive=(
            _parse_optional_int(
                usr_args.get("trajectory_control_gate_contact_consecutive")
            )
            or 1
        ),
        trajectory_control_gate_gripper_close_threshold=float(
            usr_args.get("trajectory_control_gate_gripper_close_threshold", 0.95)
        ),
        trajectory_control_gate_gripper_close_consecutive=(
            _parse_optional_int(
                usr_args.get("trajectory_control_gate_gripper_close_consecutive")
            )
            or 1
        ),
        trajectory_control_gate_gripper_poll_stride=(
            _parse_optional_int(
                usr_args.get("trajectory_control_gate_gripper_poll_stride")
            )
            or 0
        ),
        trajectory_control_gate_gripper_immediate_replan=_parse_bool(
            usr_args.get("trajectory_control_gate_gripper_immediate_replan"),
            default=False,
        ),
    )


def eval(TASK_ENV: Any, model: MotionWAMTcpPolicy, observation: Dict[str, Any]) -> None:
    obs = encode_obs(observation)
    model.eval_once(TASK_ENV, obs)


def needs_observation(TASK_ENV: Any, model: MotionWAMTcpPolicy) -> bool:
    return model.needs_observation(TASK_ENV)


def reset_model(model: MotionWAMTcpPolicy) -> None:
    model.mark_reset()


def finalize_episode(model: MotionWAMTcpPolicy) -> None:
    model.finalize_episode()
