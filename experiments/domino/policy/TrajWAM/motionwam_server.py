#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import io
import inspect
import json
import logging
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

try:
    import msgpack
except ImportError:  # pragma: no cover
    msgpack = None

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

logger = logging.getLogger("motionwam_server")


def _debug_print(message: str) -> None:
    print(f"[MotionWAMServer] {message}", flush=True)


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
        raise ImportError("Missing dependency `msgpack`. Install it in the MotionWAM environment.")
    return msgpack.Packer(default=_pack_array, use_bin_type=True)


def _unpackb(raw: bytes) -> Any:
    if msgpack is None:
        raise ImportError("Missing dependency `msgpack`. Install it in the MotionWAM environment.")
    return msgpack.unpackb(raw, object_hook=_unpack_array, raw=False)


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return default


def _parse_optional_int(value: Any) -> Optional[int]:
    if _is_none_like(value):
        return None
    return int(value)


def _parse_optional_float(value: Any) -> Optional[float]:
    if _is_none_like(value):
        return None
    return float(value)


def _all_or_none_video_frame_gate(value: Any, num_video_frames: int) -> np.ndarray:
    value = float(value)
    if value not in {0.0, 1.0}:
        raise ValueError(
            "trajectory_control_window_gate must be exactly 0 or 1, "
            f"got {value}."
        )
    if int(num_video_frames) <= 0:
        raise ValueError("num_video_frames must be positive.")
    return np.full((int(num_video_frames),), value, dtype=np.float32)


def _resolve_path(path_value: Any, *, base: Path) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(str(path_value))))
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _resolve_optional_path(path_value: Any, *, base: Path) -> Optional[Path]:
    if _is_none_like(path_value):
        return None
    return _resolve_path(path_value, base=base)


def _load_yaml(path: Path) -> Dict[str, Any]:
    if yaml is None:
        raise ImportError("Missing dependency `yaml`. Install PyYAML in the MotionWAM environment.")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected YAML mapping in {path}, got {type(loaded)}")
    return loaded


def _parse_override_value(value: str) -> Any:
    if yaml is not None:
        try:
            return yaml.safe_load(value)
        except Exception:
            return value
    lowered = value.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _apply_cli_overrides(cfg: Dict[str, Any], overrides: Optional[list[str]]) -> Dict[str, Any]:
    if not overrides:
        return cfg
    if len(overrides) % 2 != 0:
        raise ValueError("--overrides expects --key value pairs.")
    merged = dict(cfg)
    for i in range(0, len(overrides), 2):
        key = overrides[i].lstrip("-")
        merged[key] = _parse_override_value(overrides[i + 1])
    return merged


def _ensure_motionwam_path(motionwam_root: Path) -> None:
    src_root = motionwam_root / "src"
    for path in (motionwam_root, src_root):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def _load_run_config(path: Path):
    from omegaconf import OmegaConf

    def migrate_targets(node):
        if isinstance(node, dict):
            target = node.get("_target_")
            if isinstance(target, str) and target.startswith("fastwam."):
                node["_target_"] = "trajwam." + target.removeprefix("fastwam.")
            for child in node.values():
                migrate_targets(child)
        elif isinstance(node, list):
            for child in node:
                migrate_targets(child)

    config = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    migrate_targets(config)
    return OmegaConf.create(config)


def _add_grounded_sam2_to_path(root: Path) -> None:
    root = root.resolve()
    for path in (root, root / "grounding_dino"):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def _normalize_prompt(text: str) -> str:
    text = str(text).strip().lower()
    if not text.endswith("."):
        text += "."
    return text


_DOMINO_ROOT = Path(os.environ.get('DOMINO_ROOT', Path(__file__).resolve().parents[2])).expanduser().resolve()
_OBJECT_DESCRIPTION_ROOT = _DOMINO_ROOT / "description" / "objects_description"

# The value is (scene_info placeholder, allowed object asset directories). The
# placeholder identifies the object whose trajectory the mask should follow;
# it is not consistently {A} across DOMINO tasks.
_TASK_TARGET_SPECS: Dict[str, tuple[Optional[str], tuple[str, ...]]] = {
    "adjust_bottle": ("{A}", ("001_bottle",)),
    "beat_block_hammer": (None, ()),
    "click_alarmclock": ("{A}", ("046_alarm-clock",)),
    "click_bell": ("{A}", ("050_bell",)),
    "dump_bin_bigbin": ("{A}", ("063_tabletrashbin",)),
    "grab_roller": ("{A}", ("102_roller",)),
    "handover_block": (None, ()),
    "handover_mic": ("{A}", ("018_microphone",)),
    "hanging_mug": ("{A}", ("039_mug",)),
    "move_can_pot": ("{B}", ("105_sauce-can",)),
    "move_pillbottle_pad": (None, ()),
    "move_playingcard_away": ("{A}", ("081_playingcards",)),
    "move_stapler_pad": (None, ()),
    "place_a2b_left": (
        "{A}",
        (
            "047_mouse",
            "048_stapler",
            "050_bell",
            "057_toycar",
            "073_rubikscube",
            "075_bread",
            "077_phone",
            "081_playingcards",
            "107_soap",
            "112_tea-box",
            "113_coffee-box",
        ),
    ),
    "place_a2b_right": (
        "{A}",
        (
            "047_mouse",
            "048_stapler",
            "050_bell",
            "057_toycar",
            "073_rubikscube",
            "075_bread",
            "077_phone",
            "081_playingcards",
            "107_soap",
            "112_tea-box",
            "113_coffee-box",
        ),
    ),
    "place_bread_basket": ("{A}", ("076_breadbasket",)),
    "place_bread_skillet": ("{B}", ("075_bread",)),
    "place_can_basket": ("{A}", ("071_can",)),
    "place_container_plate": ("{A}", ("003_plate",)),
    "place_empty_cup": ("{B}", ("019_coaster",)),
    "place_fan": (None, ()),
    "place_mouse_pad": (None, ()),
    "place_object_basket": ("{A}", ("057_toycar", "081_playingcards")),
    "place_object_scale": ("{A}", ("072_electronicscale",)),
    "place_object_stand": (
        "{B}",
        ("074_displaystand",),
    ),
    "place_phone_stand": ("{B}", ("078_phonestand",)),
    "place_shoe": (None, ()),
    "press_stapler": ("{A}", ("048_stapler",)),
    "put_bottles_dustbin": ("{A}", ("114_bottle",)),
    "put_object_cabinet": (
        "{A}",
        (
            "047_mouse",
            "048_stapler",
            "057_toycar",
            "073_rubikscube",
            "075_bread",
            "077_phone",
            "081_playingcards",
            "107_soap",
            "112_tea-box",
            "113_coffee-box",
        ),
    ),
    "rotate_qrcode": ("{A}", ("070_paymentsign",)),
    "scan_object": ("{A}", ("112_tea-box",)),
    "shake_bottle": ("{A}", ("001_bottle",)),
    "shake_bottle_horizontally": ("{A}", ("001_bottle",)),
    "stamp_seal": (None, ()),
}

_TASK_FIXED_GROUNDING_PROMPTS = {
    # These prompts name the environment's dynamic target used by online control.
    # Raw offline motion masks can also contain a manipulated object in some frames.
    "beat_block_hammer": "block",
    "handover_block": "red block",
    "move_pillbottle_pad": "pad",
    "move_stapler_pad": "colored mat",
    "place_fan": "colored mat",
    "place_mouse_pad": "colored mat",
    "place_shoe": "mat",
    "stamp_seal": "colored square",
}


_SAM3_TASK_FALLBACK_PROMPTS: Dict[str, tuple[str, ...]] = {
    "click_alarmclock": (
        "alarm clock",
        "alarm-clock",
        "clock",
        "digital clock",
        "digital alarm clock",
        "rectangular electronic device",
        "rectangular object",
    ),
    "click_bell": ("metal bell", "round object", "metal object"),
    "dump_bin_bigbin": (
        "trash bin",
        "tabletop trash bin",
        "waste bin",
        "bucket",
        "cylindrical container",
        "cylindrical object",
        "bucket-shaped object",
        "cup",
    ),
    "grab_roller": (
        "rolling pin",
        "wooden roller",
        "cylindrical roller",
        "wooden cylinder",
        "cylindrical object",
    ),
    "handover_mic": ("handheld device", "cylindrical object"),
    "move_can_pot": ("metal can", "cylindrical container"),
    "move_playingcard_away": (
        "deck of cards",
        "card box",
        "rectangular box",
        "small box",
    ),
    "place_a2b_left": (
        "mouse",
        "stapler",
        "bell",
        "toy car",
        "toycar",
        "rubik's cube",
        "bread",
        "phone",
        "playing cards",
        "soap",
        "tea box",
        "coffee box",
        "small object",
        "rectangular object",
        "round object",
    ),
    "place_a2b_right": (
        "mouse",
        "stapler",
        "bell",
        "toy car",
        "toycar",
        "rubik's cube",
        "bread",
        "phone",
        "playing cards",
        "soap",
        "tea box",
        "coffee box",
        "small object",
        "rectangular object",
        "round object",
    ),
    "place_bread_basket": (
        "bread basket",
        "breadbasket",
        "basket",
        "woven basket",
        "rectangular basket",
    ),
    "place_bread_skillet": (
        "bread loaf",
        "loaf of bread",
        "round bread",
        "bread",
        "small object",
    ),
    "place_can_basket": (
        "soda can",
        "drink can",
        "aluminum can",
        "metal can",
        "cylindrical can",
    ),
    "place_container_plate": (
        "dinner plate",
        "serving plate",
        "round plate",
        "plate",
    ),
    "place_empty_cup": (
        "coaster",
        "drink coaster",
        "cup coaster",
        "round coaster",
    ),
    "place_shoe": (
        "floor mat",
        "door mat",
        "colored mat",
        "mat",
        "pad",
    ),
    "place_object_basket": (
        "toy car",
        "toycar",
        "playing cards",
        "card box",
        "small box",
        "small object",
        "rectangular object",
        "round object",
    ),
    "place_object_scale": (
        "small scale",
        "digital scale",
        "weighing scale",
        "electronic device",
        "rectangular object",
    ),
    "place_phone_stand": (
        "phone stand",
        "phone holder",
        "smartphone stand",
        "smartphone holder",
        "phone rack",
        "green stand",
        "rectangular stand",
    ),
    "press_stapler": ("office stapler", "office tool", "small object"),
    "put_bottles_dustbin": ("plastic bottle", "cylindrical object"),
    "put_object_cabinet": ("small object", "rectangular object", "round object"),
    "rotate_qrcode": (
        "QR code sign",
        "QR sign",
        "payment sign",
        "barcode sign",
        "rectangular sign",
        "rectangular object",
    ),
    "stamp_seal": (
        "stamp",
        "rubber stamp",
        "seal stamp",
        "ink stamp",
        "handheld stamp",
        "rectangular stamp",
        "rectangular object",
    ),
}

_SAM3_RECTANGULAR_TARGET_TASKS = {
    "move_pillbottle_pad",
    "move_stapler_pad",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_shoe",
    "stamp_seal",
}

_SAM3_COLOR_PROTOTYPES = {
    "black": (25.0, 25.0, 25.0),
    "gray": (145.0, 145.0, 145.0),
    "white": (235.0, 235.0, 235.0),
    "red": (225.0, 35.0, 35.0),
    "orange": (225.0, 125.0, 35.0),
    "yellow": (220.0, 205.0, 45.0),
    "green": (45.0, 155.0, 70.0),
    "blue": (75.0, 135.0, 210.0),
    "purple": (150.0, 75.0, 190.0),
    "brown": (125.0, 80.0, 50.0),
    "pink": (220.0, 105.0, 155.0),
}


_SAM3_INSTRUCTION_COLOR_PATTERN = re.compile(
    r"\b(black|gray|grey|white|red|orange|yellow|green|cyan|blue|purple|magenta|brown|pink)\s+"
    r"(?:colored\s+)?(?:mat|pad|square|rectangle)\b",
    flags=re.IGNORECASE,
)

_SAM3_STAMP_COLOR_PATTERN = re.compile(
    r"\b(black|gray|grey|white|red|orange|yellow|green|cyan|blue|purple|magenta|brown|pink)\s+"
    r"(?:rectangular\s+|plastic\s+|smooth\s+)?(?:seal|stamp)\b",
    flags=re.IGNORECASE,
)

_SAM3_PHONE_STAND_COLOR_PATTERN = re.compile(
    r"\b(black|gray|grey|white|red|orange|yellow|green|cyan|blue|purple|magenta|brown|pink)\s+"
    r"(?:plastic\s+|metal\s+|adjustable\s+)?(?:phone\s+)?(?:stand|holder|phonestand)\b",
    flags=re.IGNORECASE,
)


def _color_from_match_pattern(text: str, pattern: re.Pattern[str]) -> str:
    match = pattern.search(str(text))
    return "" if match is None else str(match.group(1)).strip().lower()


def _sam3_rectangular_target_color_from_instruction(text: str) -> str:
    match = None
    for match in _SAM3_INSTRUCTION_COLOR_PATTERN.finditer(str(text)):
        pass
    return "" if match is None else str(match.group(1)).strip().lower()


def _sam3_rectangular_grounding_prompt(
    instruction: str,
    task_name: str,
) -> Optional[str]:
    task_key = str(task_name).strip().lower()
    if task_key == "place_phone_stand":
        color = _color_from_match_pattern(
            instruction,
            _SAM3_PHONE_STAND_COLOR_PATTERN,
        )
        return _normalize_prompt(f"{color} phone stand") if color else None
    if task_key not in _SAM3_RECTANGULAR_TARGET_TASKS:
        return None
    if task_key == "stamp_seal":
        color = _color_from_match_pattern(
            instruction,
            _SAM3_STAMP_COLOR_PATTERN,
        )
        if color:
            return _normalize_prompt(f"{color} stamp")
    color = _sam3_rectangular_target_color_from_instruction(instruction)
    if color:
        return _normalize_prompt(f"{color} rectangle")
    if task_key in {"move_pillbottle_pad", "move_stapler_pad"}:
        return _normalize_prompt("square object")
    return None


def _sam3_color_name_at_point(image_rgb: np.ndarray, point_norm: np.ndarray) -> str:
    image = np.asarray(image_rgb, dtype=np.uint8)
    point, valid = _parse_target_center_norm(point_norm)
    if image.ndim != 3 or image.shape[2] != 3 or not valid:
        return ""

    height, width = image.shape[:2]
    x = int(round(float(point[0]) * max(width - 1, 0)))
    y = int(round(float(point[1]) * max(height - 1, 0)))
    radius = max(2, min(height, width) // 128)
    patch = image[
        max(0, y - radius) : min(height, y + radius + 1),
        max(0, x - radius) : min(width, x + radius + 1),
    ]
    if patch.size == 0:
        return ""
    rgb = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
    return min(
        _SAM3_COLOR_PROTOTYPES,
        key=lambda name: float(
            np.linalg.norm(rgb - np.asarray(_SAM3_COLOR_PROTOTYPES[name], dtype=np.float32))
        ),
    )


def _sam3_fallback_prompts(
    task_name: str,
    image_rgb: np.ndarray,
    target_center_norm: Optional[np.ndarray],
    instruction: str = "",
) -> tuple[str, ...]:
    target_center, target_valid = _parse_target_center_norm(target_center_norm)
    task_key = str(task_name).strip().lower()
    prompts = list(_SAM3_TASK_FALLBACK_PROMPTS.get(task_key, ()))
    # Color-derived prompts require a valid projected target point. The
    # task-level semantic fallbacks remain useful without simulator hints.
    if target_valid and target_center is not None:
        color = _sam3_color_name_at_point(image_rgb, target_center)
        if color:
            if task_key in _SAM3_RECTANGULAR_TARGET_TASKS:
                prompts.extend((f"{color} area", f"{color} rectangle", f"{color} shape"))
            prompts.append(f"{color} object")
    instruction_color = _sam3_rectangular_target_color_from_instruction(instruction)
    if instruction_color:
        prompts.extend(
            (
                f"{instruction_color} rectangle",
                f"{instruction_color} mat",
                f"{instruction_color} square",
            )
        )
    if task_key in _SAM3_RECTANGULAR_TARGET_TASKS:
        prompts.extend(("square object", "rectangular object"))
    if task_key == "stamp_seal":
        stamp_color = _color_from_match_pattern(
            instruction,
            _SAM3_STAMP_COLOR_PATTERN,
        )
        if stamp_color:
            prompts.extend((f"{stamp_color} stamp", f"{stamp_color} seal"))
    prompts.append("object")
    return tuple(dict.fromkeys(_normalize_prompt(prompt) for prompt in prompts))


def _normalize_description(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower()).strip(" \t\r\n,.;:!?")


@lru_cache(maxsize=None)
def _task_target_descriptions(task_name: str) -> tuple[str, ...]:
    spec = _TASK_TARGET_SPECS.get(str(task_name).strip().lower())
    if spec is None:
        return ()

    descriptions: set[str] = set()
    for object_dir_name in spec[1]:
        object_dir = _OBJECT_DESCRIPTION_ROOT / object_dir_name
        if not object_dir.is_dir():
            continue
        for path in sorted(object_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            values = [payload.get("raw_description")]
            for split in ("seen", "unseen"):
                split_values = payload.get(split, [])
                if isinstance(split_values, list):
                    values.extend(split_values)
            for value in values:
                if isinstance(value, str):
                    normalized = _normalize_description(value)
                    if normalized:
                        descriptions.add(normalized)

    return tuple(sorted(descriptions, key=lambda value: (-len(value), value)))


@lru_cache(maxsize=None)
def _task_target_description_pattern(task_name: str) -> Optional[re.Pattern[str]]:
    descriptions = _task_target_descriptions(task_name)
    if not descriptions:
        return None
    alternatives = "|".join(re.escape(description) for description in descriptions)
    return re.compile(rf"(?<!\w)(?P<object>{alternatives})(?!\w)")


def _extract_known_task_target_description(text: str, task_name: str) -> Optional[str]:
    pattern = _task_target_description_pattern(task_name)
    if pattern is None:
        return None
    matches = list(pattern.finditer(text))
    if not matches:
        return None
    match = max(matches, key=lambda item: (len(item.group("object")), -item.start()))
    return _normalize_prompt(match.group("object"))


_GROUNDING_ACTION_PATTERNS = [
    r"\b(?:pick\s+up|pick|grab|lift|take\s+hold\s+of|take|hold|secure|grip|catch|seize)\s+(?P<object>.+)",
    r"\b(?:click|press|scan|stamp|beat|rotate|shake|handover|hang|dump|adjust)\s+(?P<object>.+)",
    r"\b(?:place|put|set|drop|stick|position|move|shift|transport|carry|slide)\s+(?P<object>.+)",
]

_PLACE_A2B_ACTION_PATTERNS = [
    r"\b(?:pick\s+up|pick|grab|grasp|lift|take\s+hold\s+of|take|hold|secure|grip|catch|seize)\s+"
    r"(?P<object>.+)",
    r"\b(?:place|put|set|drop|stick|position|move|shift|transport|carry|slide|bring|adjust)\s+"
    r"(?P<object>.+)",
]

_PLACE_A2B_SUBJECT_PATTERNS = [
    r"\bensure\s+(?P<object>.+?)\s+is\b",
    r"\bmake\s+sure\s+(?P<object>.+?)\s+is\b",
]

_PLACE_A2B_TRANSITION_SUFFIX_PATTERNS = [
    r"\s*,?\s+(?:and|then)\s+"
    r"(?:place|put|drop|set|move|shift|position|grab|pick|lift|rotate|turn|press|click|scan|shake|stamp|use)\b.*$",
    r"\s*,?\s+(?:using|with|by)\s+(?:the\s+)?(?:left|right|one)?\s*arm\b.*$",
]

_PLACE_A2B_RELATION_SUFFIX_PATTERNS = [
    # "A leftward to the side of B"
    r"\s+(?:left|right)ward\s+to\s+(?:the\s+)?side\s+of\b.*$",
    # "A [directly] [to/on/at] the left/right [side/position] of/beside B"
    r"\s+(?:(?:carefully|directly|exactly|precisely|properly|neatly|down)\s+)*"
    r"(?:to\s+rest\s+|to\s+|on\s+|at\s+)?(?:the\s+)?(?:left|right)(?:ward)?"
    r"(?:\s+(?:side|position))?\s+(?:of|beside)\b.*$",
    # "A right next to B's right side"
    r"\s+(?:left|right)\s+next\s+to\b.*$",
    # "A [carefully] to [rest on] B's left/right [side/position]"
    r"\s+(?:(?:carefully|directly|exactly|precisely|properly|neatly|down)\s+)*"
    r"(?:to(?:\s+rest)?(?:\s+on)?|(?<!rest\s)on|at)\s+.+?['\N{RIGHT SINGLE QUOTATION MARK}]s\s+"
    r"(?:left|right)(?:\s+(?:side|position))?\b.*$",
]

_GROUNDING_DESTINATION_NOUNS = (
    "alarm clock",
    "alarmclock",
    "basket",
    "bell",
    "bigbin",
    "bin",
    "cabinet",
    "dustbin",
    "electronicscale",
    "mat",
    "pad",
    "plate",
    "pot",
    "scale",
    "scanner",
    "skillet",
    "stand",
)


def _strip_grounding_destination_suffix(phrase: str) -> str:
    destination_alt = "|".join(re.escape(noun) for noun in _GROUNDING_DESTINATION_NOUNS)
    patterns = [
        rf"\s+(?:in|into|inside|onto|over)\s+(?:the\s+)?(?:[\w-]+\s+){{0,6}}(?:{destination_alt})\b.*$",
        rf"\s+on\s+(?:the\s+)?(?:[\w-]+\s+){{0,6}}(?:{destination_alt})\b.*$",
        rf"\s+for\s+(?:the\s+)?(?:[\w-]+\s+){{0,6}}(?:{destination_alt})\b.*$",
    ]
    for pattern in patterns:
        phrase = re.sub(pattern, "", phrase).strip()
    return phrase


def _clean_grounding_object_phrase(text: str) -> str:
    phrase = re.sub(r"\s+", " ", str(text).strip().lower())
    phrase = phrase.strip(" \t\r\n,.;:!?")
    phrase = re.sub(r"^(?:the|a|an)\s+", "", phrase)
    phrase = re.sub(r"^(?:the\s+)+", "", phrase)
    phrase = _strip_grounding_destination_suffix(phrase)

    stop_patterns = [
        r"\s*,.*$",
        r"\s+(?:and|then)\s+(?:place|put|drop|set|move|shift|grab|pick|lift|rotate|turn|press|click|scan|shake|stamp|use)\b.*$",
        r"\s+(?:using|with|by)\s+(?:the\s+)?(?:left|right|one)?\s*arm\b.*$",
        r"\s+(?:to\s+|on\s+)?(?:the\s+)?(?:left|right)(?:ward)?\s+of\b.*$",
        r"\s+(?:toward|towards)\s+(?:the\s+)?.*$",
        r"\s+(?:inside|into\s+it|onto\s+it|on\s+it)(?:\s+with\b.*)?$",
    ]
    for pattern in stop_patterns:
        phrase = re.sub(pattern, "", phrase).strip()

    phrase = _strip_grounding_destination_suffix(phrase)
    phrase = re.sub(r"\b(?:with|using|by|on|in|into|inside|onto|over|up|down)\s*$", "", phrase).strip()
    phrase = re.sub(r"\s+", " ", phrase).strip(" \t\r\n,.;:!?")
    phrase = re.sub(r"^(?:the|a|an)\s+", "", phrase)
    return phrase


def _is_bad_grounding_phrase(phrase: str) -> bool:
    phrase = str(phrase).strip().lower().strip(" .")
    if not phrase or phrase in {"it", "this", "that", "object", "thing"}:
        return True
    return phrase in set(_GROUNDING_DESTINATION_NOUNS) or phrase.endswith(" scanner")


def _clean_place_a2b_object_phrase(text: str) -> str:
    """Remove arm, follow-up action, and spatial-relation clauses from object A."""
    phrase = re.sub(r"\s+", " ", str(text).strip().lower())
    phrase = phrase.strip(" \t\r\n,.;:!?")
    phrase = re.sub(r"^(?:the|a|an)\s+", "", phrase)

    for pattern in _PLACE_A2B_TRANSITION_SUFFIX_PATTERNS:
        phrase = re.sub(pattern, "", phrase).strip()
    for pattern in _PLACE_A2B_RELATION_SUFFIX_PATTERNS[:-1]:
        phrase = re.sub(pattern, "", phrase).strip()

    # In possessive forms such as "A on B's right", A can itself contain
    # relation-like fragments such as "logo on top", while B can contain the
    # same fragments. Generated DOMINO instructions prefix B with "the", which
    # disambiguates the actual relation from fragments inside either object.
    possessive_pattern = _PLACE_A2B_RELATION_SUFFIX_PATTERNS[-1]
    matches = list(re.finditer(rf"(?=({possessive_pattern}))", phrase))
    if matches:
        article_pattern = re.compile(
            r"^(?:(?:carefully|directly|exactly|precisely|properly|neatly|down)\s+)*"
            r"(?:to(?:\s+rest)?(?:\s+on)?|on|at)\s+the\b"
        )
        article_matches = [
            match for match in matches if article_pattern.match(match.group(1).lstrip())
        ]
        relation_match = (article_matches or matches)[-1]
        phrase = phrase[: relation_match.start(1)].strip()
        phrase = re.sub(
            r"\s+(?:carefully|directly|exactly|precisely|properly|neatly|down)\s*$",
            "",
            phrase,
        ).strip()

    phrase = re.sub(r"\s+", " ", phrase).strip(" \t\r\n,.;:!?")
    phrase = re.sub(r"^(?:the|a|an)\s+", "", phrase)
    return phrase


def _extract_place_a2b_grounding_prompt(text: str) -> Optional[str]:
    candidates: list[tuple[int, str]] = []
    for pattern in (*_PLACE_A2B_ACTION_PATTERNS, *_PLACE_A2B_SUBJECT_PATTERNS):
        for match in re.finditer(pattern, text):
            candidates.append((match.start(), match.group("object")))

    for _, raw_phrase in sorted(candidates, key=lambda item: item[0]):
        phrase = _clean_place_a2b_object_phrase(raw_phrase)
        if phrase and phrase not in {"it", "this", "that", "object", "thing"}:
            return _normalize_prompt(phrase)
    return None


def _extract_last_non_tool_object(text: str, before_index: int) -> Optional[str]:
    prefix = text[: max(0, int(before_index))]
    candidates: list[str] = []
    action_patterns = [
        r"\b(?:pick\s+up|pick|grab|lift|take\s+hold\s+of|take|hold|secure|grip|catch|seize)\s+"
        r"(?P<object>.+?)(?=,|\s+and\s+|\s+then\s+|$)",
        r"\b(?:place|put|set|drop|stick|position|move|shift|transport|carry|slide)\s+"
        r"(?P<object>.+?)(?=,|\s+and\s+|\s+then\s+|$)",
    ]
    for pattern in action_patterns:
        for match in re.finditer(pattern, prefix):
            phrase = _clean_grounding_object_phrase(match.group("object"))
            if phrase and not _is_bad_grounding_phrase(phrase):
                candidates.append(phrase)
    if not candidates:
        return None
    return _normalize_prompt(candidates[-1])


def _extract_grounding_prompt_from_instruction(instruction: str, task_name: str = "") -> Optional[str]:
    """Extract the dynamic trajectory target phrase from a DOMINO instruction."""
    text = re.sub(r"\s+", " ", str(instruction).strip().lower())
    if not text:
        return None

    task_key = str(task_name).strip().lower()

    if task_key in {"place_a2b_left", "place_a2b_right"}:
        prompt = _extract_place_a2b_grounding_prompt(text)
        if prompt is not None:
            return prompt

    fixed_prompt = _TASK_FIXED_GROUNDING_PROMPTS.get(task_key)
    if fixed_prompt is not None:
        return _normalize_prompt(fixed_prompt)

    prompt = _extract_known_task_target_description(text, task_key)
    if prompt is not None:
        return prompt

    task_specific_patterns = []
    if task_key == "beat_block_hammer":
        task_specific_patterns.append(r"\bbeat\s+(?P<object>.+?)(?:\s+with\s+(?:the\s+)?hammer\b|$)")
    elif task_key in {"click_alarmclock", "click_bell"}:
        task_specific_patterns.append(r"\bclick\s+(?P<object>.+)")
    elif task_key == "scan_object":
        task_specific_patterns.append(
            r"\bscan\s+(?P<object>.+?)(?:\s+(?:with|using)\s+(?:the\s+)?(?:[\w-]+\s+){0,4}scanner\b|$)"
        )
    elif task_key == "stamp_seal":
        task_specific_patterns.append(r"\bstamp\s+(?P<object>.+?)(?:\s+(?:with|using)\s+(?:the\s+)?seal\b|$)")

    for pattern in task_specific_patterns:
        match = re.search(pattern, text)
        if match:
            phrase = _clean_grounding_object_phrase(match.group("object"))
            if phrase and not _is_bad_grounding_phrase(phrase):
                return _normalize_prompt(phrase)
            if task_key == "scan_object":
                fallback = _extract_last_non_tool_object(text, match.start())
                if fallback is not None:
                    return fallback

    for pattern in _GROUNDING_ACTION_PATTERNS:
        matches = list(re.finditer(pattern, text))
        for match in matches:
            phrase = _clean_grounding_object_phrase(match.group("object"))
            if phrase and not _is_bad_grounding_phrase(phrase):
                return _normalize_prompt(phrase)
    return None


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision={mixed_precision!r}. "
            "Expected one of: no, fp16, bf16."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> Any:
    import torch

    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _resize_mask(mask: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    h, w = int(size_hw[0]), int(size_hw[1])
    arr = (np.asarray(mask, dtype=np.float32) >= 0.5).astype(np.uint8) * 255
    pil_image = Image.fromarray(arr, mode="L")
    resized = pil_image.resize((w, h), resample=Image.NEAREST)
    return (np.asarray(resized, dtype=np.uint8) >= 127).astype(np.float32)


def _mask_area(mask: np.ndarray) -> float:
    arr = np.asarray(mask, dtype=np.float32)
    return float(arr.mean()) if arr.size else 0.0


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _mask_centroid_norm(mask: np.ndarray) -> tuple[list[float], bool]:
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2 or not arr.any():
        return [0.5, 0.5], False
    ys, xs = np.nonzero(arr)
    height, width = arr.shape
    center_x = float(xs.mean()) / max(float(width - 1), 1.0)
    center_y = float(ys.mean()) / max(float(height - 1), 1.0)
    return [center_x, center_y], True


def _mask_point_prompt_norm(mask: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return an actual foreground pixel near the mask centroid for point prompting."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2 or not arr.any():
        return np.zeros(2, dtype=np.float32), False
    ys, xs = np.nonzero(arr)
    height, width = arr.shape
    center, _ = _mask_centroid_norm(arr)
    xs_norm = xs.astype(np.float32) / max(float(width - 1), 1.0)
    ys_norm = ys.astype(np.float32) / max(float(height - 1), 1.0)
    distances_sq = np.square(xs_norm - center[0]) + np.square(ys_norm - center[1])
    index = int(np.argmin(distances_sq))
    return np.asarray([xs_norm[index], ys_norm[index]], dtype=np.float32), True


def _mask_point_prompt_grid_norm(mask: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return up to five foreground points covering the previous mask."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2 or not arr.any():
        return np.zeros((0, 2), dtype=np.float32), False
    ys, xs = np.nonzero(arr)
    height, width = arr.shape
    xs_norm = xs.astype(np.float32) / max(float(width - 1), 1.0)
    ys_norm = ys.astype(np.float32) / max(float(height - 1), 1.0)
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    center, _ = _mask_centroid_norm(arr)
    targets = [
        (float(center[0]), float(center[1])),
        (x0 + 0.25 * (x1 - x0), y0 + 0.25 * (y1 - y0)),
        (x0 + 0.75 * (x1 - x0), y0 + 0.25 * (y1 - y0)),
        (x0 + 0.25 * (x1 - x0), y0 + 0.75 * (y1 - y0)),
        (x0 + 0.75 * (x1 - x0), y0 + 0.75 * (y1 - y0)),
    ]
    selected: list[tuple[int, int]] = []
    for target_x, target_y in targets:
        target_x_norm = target_x / max(float(width - 1), 1.0)
        target_y_norm = target_y / max(float(height - 1), 1.0)
        distances_sq = np.square(xs_norm - target_x_norm) + np.square(
            ys_norm - target_y_norm
        )
        index = int(np.argmin(distances_sq))
        pixel = (int(xs[index]), int(ys[index]))
        if pixel not in selected:
            selected.append(pixel)
    points = np.asarray(
        [
            [
                float(pixel[0]) / max(float(width - 1), 1.0),
                float(pixel[1]) / max(float(height - 1), 1.0),
            ]
            for pixel in selected
        ],
        dtype=np.float32,
    )
    return points, bool(len(points))


def _mask_point_distance_norm(mask: np.ndarray, point_norm: np.ndarray) -> float:
    """Return the normalized image-plane distance from a point to a mask."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2 or not arr.any():
        return float("inf")
    point = np.asarray(point_norm, dtype=np.float32).reshape(2)
    ys, xs = np.nonzero(arr)
    height, width = arr.shape
    xs_norm = xs.astype(np.float32) / max(float(width - 1), 1.0)
    ys_norm = ys.astype(np.float32) / max(float(height - 1), 1.0)
    distances_sq = np.square(xs_norm - point[0]) + np.square(ys_norm - point[1])
    return float(np.sqrt(distances_sq.min()))


def _build_action_output_diagnostic(
    *,
    action_norm: np.ndarray,
    action_full: np.ndarray,
    state_vector: np.ndarray,
    action_type: str,
    n_exec: int,
) -> Dict[str, Any]:
    action_norm = np.asarray(action_norm, dtype=np.float32)
    action_full = np.asarray(action_full, dtype=np.float32)
    state_vector = np.asarray(state_vector, dtype=np.float32)
    executed = action_full[: int(n_exec)]
    diagnostic: Dict[str, Any] = {
        "normalized_min": float(action_norm.min()),
        "normalized_max": float(action_norm.max()),
        "denormalized_min": float(action_full.min()),
        "denormalized_max": float(action_full.max()),
        "executed_action_chunk": executed.tolist(),
        "executed_action_count": int(len(executed)),
    }
    if len(executed) == 0:
        return diagnostic

    diagnostic["first_action"] = executed[0].tolist()
    if str(action_type) != "qpos" or state_vector.shape[-1] != executed.shape[-1]:
        return diagnostic

    target_current_delta = executed - state_vector[None, :]
    action_with_current = np.concatenate([state_vector[None, :], executed], axis=0)
    inter_action_delta = np.diff(action_with_current, axis=0)
    target_peak = np.unravel_index(
        int(np.abs(target_current_delta).argmax()), target_current_delta.shape
    )
    inter_peak = np.unravel_index(
        int(np.abs(inter_action_delta).argmax()), inter_action_delta.shape
    )
    diagnostic.update(
        {
            "current_qpos": state_vector.tolist(),
            "first_action_delta": target_current_delta[0].tolist(),
            "target_current_delta": target_current_delta.tolist(),
            "inter_action_delta": inter_action_delta.tolist(),
            "max_abs_target_current_delta": float(np.abs(target_current_delta).max()),
            "max_abs_target_current_delta_index": [int(target_peak[0]), int(target_peak[1])],
            "max_abs_target_current_delta_per_action": np.abs(target_current_delta)
            .max(axis=1)
            .tolist(),
            "max_abs_target_current_delta_per_joint": np.abs(target_current_delta)
            .max(axis=0)
            .tolist(),
            "max_abs_inter_action_delta": float(np.abs(inter_action_delta).max()),
            "max_abs_inter_action_delta_index": [int(inter_peak[0]), int(inter_peak[1])],
            "max_abs_inter_action_delta_per_action": np.abs(inter_action_delta)
            .max(axis=1)
            .tolist(),
            "max_abs_inter_action_delta_per_joint": np.abs(inter_action_delta)
            .max(axis=0)
            .tolist(),
        }
    )
    return diagnostic


def _mask_centroid_pixels(mask: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2 or not arr.any():
        return np.zeros(2, dtype=np.float32), False
    ys, xs = np.nonzero(arr)
    return np.asarray([xs.mean(), ys.mean()], dtype=np.float32), True


def _translate_binary_mask(mask: np.ndarray, shift_xy: np.ndarray) -> np.ndarray:
    source = (np.asarray(mask, dtype=np.float32) >= 0.5).astype(np.float32)
    if source.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got {source.shape}.")
    dx, dy = np.rint(np.asarray(shift_xy, dtype=np.float32).reshape(2)).astype(int)
    height, width = source.shape
    result = np.zeros_like(source)

    src_x0 = max(0, -dx)
    src_x1 = min(width, width - dx)
    src_y0 = max(0, -dy)
    src_y1 = min(height, height - dy)
    if src_x0 >= src_x1 or src_y0 >= src_y1:
        return result

    dst_x0 = src_x0 + dx
    dst_x1 = src_x1 + dx
    dst_y0 = src_y0 + dy
    dst_y1 = src_y1 + dy
    result[dst_y0:dst_y1, dst_x0:dst_x1] = source[src_y0:src_y1, src_x0:src_x1]
    return result


def _parse_target_center_norm(value: Any) -> tuple[Optional[np.ndarray], bool]:
    if value is None:
        return None, False
    try:
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
    except Exception:
        return None, False
    if arr.shape[0] < 2 or not np.isfinite(arr[:2]).all():
        return None, False
    return np.clip(arr[:2], 0.0, 1.0).astype(np.float32), True


def _mask_to_tile(mask: np.ndarray, *, border_color: tuple[int, int, int]) -> np.ndarray:
    arr = (np.asarray(mask, dtype=np.float32) >= 0.5).astype(np.uint8) * 255
    tile = np.repeat(arr[:, :, None], 3, axis=2)
    if tile.shape[0] >= 4 and tile.shape[1] >= 4:
        color = np.asarray(border_color, dtype=np.uint8).reshape(1, 1, 3)
        tile[:2, :, :] = color
        tile[-2:, :, :] = color
        tile[:, :2, :] = color
        tile[:, -2:, :] = color
    return tile.astype(np.uint8, copy=False)


def _make_mask_expert_viz_frame(history: np.ndarray, future: np.ndarray) -> np.ndarray:
    history = np.asarray(history, dtype=np.float32)
    future = np.asarray(future, dtype=np.float32)
    masks = list(history) + list(future)
    if not masks:
        raise ValueError("Cannot build mask expert visualization with no masks.")

    tile_h, tile_w = int(masks[0].shape[0]), int(masks[0].shape[1])
    cols = 4
    rows = int(np.ceil(len(masks) / cols))
    frame = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for idx, mask in enumerate(masks):
        row, col = divmod(idx, cols)
        if mask.shape != (tile_h, tile_w):
            mask = _resize_mask(mask, (tile_h, tile_w))
        border = (0, 220, 80) if idx < len(history) else (60, 150, 255)
        tile = _mask_to_tile(mask, border_color=border)
        y0, x0 = row * tile_h, col * tile_w
        frame[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile
    return frame


def _trajectory_control_mask_frames(trajectory_mask: Any) -> np.ndarray:
    if trajectory_mask is None:
        raise ValueError("Cannot visualize a missing trajectory control mask.")
    value = trajectory_mask
    if hasattr(value, "detach"):
        value = value.detach()
    # Torch cannot expose bfloat16 tensors through NumPy, so normalize any
    # tensor input to float32 before moving it to the CPU.
    if hasattr(value, "float"):
        value = value.float()
    if hasattr(value, "cpu"):
        value = value.cpu()
    elif hasattr(value, "to"):
        value = value.to(device="cpu")
    if hasattr(value, "numpy"):
        value = value.numpy()
    masks = np.asarray(value, dtype=np.float32)
    if masks.ndim != 5 or masks.shape[0] != 1 or masks.shape[1] != 1:
        raise ValueError(
            "Trajectory control visualization expects [1,1,T,H,W], "
            f"got {masks.shape}."
        )
    return masks[0, 0]


def _make_trajectory_control_alignment_frames(
    predicted_frames: list[np.ndarray],
    trajectory_mask: Any,
    *,
    frame_stride: int,
) -> tuple[list[np.ndarray], list[Dict[str, Any]]]:
    masks = _trajectory_control_mask_frames(trajectory_mask)
    if len(predicted_frames) != int(masks.shape[0]):
        raise ValueError(
            "Predicted video/control mask frame mismatch: "
            f"video={len(predicted_frames)}, control_mask={masks.shape[0]}."
        )

    aligned_frames: list[np.ndarray] = []
    frame_records: list[Dict[str, Any]] = []
    for frame_index, (predicted, mask) in enumerate(zip(predicted_frames, masks)):
        rgb = np.asarray(predicted, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected predicted RGB frame [H,W,3], got {rgb.shape}.")
        if mask.shape != rgb.shape[:2]:
            raise ValueError(
                "Predicted video/control mask spatial mismatch: "
                f"video={rgb.shape[:2]}, control_mask={mask.shape}."
            )

        active = np.asarray(mask, dtype=np.float32) >= 0.5
        mask_panel = np.zeros_like(rgb)
        mask_panel[active] = np.asarray([255, 255, 255], dtype=np.uint8)

        overlay = np.rint(rgb.astype(np.float32) * 0.45).astype(np.uint8)
        if active.any():
            tint = np.asarray([255.0, 55.0, 55.0], dtype=np.float32)
            overlay[active] = np.rint(
                rgb[active].astype(np.float32) * 0.45 + tint * 0.55
            ).astype(np.uint8)

        header_h = 32
        height, width = rgb.shape[:2]
        canvas = np.zeros((height + header_h, width * 3, 3), dtype=np.uint8)
        canvas[header_h:, :width] = rgb
        canvas[header_h:, width : 2 * width] = mask_panel
        canvas[header_h:, 2 * width :] = overlay

        from PIL import Image, ImageDraw, ImageFont

        image = Image.fromarray(canvas)
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                15,
            )
        except OSError:
            font = ImageFont.load_default()
        relative_step = frame_index * int(frame_stride)
        labels = (
            f"PREDICTED VIDEO  frame={frame_index}  t+{relative_step}",
            "CONTROL MASK (exact ControlNet input)",
            "MASK OVERLAY",
        )
        for panel_index, label in enumerate(labels):
            draw.text(
                (panel_index * width + 8, 7),
                label,
                fill=(240, 240, 240),
                font=font,
            )
        aligned_frames.append(np.asarray(image, dtype=np.uint8))
        frame_records.append(
            {
                "frame_index": int(frame_index),
                "relative_action_step": int(relative_step),
                "source": "current" if frame_index == 0 else "future",
                "mask_area": float(active.mean()),
            }
        )
    return aligned_frames, frame_records


def _ensure_even_rgb_frame(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB frame [H,W,3], got {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    pad_h = h % 2
    pad_w = w % 2
    if pad_h == 0 and pad_w == 0:
        return np.ascontiguousarray(arr)
    return np.ascontiguousarray(np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge"))


def _write_rgb_video(frames: list[np.ndarray], path: Path, *, fps: float) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    prepared = [_ensure_even_rgb_frame(frame) for frame in frames]
    first_shape = prepared[0].shape
    for idx, frame in enumerate(prepared):
        if frame.shape != first_shape:
            raise ValueError(
                f"Video frame size mismatch at index {idx}: expected {first_shape}, got {frame.shape}"
            )
    height, width = int(first_shape[0]), int(first_shape[1])
    ffmpeg_binary = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not ffmpeg_binary:
        raise FileNotFoundError(
            "Cannot write mask expert video because ffmpeg was not found. "
            "Set FFMPEG_BINARY to an executable ffmpeg path."
        )
    command = [
        ffmpeg_binary,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(float(fps)),
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-vcodec",
        "libx264",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    stderr = b""
    try:
        assert proc.stdin is not None
        for frame in prepared:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        proc.wait()
        if proc.stderr is not None:
            stderr = proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
    if proc.returncode != 0:
        message = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed while writing {path}: {message}")


class NoDetectionsError(RuntimeError):
    pass


@dataclass(frozen=True)
class MaskRecord:
    step: Optional[int]
    mask: np.ndarray
    source: str


class OnlineSAM3Segmenter:
    def __init__(
        self,
        *,
        checkpoint_path: Path,
        text_prompt: str,
        confidence_threshold: float,
        max_detections: int,
        device: str,
        fill_mask_holes: bool = False,
        debug_dir: Optional[Path] = None,
        point_fallback_enabled: bool = False,
        point_fallback_max_age: int = 8,
    ) -> None:
        import torch
        from PIL import Image
        from sam3.model_builder import build_sam3_predictor

        checkpoint_path = checkpoint_path.expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {checkpoint_path}")
        if not str(device).startswith("cuda"):
            raise ValueError("SAM3.1 multiplex inference currently requires a CUDA device.")

        self.torch = torch
        self.Image = Image
        self.device = str(device)
        self.text_prompt = _normalize_prompt(text_prompt)
        self.confidence_threshold = float(confidence_threshold)
        self.max_detections = int(max_detections)
        self.fill_mask_holes = bool(fill_mask_holes)
        self.debug_dir = None if debug_dir is None else debug_dir.expanduser().resolve()
        self._debug_index = 0
        self.point_fallback_enabled = bool(point_fallback_enabled)
        self.point_fallback_max_age = max(1, int(point_fallback_max_age))
        self._call_index = 0
        self._last_accepted_call_index: Optional[int] = None
        self._last_accepted_mask: Optional[np.ndarray] = None
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

        # The merged SAM3.1 checkpoint is first probed against the tracker alone,
        # which emits a very large intermediate missing-key list. The complete
        # predictor load that follows is the authoritative compatibility check.
        load_stdout = io.StringIO()
        with contextlib.redirect_stdout(load_stdout):
            self.predictor = build_sam3_predictor(
                checkpoint_path=str(checkpoint_path),
                version="sam3.1",
                use_fa3=False,
                use_rope_real=False,
                compile=False,
                warm_up=False,
                async_loading_frames=False,
            )
        final_diagnostics = [
            line
            for line in load_stdout.getvalue().splitlines()
            if line.startswith("Missing keys (") or line.startswith("Unexpected keys (")
        ]
        if final_diagnostics:
            raise RuntimeError(
                "SAM3.1 checkpoint is incompatible with the current code:\n"
                + "\n".join(final_diagnostics)
            )
        self.model = self.predictor.model
        _debug_print(
            "SAM3.1 ready | "
            f"checkpoint={checkpoint_path} | prompt={self.text_prompt!r} | "
            f"confidence_threshold={self.confidence_threshold} | "
            f"max_detections={self.max_detections} | "
            f"fill_mask_holes={self.fill_mask_holes}"
        )

    def reset_episode(self) -> None:
        self._call_index = 0
        self._last_accepted_call_index = None
        self._last_accepted_mask = None

    @staticmethod
    def _boxes_xywh_norm_to_xyxy_px(
        boxes_xywh: Any,
        *,
        width: int,
        height: int,
    ) -> np.ndarray:
        boxes = np.asarray(boxes_xywh, dtype=np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        boxes_xyxy = boxes.copy()
        boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2]
        boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3]
        boxes_xyxy[:, [0, 2]] *= float(width)
        boxes_xyxy[:, [1, 3]] *= float(height)
        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, max(width - 1, 0))
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, max(height - 1, 0))
        return boxes_xyxy

    def segment(
        self,
        image_rgb: np.ndarray,
        text_prompt: Optional[str] = None,
        target_center_norm: Optional[np.ndarray] = None,
        target_center_max_distance: Optional[float] = None,
        fallback_prompts: Optional[Sequence[str]] = None,
        min_mask_area: float = 5e-4,
        max_mask_area: float = 0.25,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        image_rgb = np.asarray(image_rgb, dtype=np.uint8)
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image [H,W,3], got {image_rgb.shape}")

        requested_prompt = _normalize_prompt(text_prompt or self.text_prompt)
        target_center, target_valid = _parse_target_center_norm(target_center_norm)
        height, width = image_rgb.shape[:2]
        image_pil = self.Image.fromarray(image_rgb, mode="RGB")
        debug_index = self._debug_index
        self._debug_index += 1
        self._call_index += 1
        if self.debug_dir is not None:
            image_pil.save(self.debug_dir / f"frame_{debug_index:06d}_input.png")

        def run_prompt(prompt: str) -> Dict[str, Any]:
            inference_state = self.model.init_state(
                resource_path=[image_pil],
                offload_video_to_cpu=True,
                async_loading_frames=False,
            )
            with self.torch.inference_mode(), self.torch.autocast(
                device_type="cuda", dtype=self.torch.bfloat16
            ):
                _, outputs = self.model.add_prompt(
                    inference_state,
                    frame_idx=0,
                    text_str=prompt,
                    output_prob_thresh=self.confidence_threshold,
                )
            return outputs

        # Try task-aware alternatives before the configured generic prompt.
        # A generic `object.`/`bin.` detection can otherwise terminate the
        # search early and mask a better semantic fallback.
        prompt_candidates = [requested_prompt]
        prompt_candidates.extend(fallback_prompts or ())
        prompt_candidates.append(self.text_prompt)
        prompt_candidates = list(
            dict.fromkeys(_normalize_prompt(prompt) for prompt in prompt_candidates)
        )
        prompt_rejections: list[Dict[str, Any]] = []

        for prompt in prompt_candidates:
            outputs = run_prompt(prompt)
            masks = np.asarray(outputs.get("out_binary_masks", []), dtype=bool)
            if masks.ndim == 2:
                masks = masks[None]
            if masks.ndim != 3 or len(masks) == 0:
                prompt_rejections.append({"prompt": prompt, "reason": "no_detections"})
                continue

            scores = np.asarray(outputs.get("out_probs", []), dtype=np.float32).reshape(-1)
            if len(scores) != len(masks):
                scores = np.zeros((len(masks),), dtype=np.float32)
            obj_ids = np.asarray(outputs.get("out_obj_ids", []), dtype=np.int64).reshape(-1)
            if len(obj_ids) != len(masks):
                obj_ids = np.arange(len(masks), dtype=np.int64)
            boxes_xyxy = self._boxes_xywh_norm_to_xyxy_px(
                outputs.get("out_boxes_xywh", np.zeros((len(masks), 4), dtype=np.float32)),
                width=width,
                height=height,
            )
            if len(boxes_xyxy) != len(masks):
                boxes_xyxy = np.zeros((len(masks), 4), dtype=np.float32)

            order = np.argsort(-scores)
            if self.max_detections > 0:
                order = order[: self.max_detections]
            masks = masks[order]
            scores = scores[order]
            obj_ids = obj_ids[order]
            boxes_xyxy = boxes_xyxy[order]

            candidates = []
            distances = []
            for idx, candidate_mask in enumerate(masks):
                center_norm, center_valid = _mask_centroid_norm(candidate_mask)
                centroid_distance = None
                point_distance = None
                if target_valid and center_valid:
                    centroid_distance = float(
                        np.linalg.norm(
                            np.asarray(center_norm, dtype=np.float32) - target_center
                        )
                    )
                    point_distance = _mask_point_distance_norm(candidate_mask, target_center)
                distances.append(float("inf") if point_distance is None else point_distance)
                candidates.append(
                    {
                        "index": int(idx),
                        "obj_id": int(obj_ids[idx]),
                        "score": float(scores[idx]),
                        "label": prompt,
                        "box_xyxy": boxes_xyxy[idx].astype(np.float32).tolist(),
                        "area": _mask_area(candidate_mask),
                        "center_norm": center_norm,
                        "center_valid": bool(center_valid),
                        "target_center_distance": centroid_distance,
                        "target_point_distance": point_distance,
                    }
                )

            selected_index = 0
            selection_mode = "top1"
            selected_distance = None
            if target_valid and any(np.isfinite(distances)):
                selected_index = int(np.argmin(np.asarray(distances, dtype=np.float32)))
                selected_distance = float(distances[selected_index])
                selection_mode = "target_point"
                if (
                    target_center_max_distance is not None
                    and selected_distance > float(target_center_max_distance)
                ):
                    prompt_rejections.append(
                        {
                            "prompt": prompt,
                            "reason": "target_distance",
                            "distance": selected_distance,
                        }
                    )
                    continue

            mask = masks[selected_index].astype(bool)
            raw_area = _mask_area(mask)
            if not float(min_mask_area) <= raw_area <= float(max_mask_area):
                prompt_rejections.append(
                    {"prompt": prompt, "reason": "mask_area", "area": raw_area}
                )
                continue
            if self.fill_mask_holes:
                from scipy.ndimage import binary_fill_holes

                mask = binary_fill_holes(mask)
            mask = mask.astype(np.float32)
            self._last_accepted_mask = mask.copy()
            self._last_accepted_call_index = self._call_index
            if self.debug_dir is not None:
                self.Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(
                    self.debug_dir / f"frame_{debug_index:06d}_mask.png"
                )
            return mask, {
                "mask_source": "sam3_text",
                "prompt": prompt,
                "requested_prompt": requested_prompt,
                "prompts_tried": prompt_candidates[: len(prompt_rejections) + 1],
                "prompt_rejections": prompt_rejections,
                "scores": scores.astype(float).tolist(),
                "labels": [prompt] * len(masks),
                "boxes_xyxy": boxes_xyxy.astype(np.float32),
                "candidates": candidates,
                "candidate_count": len(candidates),
                "selection_mode": selection_mode,
                "selected_index": selected_index,
                "selected_candidate_distance": selected_distance,
                "target_center_norm": None if target_center is None else target_center.tolist(),
                "target_center_valid": bool(target_valid),
                "target_center_max_distance": target_center_max_distance,
                "raw_area": raw_area,
                "fill_mask_holes": self.fill_mask_holes,
                "area": _mask_area(mask),
            }

        if (
            self.point_fallback_enabled
            and self._last_accepted_mask is not None
            and self._last_accepted_call_index is not None
            and self._call_index - self._last_accepted_call_index <= self.point_fallback_max_age
        ):
            points, valid_point = _mask_point_prompt_grid_norm(self._last_accepted_mask)
            if valid_point:
                point_age_calls = self._call_index - self._last_accepted_call_index
                inference_state = self.model.init_state(
                    resource_path=[image_pil],
                    offload_video_to_cpu=True,
                    async_loading_frames=False,
                )
                with self.torch.inference_mode(), self.torch.autocast(
                    device_type="cuda", dtype=self.torch.bfloat16
                ):
                    _, outputs = self.model.add_prompt(
                        inference_state,
                        frame_idx=0,
                        points=self.torch.as_tensor(
                            points,
                            dtype=self.torch.float32,
                            device=self.torch.device(self.device),
                        ),
                        point_labels=self.torch.ones(
                            len(points),
                            dtype=self.torch.int32,
                            device=self.torch.device(self.device),
                        ),
                        obj_id=1,
                    )
                if outputs is None:
                    masks = np.zeros((0, 0, 0), dtype=bool)
                    scores = np.zeros((0,), dtype=np.float32)
                else:
                    masks = np.asarray(outputs.get("out_binary_masks", []), dtype=bool)
                    scores = np.asarray(
                        outputs.get("out_probs", []), dtype=np.float32
                    ).reshape(-1)
                    if len(scores) != len(masks):
                        scores = np.ones((len(masks),), dtype=np.float32)
                if masks.ndim == 2:
                    masks = masks[None]
                if masks.ndim == 3 and len(masks):
                    selected_index = int(np.argmax(scores))
                    mask = masks[selected_index].astype(bool)
                    raw_area = _mask_area(mask)
                    if float(min_mask_area) <= raw_area <= float(max_mask_area):
                        if self.fill_mask_holes:
                            from scipy.ndimage import binary_fill_holes

                            mask = binary_fill_holes(mask)
                        mask = mask.astype(np.float32)
                        self._last_accepted_mask = mask.copy()
                        self._last_accepted_call_index = self._call_index
                        if self.debug_dir is not None:
                            self.Image.fromarray(
                                (mask * 255).astype(np.uint8), mode="L"
                            ).save(
                                self.debug_dir
                                / f"frame_{debug_index:06d}_point_mask.png"
                            )
                        return mask, {
                            "mask_source": "sam3_point_fallback",
                            "prompt": "previous_mask_point",
                            "requested_prompt": requested_prompt,
                            "prompts_tried": prompt_candidates,
                            "prompt_rejections": prompt_rejections,
                            "point_prompt": points.tolist(),
                            "point_age_calls": point_age_calls,
                            "scores": scores.astype(float).tolist(),
                            "labels": ["previous_mask_point"] * len(masks),
                            "candidate_count": len(masks),
                            "selection_mode": "previous_mask_point",
                            "selected_index": selected_index,
                            "target_center_valid": bool(target_valid),
                            "raw_area": raw_area,
                            "fill_mask_holes": self.fill_mask_holes,
                            "area": _mask_area(mask),
                        }
                    prompt_rejections.append(
                        {
                            "prompt": "previous_mask_point",
                            "reason": "mask_area",
                            "area": raw_area,
                        }
                    )
                else:
                    prompt_rejections.append(
                        {
                            "prompt": "previous_mask_point",
                            "reason": "no_detections",
                            "point": points.tolist(),
                            "point_age_calls": point_age_calls,
                        }
                    )

        raise NoDetectionsError(
            "No acceptable SAM3 mask for prompts "
            f"{prompt_candidates!r}; rejections={prompt_rejections!r}."
        )


class OnlineGroundedSAM2Segmenter:
    def __init__(
        self,
        *,
        grounded_sam2_root: Path,
        checkpoint_root: Path,
        sam2_checkpoint: Optional[Path],
        sam2_model_cfg: str,
        grounding_dino_config: Optional[Path],
        grounding_dino_checkpoint: Optional[Path],
        text_encoder_path: Optional[Path],
        text_prompt: str,
        box_threshold: float,
        text_threshold: float,
        max_detections: int,
        device: str,
        enable_grounding: bool = True,
    ) -> None:
        _add_grounded_sam2_to_path(grounded_sam2_root)

        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"Missing SAM2 runtime dependency while importing {exc.name!r}. "
                "Install the SAM2 requirements before running the server."
            ) from exc

        self.torch = torch
        self.device = str(device)
        self.enable_grounding = bool(enable_grounding)
        self.text_prompt = _normalize_prompt(text_prompt)
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.max_detections = int(max_detections)
        self.Image = None
        self.predict = None
        self.box_convert = None
        self.grounding_model = None
        self.transform = None

        sam2_checkpoint = (
            sam2_checkpoint.expanduser().resolve()
            if sam2_checkpoint is not None
            else checkpoint_root / "sam2.1_hiera_large.pt"
        )
        for label, path in (
            ("Grounded-SAM-2 root", grounded_sam2_root),
            ("SAM2 checkpoint", sam2_checkpoint),
        ):
            exists = path.is_dir() if label.endswith("root") else path.is_file()
            if not exists:
                raise FileNotFoundError(f"{label} not found: {path}")

        if self.enable_grounding:
            try:
                from PIL import Image
                import grounding_dino.groundingdino.datasets.transforms as T
                from grounding_dino.groundingdino.models import build_model as build_grounding_model
                from grounding_dino.groundingdino.util.inference import predict
                from grounding_dino.groundingdino.util.misc import clean_state_dict
                from grounding_dino.groundingdino.util.slconfig import SLConfig
                from torchvision.ops import box_convert
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    f"Missing GroundingDINO runtime dependency while importing {exc.name!r}. "
                    "Install the GroundingDINO requirements for grounded segmentation."
                ) from exc

            grounding_dino_config = (
                grounding_dino_config.expanduser().resolve()
                if grounding_dino_config is not None
                else grounded_sam2_root / "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
            )
            grounding_dino_checkpoint = (
                grounding_dino_checkpoint.expanduser().resolve()
                if grounding_dino_checkpoint is not None
                else checkpoint_root / "groundingdino_swint_ogc.pth"
            )
            text_encoder_path = (
                text_encoder_path.expanduser().resolve()
                if text_encoder_path is not None
                else checkpoint_root / "bert-base-uncased"
            )
            for label, path in (
                ("Grounding DINO config", grounding_dino_config),
                ("Grounding DINO checkpoint", grounding_dino_checkpoint),
                ("BERT text encoder", text_encoder_path),
            ):
                exists = path.is_dir() if label == "BERT text encoder" else path.is_file()
                if not exists:
                    raise FileNotFoundError(f"{label} not found: {path}")

            model_args = SLConfig.fromfile(str(grounding_dino_config))
            model_args.device = self.device
            model_args.text_encoder_type = str(text_encoder_path)
            self.grounding_model = build_grounding_model(model_args)
            checkpoint = torch.load(str(grounding_dino_checkpoint), map_location="cpu")
            self.grounding_model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
            self.grounding_model.to(self.device).eval()
            self.Image = Image
            self.predict = predict
            self.box_convert = box_convert
            self.transform = T.Compose(
                [
                    T.RandomResize([800], max_size=1333),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )

        sam2_image_model = build_sam2(sam2_model_cfg, str(sam2_checkpoint), device=self.device)
        self.image_predictor = SAM2ImagePredictor(sam2_image_model)

        if self.enable_grounding:
            _debug_print(
                "Grounded-SAM-2 ready | "
                f"prompt={self.text_prompt!r} | box_threshold={self.box_threshold} | "
                f"text_threshold={self.text_threshold} | max_detections={self.max_detections}"
            )
        else:
            _debug_print("Point-SAM2 ready | GroundingDINO disabled")

    def _preprocess_grounding_image(self, image_rgb: np.ndarray) -> Any:
        if not self.enable_grounding:
            raise RuntimeError("GroundingDINO is disabled for this point-SAM2 segmenter.")
        image_pil = self.Image.fromarray(np.asarray(image_rgb, dtype=np.uint8)).convert("RGB")
        image_tensor, _ = self.transform(image_pil, None)
        return image_tensor

    def _detect_boxes(
        self,
        image_rgb: np.ndarray,
        text_prompt: Optional[str] = None,
    ) -> tuple[np.ndarray, list[float], list[str]]:
        if not self.enable_grounding:
            raise RuntimeError("GroundingDINO is disabled for this point-SAM2 segmenter.")
        torch = self.torch
        image_tensor = self._preprocess_grounding_image(image_rgb)
        prompt = _normalize_prompt(text_prompt or self.text_prompt)
        if self.device.startswith("cuda"):
            autocast_off = torch.autocast(device_type="cuda", enabled=False)
        else:
            autocast_off = contextlib.nullcontext()
        with torch.inference_mode(), autocast_off:
            boxes, confidences, labels = self.predict(
                model=self.grounding_model,
                image=image_tensor.float(),
                caption=prompt,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                device=self.device,
            )

        if boxes.numel() == 0:
            return np.zeros((0, 4), dtype=np.float32), [], []

        height, width = image_rgb.shape[:2]
        scale = torch.tensor([width, height, width, height], dtype=boxes.dtype)
        boxes_xyxy = self.box_convert(boxes=boxes * scale, in_fmt="cxcywh", out_fmt="xyxy")
        confidences_list = confidences.detach().cpu().numpy().astype(float).tolist()
        boxes_np = boxes_xyxy.detach().cpu().numpy().astype(np.float32)
        boxes_np[:, [0, 2]] = np.clip(boxes_np[:, [0, 2]], 0, max(width - 1, 0))
        boxes_np[:, [1, 3]] = np.clip(boxes_np[:, [1, 3]], 0, max(height - 1, 0))

        order = np.argsort(-np.asarray(confidences_list, dtype=np.float32))
        if self.max_detections > 0:
            order = order[: self.max_detections]
        return (
            boxes_np[order],
            [float(confidences_list[int(idx)]) for idx in order],
            [labels[int(idx)] for idx in order],
        )

    @staticmethod
    def _squeeze_sam_masks(masks: Any, expected_count: int) -> np.ndarray:
        masks = np.asarray(masks)
        if masks.ndim == 2:
            masks = masks[None, :, :]
        elif masks.ndim == 3:
            if masks.shape[0] != expected_count and masks.shape[0] == 1:
                masks = np.repeat(masks, expected_count, axis=0)
        elif masks.ndim == 4:
            masks = masks[:, 0, :, :]
        else:
            raise ValueError(f"Unsupported SAM mask shape: {masks.shape}")
        if masks.shape[0] != expected_count:
            raise ValueError(f"SAM mask count mismatch: masks={masks.shape[0]} boxes={expected_count}")
        return masks.astype(bool)

    @staticmethod
    def _squeeze_point_masks(masks: Any) -> np.ndarray:
        masks = np.asarray(masks)
        if masks.ndim == 2:
            masks = masks[None, :, :]
        elif masks.ndim == 4:
            masks = masks[:, 0, :, :]
        elif masks.ndim != 3:
            raise ValueError(f"Unsupported SAM point mask shape: {masks.shape}")
        return masks.astype(bool)

    def _segment_from_point(
        self,
        image_rgb: np.ndarray,
        target_center_norm: np.ndarray,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        torch = self.torch
        height, width = image_rgb.shape[:2]
        center = np.asarray(target_center_norm, dtype=np.float32).reshape(2)
        point_xy = np.asarray(
            [[float(center[0]) * max(width - 1, 1), float(center[1]) * max(height - 1, 1)]],
            dtype=np.float32,
        )
        point_labels = np.asarray([1], dtype=np.int32)

        if self.device.startswith("cuda"):
            autocast_cm = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            autocast_cm = contextlib.nullcontext()
        with torch.inference_mode(), autocast_cm:
            self.image_predictor.set_image(image_rgb)
            masks, scores, _ = self.image_predictor.predict(
                point_coords=point_xy,
                point_labels=point_labels,
                box=None,
                multimask_output=True,
            )

        masks = self._squeeze_point_masks(masks)
        scores_np = np.asarray(scores, dtype=np.float32).reshape(-1)
        if scores_np.shape[0] != masks.shape[0]:
            scores_np = np.zeros((masks.shape[0],), dtype=np.float32)
        selected = int(np.argmax(scores_np)) if scores_np.size else 0
        mask = masks[selected].astype(np.float32)
        center_norm, center_valid = _mask_centroid_norm(mask)
        return mask, {
            "point_xy": point_xy.reshape(2).astype(np.float32).tolist(),
            "point_scores": scores_np.astype(float).tolist(),
            "point_selected_index": selected,
            "point_mask_area": _mask_area(mask),
            "point_mask_center_norm": center_norm,
            "point_mask_center_valid": bool(center_valid),
        }

    def segment_from_point(
        self,
        image_rgb: np.ndarray,
        target_center_norm: np.ndarray,
        text_prompt: Optional[str] = None,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        image_rgb = np.asarray(image_rgb, dtype=np.uint8)
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image [H,W,3], got {image_rgb.shape}")
        target_center, target_valid = _parse_target_center_norm(target_center_norm)
        if not target_valid or target_center is None:
            raise NoDetectionsError("SAM2 point prompt requires a valid target center.")
        mask, point_info = self._segment_from_point(image_rgb, target_center)
        return mask, {
            "prompt": _normalize_prompt(text_prompt or self.text_prompt),
            "scores": [],
            "labels": [],
            "boxes_xyxy": np.zeros((0, 4), dtype=np.float32),
            "candidates": [],
            "candidate_count": 0,
            "selection_mode": "target_point",
            "selected_index": None,
            "selected_candidate_distance": None,
            "target_center_norm": target_center.tolist(),
            "target_center_valid": True,
            "target_center_max_distance": None,
            "area": _mask_area(mask),
            **point_info,
        }

    def segment(
        self,
        image_rgb: np.ndarray,
        text_prompt: Optional[str] = None,
        target_center_norm: Optional[np.ndarray] = None,
        target_center_max_distance: Optional[float] = None,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        image_rgb = np.asarray(image_rgb, dtype=np.uint8)
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image [H,W,3], got {image_rgb.shape}")

        prompt = _normalize_prompt(text_prompt or self.text_prompt)
        target_center, target_valid = _parse_target_center_norm(target_center_norm)
        max_distance = (
            None
            if target_center_max_distance is None
            else float(target_center_max_distance)
        )
        boxes_xyxy, scores, labels = self._detect_boxes(image_rgb, text_prompt=prompt)
        if len(boxes_xyxy) == 0:
            if target_valid:
                point_mask, point_info = self._segment_from_point(image_rgb, target_center)
                return point_mask, {
                    "prompt": prompt,
                    "scores": [],
                    "labels": [],
                    "boxes_xyxy": np.zeros((0, 4), dtype=np.float32),
                    "candidates": [],
                    "candidate_count": 0,
                    "selection_mode": "target_point_no_detections",
                    "selected_index": None,
                    "selected_candidate_distance": None,
                    "target_center_norm": target_center.tolist(),
                    "target_center_valid": True,
                    "target_center_max_distance": max_distance,
                    "area": _mask_area(point_mask),
                    **point_info,
                }
            raise NoDetectionsError(f"No detections for prompt {prompt!r}.")

        torch = self.torch
        if self.device.startswith("cuda"):
            autocast_cm = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            autocast_cm = contextlib.nullcontext()
        with torch.inference_mode(), autocast_cm:
            self.image_predictor.set_image(image_rgb)
            masks, _, _ = self.image_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=boxes_xyxy,
                multimask_output=False,
            )
        masks = self._squeeze_sam_masks(masks, expected_count=len(boxes_xyxy))
        candidate_info = []
        for idx, candidate_mask in enumerate(masks):
            center_norm, center_valid = _mask_centroid_norm(candidate_mask)
            candidate_info.append(
                {
                    "index": int(idx),
                    "score": float(scores[idx]),
                    "label": str(labels[idx]),
                    "box_xyxy": boxes_xyxy[idx].astype(np.float32).tolist(),
                    "area": _mask_area(candidate_mask),
                    "center_norm": center_norm,
                    "center_valid": bool(center_valid),
                }
            )

        selected_index: Optional[int] = None
        selection_mode = "top1"
        selected_candidate_distance: Optional[float] = None
        if target_valid and candidate_info:
            distances = []
            for item in candidate_info:
                if item["center_valid"]:
                    center = np.asarray(item["center_norm"], dtype=np.float32)
                    distance = float(np.linalg.norm(center - target_center))
                else:
                    distance = float("inf")
                item["target_center_distance"] = distance
                distances.append(distance)
            selected_index = int(np.argmin(np.asarray(distances, dtype=np.float32)))
            selected_candidate_distance = float(distances[selected_index])
            union = masks[selected_index].astype(np.float32)
            selection_mode = "target_center"
            if max_distance is not None and selected_candidate_distance > max_distance:
                point_mask, point_info = self._segment_from_point(image_rgb, target_center)
                return point_mask, {
                    "prompt": prompt,
                    "scores": scores,
                    "labels": labels,
                    "boxes_xyxy": boxes_xyxy.astype(np.float32),
                    "candidates": candidate_info,
                    "candidate_count": len(candidate_info),
                    "selection_mode": "target_point_fallback",
                    "selected_index": selected_index,
                    "selected_candidate_distance": selected_candidate_distance,
                    "target_center_norm": target_center.tolist(),
                    "target_center_valid": bool(target_valid),
                    "target_center_max_distance": max_distance,
                    "area": _mask_area(point_mask),
                    **point_info,
                }
        else:
            selected_index = 0
            union = masks[selected_index].astype(np.float32)
        return union, {
            "prompt": prompt,
            "scores": scores,
            "labels": labels,
            "boxes_xyxy": boxes_xyxy.astype(np.float32),
            "candidates": candidate_info,
            "candidate_count": len(candidate_info),
            "selection_mode": selection_mode,
            "selected_index": selected_index,
            "selected_candidate_distance": selected_candidate_distance,
            "target_center_norm": None if target_center is None else target_center.tolist(),
            "target_center_valid": bool(target_valid),
            "target_center_max_distance": max_distance,
            "area": _mask_area(union),
        }


class OnlineTrajectoryMaskExpert:
    def __init__(self, *, checkpoint_path: Path, device: str) -> None:
        import torch

        from trajwam.models.trajectory import TrajectoryMaskExpert

        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"TrajectoryMaskExpert checkpoint not found: {checkpoint_path}")
        payload = torch.load(str(checkpoint_path), map_location="cpu")
        cfg = dict(payload.get("config", {}) or {})
        self.history_len = int(cfg.get("history_len", 4))
        self.future_len = int(cfg.get("future_len", 8))
        self.frame_stride = int(cfg.get("frame_stride", 4))
        image_size = cfg.get("image_size", [120, 160])
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.mask_threshold = float(cfg.get("mask_threshold", 0.5))
        base_channels = int(cfg.get("base_channels", 32))
        self.device = str(device)
        self.torch = torch

        model = TrajectoryMaskExpert(
            history_len=self.history_len,
            future_len=self.future_len,
            base_channels=base_channels,
        )
        state = payload.get("model", payload)
        model.load_state_dict(state, strict=True)
        self.model = model.to(device=self.device, dtype=torch.float32).eval()
        _debug_print(
            "TrajectoryMaskExpert ready | "
            f"history={self.history_len} | future={self.future_len} | "
            f"frame_stride={self.frame_stride} | image_size={self.image_size}"
        )

    def predict(self, history_masks: np.ndarray, *, threshold: float) -> np.ndarray:
        torch = self.torch
        history = np.asarray(history_masks, dtype=np.float32)
        if history.shape != (self.history_len, *self.image_size):
            raise ValueError(
                "history mask shape mismatch: "
                f"expected {(self.history_len, *self.image_size)}, got {history.shape}"
            )
        tensor = torch.from_numpy(history).unsqueeze(0).unsqueeze(2).to(
            device=self.device,
            dtype=torch.float32,
        )
        with torch.inference_mode():
            logits = self.model(tensor)
            pred = (logits.sigmoid() >= float(threshold)).to(torch.float32)
        return pred[0, :, 0].detach().cpu().numpy().astype(np.float32)


class MotionWAMInferenceEngine:
    def __init__(self, usr_cfg: Dict[str, Any]) -> None:
        self.motionwam_root = _resolve_path(
            usr_cfg.get("motionwam_root", usr_cfg.get("fastwam_root", ".")),
            base=Path.cwd(),
        )
        _ensure_motionwam_path(self.motionwam_root)

        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        from trajwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        from trajwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

        self.DEFAULT_PROMPT = DEFAULT_PROMPT
        self.OmegaConf = OmegaConf
        self.instantiate = instantiate
        self.torch = torch
        self._lock = threading.RLock()

        model_base_path = _resolve_optional_path(usr_cfg.get("model_base_path"), base=self.motionwam_root)
        if model_base_path is not None:
            os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", str(model_base_path))
        if _parse_bool(usr_cfg.get("skip_model_download", True), default=True):
            os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")

        config_path = _resolve_optional_path(
            usr_cfg.get("motionwam_config_path", usr_cfg.get("run_config_path")),
            base=self.motionwam_root,
        )
        if config_path is None:
            raise ValueError("MotionWAM server requires `motionwam_config_path`.")
        if not config_path.is_file():
            raise FileNotFoundError(f"MotionWAM config not found: {config_path}")
        self.cfg = _load_run_config(config_path)

        run_dir = config_path.parent
        base_checkpoint_path = _resolve_optional_path(
            usr_cfg.get("base_checkpoint_path", usr_cfg.get("base_checkpoint")),
            base=self.motionwam_root,
        )
        if base_checkpoint_path is None:
            resume = self.cfg.get("resume")
            if not _is_none_like(resume):
                base_checkpoint_path = _resolve_path(resume, base=self.motionwam_root)
        video_checkpoint_path = _resolve_optional_path(
            usr_cfg.get(
                "video_checkpoint_path",
                usr_cfg.get("video_dit_checkpoint_path"),
            ),
            base=self.motionwam_root,
        )
        trajectory_checkpoint_path = _resolve_optional_path(
            usr_cfg.get(
                "trajectory_control_checkpoint_path",
                usr_cfg.get("trajectory_checkpoint_path", usr_cfg.get("checkpoint_path")),
            ),
            base=self.motionwam_root,
        )
        action_checkpoint_path = _resolve_optional_path(
            usr_cfg.get(
                "action_checkpoint_path",
                usr_cfg.get("action_dit_checkpoint_path"),
            ),
            base=self.motionwam_root,
        )
        if trajectory_checkpoint_path is None:
            raise ValueError("MotionWAM server requires `trajectory_control_checkpoint_path`.")
        dataset_stats_path = _resolve_optional_path(usr_cfg.get("dataset_stats_path"), base=self.motionwam_root)
        if dataset_stats_path is None:
            dataset_stats_path = run_dir / "dataset_stats.json"
        self.dataset_stats_path = dataset_stats_path

        for label, path in (
            ("MotionWAM config", config_path),
            ("trajectory control checkpoint", trajectory_checkpoint_path),
            ("dataset stats", dataset_stats_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"{label} not found: {path}")
        if base_checkpoint_path is not None and not base_checkpoint_path.is_file():
            raise FileNotFoundError(f"base checkpoint not found: {base_checkpoint_path}")
        if video_checkpoint_path is not None and not video_checkpoint_path.is_file():
            raise FileNotFoundError(f"video checkpoint not found: {video_checkpoint_path}")
        if action_checkpoint_path is not None and not action_checkpoint_path.is_file():
            raise FileNotFoundError(f"action checkpoint not found: {action_checkpoint_path}")

        device = str(usr_cfg.get("device") or self.cfg.get("EVALUATION", {}).get("device") or "cuda")
        if device.startswith("cuda") and not torch.cuda.is_available():
            _debug_print("CUDA is unavailable; falling back to CPU.")
            device = "cpu"
        self.device = device
        self.model_dtype = _mixed_precision_to_model_dtype(
            usr_cfg.get("mixed_precision") or self.cfg.get("mixed_precision", "bf16")
        )
        if self.device == "cpu":
            self.model_dtype = torch.float32

        model_cfg = OmegaConf.create(OmegaConf.to_container(self.cfg.model, resolve=True))
        model_cfg.load_text_encoder = True
        model_cfg.skip_dit_load_from_pretrain = True
        model_cfg.action_dit_pretrained_path = None
        self.model = instantiate(model_cfg, model_dtype=self.model_dtype, device=self.device)
        if base_checkpoint_path is not None:
            _debug_print(f"Loading base checkpoint: {base_checkpoint_path}")
            self.model.load_checkpoint(str(base_checkpoint_path), optimizer=None)
        if video_checkpoint_path is not None:
            from trajwam.models.wan22.video_distillation import load_video_dit_checkpoint

            _debug_print(f"Loading video checkpoint: {video_checkpoint_path}")
            load_video_dit_checkpoint(
                self.model.video_expert,
                str(video_checkpoint_path),
                strict=False,
            )
        _debug_print(f"Loading trajectory control checkpoint: {trajectory_checkpoint_path}")
        self.model.load_checkpoint(str(trajectory_checkpoint_path), optimizer=None)
        if action_checkpoint_path is not None:
            _debug_print(f"Loading action checkpoint: {action_checkpoint_path}")
            self.model.load_checkpoint(str(action_checkpoint_path), optimizer=None)
        self.model = self.model.to(self.device).eval()

        self.processor = instantiate(self.cfg.data.train.processor).eval()
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)
        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")
        self.action_dim = int(action_meta[0]["shape"])
        requested_action_type = str(
            usr_cfg.get("fastwam_action_type", usr_cfg.get("action_type", ""))
        ).strip().lower()
        if requested_action_type in {"", "none", "null"}:
            self.action_type = "ee" if self.action_dim == 16 else "qpos"
        else:
            self.action_type = requested_action_type
        if self.action_type not in {"qpos", "ee"}:
            raise ValueError(f"Unsupported action_type={self.action_type!r}.")
        expected_action_dim = 16 if self.action_type == "ee" else 14
        if self.action_dim != expected_action_dim:
            raise ValueError(
                f"action_type={self.action_type!r} expects action_dim={expected_action_dim}, "
                f"but config action_dim={self.action_dim}."
            )

        action_horizon = _parse_optional_int(usr_cfg.get("action_horizon"))
        if action_horizon is None:
            eval_cfg = self.cfg.get("EVALUATION", {})
            eval_horizon = _parse_optional_int(eval_cfg.get("action_horizon")) if eval_cfg is not None else None
            action_horizon = eval_horizon if eval_horizon is not None else int(self.cfg.data.train.num_frames) - 1
        self.action_horizon = int(action_horizon)
        if self.action_horizon <= 0:
            raise ValueError(f"`action_horizon` must be positive, got {self.action_horizon}")

        replan_steps = _parse_optional_int(usr_cfg.get("replan_steps"))
        if replan_steps is None:
            replan_steps = int(self.cfg.get("EVALUATION", {}).get("replan_steps", 8))
        self.replan_steps = int(max(1, min(replan_steps, self.action_horizon)))

        num_inference_steps = _parse_optional_int(usr_cfg.get("num_inference_steps"))
        if num_inference_steps is None:
            num_inference_steps = int(
                self.cfg.get("EVALUATION", {}).get(
                    "num_inference_steps",
                    self.cfg.get("eval_num_inference_steps", 10),
                )
            )
        self.num_inference_steps = int(num_inference_steps)
        if self.num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be positive, got {self.num_inference_steps}")
        eval_cfg = self.cfg.get("EVALUATION", {})
        if eval_cfg is None:
            eval_cfg = {}
        video_num_inference_steps = _parse_optional_int(
            usr_cfg.get(
                "video_num_inference_steps",
                usr_cfg.get("num_video_inference_steps"),
            )
        )
        if video_num_inference_steps is None:
            video_num_inference_steps = _parse_optional_int(
                eval_cfg.get(
                    "video_num_inference_steps",
                    eval_cfg.get("num_video_inference_steps"),
                )
            )
        action_num_inference_steps = _parse_optional_int(
            usr_cfg.get(
                "action_num_inference_steps",
                usr_cfg.get("num_action_inference_steps"),
            )
        )
        if action_num_inference_steps is None:
            action_num_inference_steps = _parse_optional_int(
                eval_cfg.get(
                    "action_num_inference_steps",
                    eval_cfg.get("num_action_inference_steps"),
                )
            )
        self.video_num_inference_steps = int(
            video_num_inference_steps
            if video_num_inference_steps is not None
            else self.num_inference_steps
        )
        self.action_num_inference_steps = int(
            action_num_inference_steps
            if action_num_inference_steps is not None
            else self.num_inference_steps
        )
        if self.video_num_inference_steps <= 0:
            raise ValueError(
                "`video_num_inference_steps` must be positive, "
                f"got {self.video_num_inference_steps}"
            )
        if self.action_num_inference_steps <= 0:
            raise ValueError(
                "`action_num_inference_steps` must be positive, "
                f"got {self.action_num_inference_steps}"
            )
        self.sigma_shift = _parse_optional_float(usr_cfg.get("sigma_shift"))
        if self.sigma_shift is None:
            self.sigma_shift = _parse_optional_float(eval_cfg.get("sigma_shift"))
        self.seed = _parse_optional_int(usr_cfg.get("fastwam_seed", usr_cfg.get("seed")))
        self.text_cfg_scale = float(usr_cfg.get("text_cfg_scale", 1.0))
        self.negative_prompt = str(usr_cfg.get("negative_prompt", ""))
        self.rand_device = str(usr_cfg.get("rand_device", "cpu"))
        self.tiled = _parse_bool(usr_cfg.get("tiled"), default=False)
        self.action_output_diagnostic_enabled = _parse_bool(
            usr_cfg.get("action_output_diagnostic_enabled"),
            default=False,
        )
        self.num_video_frames = _parse_optional_int(usr_cfg.get("num_video_frames"))
        if self.num_video_frames is None:
            self.num_video_frames = (
                (int(self.cfg.data.train.num_frames) - 1)
                // int(self.cfg.data.train.action_video_freq_ratio)
                + 1
            )
        self.num_video_frames = int(self.num_video_frames)
        self.video_frame_stride = (
            int(self.cfg.data.train.global_sample_stride)
            * int(self.cfg.data.train.action_video_freq_ratio)
        )
        self.action_inference_mode = str(
            usr_cfg.get(
                "motionwam_action_inference_mode",
                usr_cfg.get("action_inference_mode", "fastwam_cache"),
            )
        ).strip().lower()
        action_mode_aliases = {
            "fastwam": "fastwam_cache",
            "cache": "fastwam_cache",
            "action": "fastwam_cache",
            "infer_action": "fastwam_cache",
            "joint": "joint_control",
            "infer_joint": "joint_control",
            "trajectory": "joint_control",
        }
        self.action_inference_mode = action_mode_aliases.get(
            self.action_inference_mode,
            self.action_inference_mode,
        )
        if self.action_inference_mode not in {"fastwam_cache", "joint_control"}:
            raise ValueError(
                "`motionwam_action_inference_mode` must be one of "
                "fastwam_cache or joint_control."
            )

        self.trajectory_control_enabled = getattr(self.model, "trajectory_controlnet", None) is not None
        self.use_online_masks = _parse_bool(
            usr_cfg.get("trajectory_control_use_online_masks"),
            default=self.trajectory_control_enabled,
        )
        self.mask_records: deque[MaskRecord] = deque(maxlen=int(usr_cfg.get("trajectory_mask_buffer_size", 512)))
        self.trajectory_mask_bootstrap_mode = str(
            usr_cfg.get("trajectory_mask_bootstrap_mode", "none")
        ).strip().lower()
        if self.trajectory_mask_bootstrap_mode not in {"none", "linear_velocity"}:
            raise ValueError(
                "`trajectory_mask_bootstrap_mode` must be one of: none, linear_velocity."
            )
        self.trajectory_mask_bootstrap_max_speed = float(
            usr_cfg.get("trajectory_mask_bootstrap_max_speed_px_per_step", 8.0)
        )
        if self.trajectory_mask_bootstrap_max_speed <= 0:
            raise ValueError("`trajectory_mask_bootstrap_max_speed_px_per_step` must be positive.")
        self.trajectory_mask_bootstrap_initial_velocity_scale = float(
            usr_cfg.get("trajectory_mask_bootstrap_initial_velocity_scale", 1.0)
        )
        if self.trajectory_mask_bootstrap_initial_velocity_scale <= 0:
            raise ValueError("`trajectory_mask_bootstrap_initial_velocity_scale` must be positive.")
        self._trajectory_mask_bootstrap_anchor_step: Optional[int] = None
        self.mask_missing_detection = str(usr_cfg.get("trajectory_mask_missing_detection", "previous")).strip().lower()
        if self.mask_missing_detection not in {"previous", "zero", "error"}:
            raise ValueError(
                "`trajectory_mask_missing_detection` must be one of "
                "previous, zero, error."
            )
        self.sam3_point_fallback_enabled = _parse_bool(
            usr_cfg.get("sam3_point_fallback"),
            default=False,
        )
        self.sam3_point_fallback_max_age = int(
            usr_cfg.get("sam3_point_fallback_max_age", 8)
        )
        if self.sam3_point_fallback_max_age < 1:
            raise ValueError("`sam3_point_fallback_max_age` must be positive.")
        self.trajectory_mask_threshold = float(usr_cfg.get("trajectory_mask_threshold", 0.5))
        self.trajectory_mask_conditioning = str(
            usr_cfg.get("trajectory_mask_conditioning", "real")
        ).strip().lower()
        if self.trajectory_mask_conditioning not in {"real", "static", "zero"}:
            raise ValueError(
                "`trajectory_mask_conditioning` must be one of: real, static, zero."
            )
        self.trajectory_mask_segmentation_mode = str(
            usr_cfg.get("trajectory_mask_segmentation_mode", "grounded_sam2")
        ).strip().lower()
        segmentation_mode_aliases = {
            "grounded": "grounded_sam2",
            "groundingdino": "grounded_sam2",
            "grounding_dino": "grounded_sam2",
            "dino_sam": "grounded_sam2",
            "dino_sam2": "grounded_sam2",
            "point": "point_sam2",
            "sam_point": "point_sam2",
            "sam2_point": "point_sam2",
            "oracle_point": "point_sam2",
            "point_fallback": "grounded_sam2_point_fallback",
            "grounded_sam2_fallback": "grounded_sam2_point_fallback",
            "sam3": "sam3_text",
            "grounded_sam3": "sam3_text",
            "gt": "gt_actor",
            "oracle": "gt_actor",
            "actor_segmentation": "gt_actor",
        }
        self.trajectory_mask_segmentation_mode = segmentation_mode_aliases.get(
            self.trajectory_mask_segmentation_mode,
            self.trajectory_mask_segmentation_mode,
        )
        if self.trajectory_mask_segmentation_mode not in {
            "grounded_sam2",
            "grounded_sam2_point_fallback",
            "point_sam2",
            "sam3_text",
            "gt_actor",
        }:
            raise ValueError(
                "`trajectory_mask_segmentation_mode` must be one of: "
                "grounded_sam2, grounded_sam2_point_fallback, point_sam2, sam3_text, "
                "gt_actor."
            )
        self.trajectory_mask_target_hint_enabled = _parse_bool(
            usr_cfg.get("trajectory_mask_target_hint_enabled"),
            default=self.trajectory_mask_segmentation_mode in {"point_sam2", "sam3_text"},
        )
        self.trajectory_mask_target_hint_max_distance = float(
            usr_cfg.get("trajectory_mask_target_hint_max_distance", 0.12)
        )
        self.segmenter: Optional[Any] = None
        self.mask_expert: Optional[OnlineTrajectoryMaskExpert] = None
        self.grounding_text_source = str(
            usr_cfg.get("grounding_text_source", usr_cfg.get("trajectory_mask_grounding_text_source", "fixed"))
        ).strip().lower()
        if self.grounding_text_source not in {"fixed", "instruction"}:
            raise ValueError("`grounding_text_source` must be one of: fixed, instruction.")
        self.current_instruction: str = ""
        self.current_grounding_text: Optional[str] = None
        self.current_task_name: str = str(usr_cfg.get("task_name", "")).strip().lower()
        eval_output_dir = _resolve_optional_path(usr_cfg.get("eval_output_dir"), base=Path.cwd())
        self.model_prediction_video_enabled = _parse_bool(
            usr_cfg.get("model_prediction_video_enabled"),
            default=False,
        )
        model_prediction_video_dir = _resolve_optional_path(
            usr_cfg.get("model_prediction_video_dir"),
            base=Path.cwd(),
        )
        if model_prediction_video_dir is None and eval_output_dir is not None:
            model_prediction_video_dir = eval_output_dir / "model_prediction_viz"
        self.model_prediction_video_dir = model_prediction_video_dir
        self.model_prediction_video_fps = float(
            usr_cfg.get("model_prediction_video_fps", 8.0)
        )
        self.trajectory_control_alignment_video_enabled = _parse_bool(
            usr_cfg.get("trajectory_control_alignment_video_enabled"),
            default=True,
        )
        trajectory_control_alignment_video_dir = _resolve_optional_path(
            usr_cfg.get("trajectory_control_alignment_video_dir"),
            base=Path.cwd(),
        )
        if trajectory_control_alignment_video_dir is None and eval_output_dir is not None:
            trajectory_control_alignment_video_dir = (
                eval_output_dir / "trajectory_control_alignment_viz"
            )
        self.trajectory_control_alignment_video_dir = trajectory_control_alignment_video_dir
        self._prediction_video_episode_index: Optional[int] = None
        self._prediction_video_next_episode_index = 0
        self._prediction_video_replan_index = 0
        self.trajectory_mask_expert_video_enabled = _parse_bool(
            usr_cfg.get(
                "trajectory_mask_expert_video_enabled",
                usr_cfg.get("trajectory_mask_viz_enabled"),
            ),
            default=True,
        )
        trajectory_mask_video_dir = _resolve_optional_path(
            usr_cfg.get("trajectory_mask_expert_video_dir", usr_cfg.get("trajectory_mask_viz_dir")),
            base=Path.cwd(),
        )
        if trajectory_mask_video_dir is None and eval_output_dir is not None:
            trajectory_mask_video_dir = eval_output_dir / "trajectory_mask_expert_viz"
        self.trajectory_mask_expert_video_dir = trajectory_mask_video_dir
        self.trajectory_mask_expert_video_fps = float(
            usr_cfg.get("trajectory_mask_expert_video_fps", usr_cfg.get("trajectory_mask_viz_fps", 10.0))
        )
        self._mask_viz_episode_index: Optional[int] = None
        self._mask_viz_next_episode_index = 0
        self._mask_viz_frames: list[np.ndarray] = []
        self._mask_viz_records: list[Dict[str, Any]] = []
        if self.use_online_masks:
            mask_expert_path = _resolve_optional_path(
                usr_cfg.get("trajectory_mask_expert_checkpoint"),
                base=self.motionwam_root,
            )
            if mask_expert_path is None:
                raise ValueError("`trajectory_mask_expert_checkpoint` is required for online trajectory masks.")
            self.mask_expert = OnlineTrajectoryMaskExpert(
                checkpoint_path=mask_expert_path,
                device=self.device,
            )
            if self.mask_expert.frame_stride != self.video_frame_stride:
                raise ValueError(
                    "Trajectory mask/video temporal stride mismatch: "
                    f"mask_expert.frame_stride={self.mask_expert.frame_stride}, "
                    f"video_frame_stride={self.video_frame_stride} "
                    "(global_sample_stride * action_video_freq_ratio)."
                )
            if self.mask_expert.future_len + 1 != self.num_video_frames:
                raise ValueError(
                    "Trajectory mask/video horizon mismatch: "
                    f"current+future masks={self.mask_expert.future_len + 1}, "
                    f"video_frames={self.num_video_frames}."
                )
            text_prompt = str(
                usr_cfg.get("grounding_text", usr_cfg.get("text_prompt", "bell."))
            )
            max_detections = int(
                usr_cfg.get("max_detections", usr_cfg.get("grounding_max_detections", 1))
            )
            if self.trajectory_mask_segmentation_mode == "gt_actor":
                self.segmenter = None
            elif self.trajectory_mask_segmentation_mode == "sam3_text":
                sam3_checkpoint = _resolve_optional_path(
                    usr_cfg.get("sam3_checkpoint_path"),
                    base=self.motionwam_root,
                )
                if sam3_checkpoint is None:
                    raise ValueError("`sam3_checkpoint_path` is required for sam3_text mode.")
                self.segmenter = OnlineSAM3Segmenter(
                    checkpoint_path=sam3_checkpoint,
                    text_prompt=text_prompt,
                    confidence_threshold=float(
                        usr_cfg.get(
                            "sam3_confidence_threshold",
                            usr_cfg.get("text_threshold", 0.25),
                        )
                    ),
                    max_detections=max_detections,
                    device=self.device,
                    fill_mask_holes=_parse_bool(
                        usr_cfg.get("sam3_fill_mask_holes"), default=False
                    ),
                    debug_dir=(
                        None
                        if eval_output_dir is None
                        or not _parse_bool(usr_cfg.get("sam3_debug_enabled"), default=False)
                        else eval_output_dir / "sam3_segmentation_debug"
                    ),
                    point_fallback_enabled=self.sam3_point_fallback_enabled,
                    point_fallback_max_age=self.sam3_point_fallback_max_age,
                )
            else:
                grounded_sam2_root = _resolve_path(
                    usr_cfg.get(
                        "grounded_sam2_root",
                        self.motionwam_root
                        / "third_party/trajectory_construction/Grounded-SAM-2",
                    ),
                    base=self.motionwam_root,
                )
                checkpoint_root = _resolve_path(
                    usr_cfg.get(
                        "grounded_sam2_checkpoint_root",
                        "checkpoints/Grounded-SAM-2",
                    ),
                    base=self.motionwam_root,
                )
                self.segmenter = OnlineGroundedSAM2Segmenter(
                    grounded_sam2_root=grounded_sam2_root,
                    checkpoint_root=checkpoint_root,
                    sam2_checkpoint=_resolve_optional_path(
                        usr_cfg.get("sam2_checkpoint"), base=self.motionwam_root
                    ),
                    sam2_model_cfg=str(
                        usr_cfg.get(
                            "sam2_model_cfg", "configs/sam2.1/sam2.1_hiera_l.yaml"
                        )
                    ),
                    grounding_dino_config=_resolve_optional_path(
                        usr_cfg.get("grounding_dino_config"),
                        base=self.motionwam_root,
                    ),
                    grounding_dino_checkpoint=_resolve_optional_path(
                        usr_cfg.get("grounding_dino_checkpoint"),
                        base=self.motionwam_root,
                    ),
                    text_encoder_path=_resolve_optional_path(
                        usr_cfg.get("text_encoder_path", usr_cfg.get("bert_base_uncased")),
                        base=self.motionwam_root,
                    ),
                    text_prompt=text_prompt,
                    box_threshold=float(
                        usr_cfg.get("box_threshold", usr_cfg.get("grounding_box_threshold", 0.35))
                    ),
                    text_threshold=float(
                        usr_cfg.get("text_threshold", usr_cfg.get("grounding_text_threshold", 0.25))
                    ),
                    max_detections=max_detections,
                    device=self.device,
                    enable_grounding=self.trajectory_mask_segmentation_mode
                    != "point_sam2",
                )

        self._timing = {
            "infer_s": 0.0,
            "segment_s": 0.0,
            "mask_expert_s": 0.0,
        }
        _debug_print(
            "engine ready | "
            f"root={self.motionwam_root} | config={config_path} | stats={dataset_stats_path} | "
            f"device={self.device} | dtype={self.model_dtype} | "
            f"horizon={self.action_horizon} | replan={self.replan_steps} | "
            f"action_mode={self.action_inference_mode} | action_type={self.action_type} | "
            f"video_frames={self.num_video_frames} | "
            f"video_frame_stride={self.video_frame_stride} | "
            f"infer_steps(video/action)={self.video_num_inference_steps}/{self.action_num_inference_steps} | "
            f"trajectory_control={self.trajectory_control_enabled} | "
            f"online_masks={self.use_online_masks} | grounding_text_source={self.grounding_text_source} | "
            f"trajectory_mask_conditioning={self.trajectory_mask_conditioning} | "
            f"segmentation_mode={self.trajectory_mask_segmentation_mode} | "
            f"mask_bootstrap={self.trajectory_mask_bootstrap_mode} | "
            f"target_hint={self.trajectory_mask_target_hint_enabled} | "
            f"target_hint_max_distance={self.trajectory_mask_target_hint_max_distance} | "
            f"model_prediction_video={self.model_prediction_video_enabled}"
        )

    def _resolve_grounding_text(self, obs: Optional[Dict[str, Any]] = None) -> Optional[str]:
        if self.segmenter is None:
            return None
        if self.grounding_text_source != "instruction":
            return self.segmenter.text_prompt
        instruction = str((obs or {}).get("task") or self.current_instruction or "")
        task_name = str((obs or {}).get("task_name") or self.current_task_name or "").strip().lower()
        if self.trajectory_mask_segmentation_mode == "sam3_text":
            sam3_prompt = _sam3_rectangular_grounding_prompt(instruction, task_name)
            if sam3_prompt is not None:
                return sam3_prompt
        prompt = _extract_grounding_prompt_from_instruction(instruction, task_name)
        if prompt is None:
            prompt = self.current_grounding_text or self.segmenter.text_prompt
        return prompt

    def _mask_expert_video_active(self) -> bool:
        return bool(
            self.trajectory_mask_expert_video_enabled
            and self.trajectory_mask_expert_video_dir is not None
            and self.use_online_masks
            and self.mask_expert is not None
            and self.action_inference_mode == "joint_control"
        )

    def _model_prediction_video_active(self) -> bool:
        return bool(
            self.model_prediction_video_enabled
            and self.model_prediction_video_dir is not None
            and self.action_inference_mode == "joint_control"
        )

    def _trajectory_control_alignment_video_active(self) -> bool:
        return bool(
            self._model_prediction_video_active()
            and self.trajectory_control_alignment_video_enabled
            and self.trajectory_control_alignment_video_dir is not None
            and self.use_online_masks
            and self.mask_expert is not None
        )

    def _start_model_prediction_video_episode_unlocked(
        self,
        episode_index: Optional[int],
    ) -> None:
        if episode_index is None:
            episode_index = self._prediction_video_next_episode_index
        episode_index = int(episode_index)
        self._prediction_video_next_episode_index = max(
            self._prediction_video_next_episode_index,
            episode_index + 1,
        )
        self._prediction_video_episode_index = episode_index
        self._prediction_video_replan_index = 0

    def _write_model_prediction_video_unlocked(
        self,
        frames: Any,
        *,
        current_step: Optional[int],
        trajectory_mask: Any = None,
    ) -> Dict[str, Any]:
        if not self._model_prediction_video_active() or not frames:
            return {"written": False, "frames": 0}
        if self._prediction_video_episode_index is None:
            self._start_model_prediction_video_episode_unlocked(None)

        assert self.model_prediction_video_dir is not None
        episode_idx = int(self._prediction_video_episode_index or 0)
        replan_idx = int(self._prediction_video_replan_index)
        self._prediction_video_replan_index += 1
        step_tag = "unknown" if current_step is None else f"{int(current_step):06d}"
        episode_dir = self.model_prediction_video_dir / f"episode_{episode_idx:06d}"
        video_path = episode_dir / f"step_{step_tag}_replan_{replan_idx:04d}.mp4"
        meta_path = video_path.with_suffix(".json")

        rgb_frames = [np.asarray(frame.convert("RGB"), dtype=np.uint8) for frame in frames]
        _write_rgb_video(
            rgb_frames,
            video_path,
            fps=self.model_prediction_video_fps,
        )
        metadata = {
            "episode_index": episode_idx,
            "replan_index": replan_idx,
            "step": None if current_step is None else int(current_step),
            "fps": float(self.model_prediction_video_fps),
            "frame_count": len(rgb_frames),
            "frame_stride": int(self.video_frame_stride),
            "relative_action_steps": [
                int(frame_index * self.video_frame_stride)
                for frame_index in range(len(rgb_frames))
            ],
            "video_path": str(video_path),
            "instruction": self.current_instruction,
        }
        result = {
            "written": True,
            "frames": len(rgb_frames),
            "video_path": str(video_path),
            "metadata_path": str(meta_path),
        }
        if self._trajectory_control_alignment_video_active():
            if trajectory_mask is None:
                raise ValueError(
                    "Trajectory control alignment video is enabled but infer_joint received no control mask."
                )
            assert self.trajectory_control_alignment_video_dir is not None
            alignment_episode_dir = (
                self.trajectory_control_alignment_video_dir
                / f"episode_{episode_idx:06d}"
            )
            alignment_video_path = alignment_episode_dir / video_path.name
            alignment_meta_path = alignment_video_path.with_suffix(".json")
            aligned_frames, frame_records = _make_trajectory_control_alignment_frames(
                rgb_frames,
                trajectory_mask,
                frame_stride=self.video_frame_stride,
            )
            _write_rgb_video(
                aligned_frames,
                alignment_video_path,
                fps=self.model_prediction_video_fps,
            )
            alignment_metadata = {
                "episode_index": episode_idx,
                "replan_index": replan_idx,
                "step": None if current_step is None else int(current_step),
                "fps": float(self.model_prediction_video_fps),
                "frame_count": len(aligned_frames),
                "frame_stride": int(self.video_frame_stride),
                "video_path": str(alignment_video_path),
                "model_prediction_video_path": str(video_path),
                "instruction": self.current_instruction,
                "panel_order": [
                    "predicted_video",
                    "trajectory_control_mask",
                    "trajectory_control_mask_overlay",
                ],
                "frames": frame_records,
            }
            alignment_meta_path.parent.mkdir(parents=True, exist_ok=True)
            with alignment_meta_path.open("w", encoding="utf-8") as handle:
                json.dump(alignment_metadata, handle, ensure_ascii=False, indent=2)
            result["trajectory_control_alignment"] = {
                "written": True,
                "frames": len(aligned_frames),
                "video_path": str(alignment_video_path),
                "metadata_path": str(alignment_meta_path),
            }
            metadata["trajectory_control_alignment_video_path"] = str(
                alignment_video_path
            )
            metadata["trajectory_control_alignment_metadata_path"] = str(
                alignment_meta_path
            )
            _debug_print(
                "trajectory control alignment video written | "
                f"episode={episode_idx} | replan={replan_idx} | step={current_step} | "
                f"frames={len(aligned_frames)} | path={alignment_video_path}"
            )
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with meta_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
        _debug_print(
            "model prediction video written | "
            f"episode={episode_idx} | replan={replan_idx} | step={current_step} | "
            f"frames={len(rgb_frames)} | path={video_path}"
        )
        return result

    def _start_mask_expert_video_episode_unlocked(self, episode_index: Optional[int]) -> None:
        if episode_index is None:
            episode_index = self._mask_viz_next_episode_index
        episode_index = int(episode_index)
        self._mask_viz_next_episode_index = max(self._mask_viz_next_episode_index, episode_index + 1)
        self._mask_viz_episode_index = episode_index
        self._mask_viz_frames = []
        self._mask_viz_records = []

    def _record_mask_expert_video_unlocked(
        self,
        *,
        current_step: Optional[int],
        history: np.ndarray,
        future: np.ndarray,
        mask_expert_s: float,
        observe_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self._mask_expert_video_active():
            return
        if self._mask_viz_episode_index is None:
            self._start_mask_expert_video_episode_unlocked(None)
        frame = _make_mask_expert_viz_frame(history, future)
        self._mask_viz_frames.append(frame)
        self._mask_viz_records.append(
            {
                "frame_index": len(self._mask_viz_records),
                "episode_index": self._mask_viz_episode_index,
                "step": None if current_step is None else int(current_step),
                "history_area": [float(_mask_area(mask)) for mask in history],
                "future_area": [float(_mask_area(mask)) for mask in future],
                "mask_expert_s": float(mask_expert_s),
                "grounding_text_source": self.grounding_text_source,
                "grounding_text": self.current_grounding_text,
                "instruction": self.current_instruction,
                "observe": _jsonable(observe_info or {}),
            }
        )

    def _finalize_mask_expert_video_unlocked(self, reason: str) -> Dict[str, Any]:
        if not self._mask_expert_video_active() or not self._mask_viz_frames:
            self._mask_viz_frames = []
            self._mask_viz_records = []
            return {"written": False, "frames": 0}
        assert self.trajectory_mask_expert_video_dir is not None
        episode_idx = int(self._mask_viz_episode_index or 0)
        video_path = self.trajectory_mask_expert_video_dir / f"episode_{episode_idx:06d}.mp4"
        meta_path = video_path.with_suffix(".json")
        _write_rgb_video(
            self._mask_viz_frames,
            video_path,
            fps=self.trajectory_mask_expert_video_fps,
        )
        metadata = {
            "episode_index": episode_idx,
            "reason": str(reason),
            "fps": float(self.trajectory_mask_expert_video_fps),
            "frame_count": len(self._mask_viz_frames),
            "video_path": str(video_path),
            "tile_layout": {
                "cols": 4,
                "history_border": "green",
                "future_border": "blue",
            },
            "records": self._mask_viz_records,
        }
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with meta_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
        result = {
            "written": True,
            "frames": len(self._mask_viz_frames),
            "video_path": str(video_path),
            "metadata_path": str(meta_path),
        }
        _debug_print(
            "trajectory mask expert video written | "
            f"episode={episode_idx} | frames={len(self._mask_viz_frames)} | path={video_path}"
        )
        self._mask_viz_frames = []
        self._mask_viz_records = []
        return result

    def finalize_episode(self) -> Dict[str, Any]:
        with self._lock:
            return self._finalize_mask_expert_video_unlocked(reason="finalize_episode")

    def reset(self, prompt: Optional[str] = None, episode_index: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            previous_video = self._finalize_mask_expert_video_unlocked(reason="reset")
            if self.segmenter is not None and hasattr(self.segmenter, "reset_episode"):
                self.segmenter.reset_episode()
            self.mask_records.clear()
            self._trajectory_mask_bootstrap_anchor_step = None
            self._timing = {"infer_s": 0.0, "segment_s": 0.0, "mask_expert_s": 0.0}
            self._start_mask_expert_video_episode_unlocked(episode_index)
            self._start_model_prediction_video_episode_unlocked(episode_index)
            self.current_instruction = str(prompt or "")
            if self.grounding_text_source == "instruction":
                self.current_grounding_text = _extract_grounding_prompt_from_instruction(
                    self.current_instruction,
                    self.current_task_name,
                )
            else:
                self.current_grounding_text = self.segmenter.text_prompt if self.segmenter is not None else None
            _debug_print(
                "episode reset | "
                f"grounding_text_source={self.grounding_text_source} | "
                f"grounding_text={self.current_grounding_text!r} | "
                f"instruction={self.current_instruction!r}"
            )
        return {
            "reset": True,
            "mask_history": 0,
            "episode_index": self._mask_viz_episode_index,
            "grounding_text_source": self.grounding_text_source,
            "grounding_text": self.current_grounding_text,
            "previous_mask_expert_video": previous_video,
        }

    def _normalize_state(self, state: np.ndarray) -> Any:
        torch = self.torch
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
        state_key = state_meta[0]["key"]
        state_tensor = torch.as_tensor(state, dtype=torch.float32)
        if state_tensor.ndim == 1:
            state_tensor = state_tensor.unsqueeze(0)
        elif state_tensor.ndim != 2:
            raise ValueError(f"Expected state [D] or [T,D], got {tuple(state_tensor.shape)}")
        state_batch = {"state": {state_key: state_tensor}}
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: Any) -> np.ndarray:
        torch = self.torch
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")
        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")
        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        action_np = denorm.numpy()
        if self.action_type == "ee":
            action_np = self._normalize_ee_action_chunk(action_np)
        return action_np

    @staticmethod
    def _normalize_ee_action_chunk(action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).copy()
        flat = action.reshape(-1, action.shape[-1])
        if flat.shape[-1] != 16:
            raise ValueError(f"Expected 16D ee action, got {action.shape}")
        for start in (3, 11):
            quat = flat[:, start:start + 4]
            norm = np.linalg.norm(quat, axis=1, keepdims=True)
            invalid = norm[:, 0] < 1e-8
            quat = quat / np.maximum(norm, 1e-8)
            if np.any(invalid):
                quat[invalid] = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            sign = np.where(quat[:, 0:1] < 0.0, -1.0, 1.0).astype(np.float32)
            flat[:, start:start + 4] = quat * sign
        return action

    def _build_robotwin_image_tensor(self, obs: Dict[str, Any]) -> Any:
        torch = self.torch
        head = _resize_rgb(obs["observation.images.cam_high"], (320, 256))
        left = _resize_rgb(obs["observation.images.cam_left_wrist"], (160, 128))
        right = _resize_rgb(obs["observation.images.cam_right_wrist"], (160, 128))
        bottom = np.concatenate([left, right], axis=1)
        image = np.concatenate([head, bottom], axis=0)
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )
        return image_tensor * (2.0 / 255.0) - 1.0

    def _fallback_current_mask(self, source: str) -> np.ndarray:
        if self.mask_expert is None:
            raise RuntimeError("Mask expert is unavailable.")
        if self.mask_missing_detection == "previous" and self.mask_records:
            return self.mask_records[-1].mask.copy()
        if self.mask_missing_detection in {"previous", "zero"}:
            return np.zeros(self.mask_expert.image_size, dtype=np.float32)
        raise NoDetectionsError(source)

    def _observe_mask_unlocked(self, obs: Dict[str, Any], step: Optional[int]) -> Dict[str, Any]:
        if not self.use_online_masks:
            return {"observed": False, "reason": "online_masks_disabled"}
        if self.mask_expert is None or (
            self.segmenter is None and self.trajectory_mask_segmentation_mode != "gt_actor"
        ):
            raise RuntimeError("Online trajectory mask components are not initialized.")
        if self.mask_records and step is not None and self.mask_records[-1].step == int(step):
            return {
                "observed": False,
                "reason": "duplicate_step",
                "step": int(step),
                "mask_history": len(self.mask_records),
            }

        image_rgb = np.asarray(obs["observation.images.cam_high"], dtype=np.uint8)
        source = self.trajectory_mask_segmentation_mode
        grounding_text = self._resolve_grounding_text(obs)
        target_center = None
        target_center_valid = False
        if self.trajectory_mask_target_hint_enabled and _parse_bool(
            obs.get("trajectory_mask_target_center_valid"),
            default=False,
        ):
            target_center, target_center_valid = _parse_target_center_norm(
                obs.get("trajectory_mask_target_center")
            )
        segment_t0 = time.perf_counter()
        try:
            if self.trajectory_mask_segmentation_mode == "gt_actor":
                raw_mask = np.asarray(obs.get("trajectory_mask_gt_actor"), dtype=np.float32)
                if raw_mask.ndim != 2 or raw_mask.shape != image_rgb.shape[:2]:
                    raise ValueError(
                        "gt_actor mode requires trajectory_mask_gt_actor [H,W] aligned "
                        f"with cam_high; mask={raw_mask.shape}, image={image_rgb.shape[:2]}."
                    )
                raw_mask = (raw_mask >= 0.5).astype(np.float32)
                metadata = obs.get("trajectory_mask_gt_actor_metadata", {})
                if not isinstance(metadata, dict):
                    metadata = {}
                segment_info = {
                    "prompt": None,
                    "area": _mask_area(raw_mask),
                    "selection_mode": "entity_id",
                    "candidate_count": 1 if raw_mask.any() else 0,
                    "target_center_valid": bool(target_center_valid),
                    "target_center_norm": (
                        None if target_center is None else target_center.tolist()
                    ),
                    "gt_actor_metadata": _jsonable(metadata),
                }
            elif self.trajectory_mask_segmentation_mode == "point_sam2":
                raw_mask, segment_info = self.segmenter.segment_from_point(
                    image_rgb,
                    target_center_norm=target_center,
                    text_prompt=grounding_text,
                )
            else:
                use_target_distance = self.trajectory_mask_segmentation_mode in {
                    "grounded_sam2_point_fallback",
                    "sam3_text",
                }
                segment_kwargs: Dict[str, Any] = {}
                if self.trajectory_mask_segmentation_mode == "sam3_text":
                    segment_kwargs["fallback_prompts"] = _sam3_fallback_prompts(
                        str(obs.get("task_name") or self.current_task_name or ""),
                        image_rgb,
                        target_center if target_center_valid else None,
                        str(obs.get("task") or self.current_instruction or ""),
                    )
                raw_mask, segment_info = self.segmenter.segment(
                    image_rgb,
                    text_prompt=grounding_text,
                    target_center_norm=target_center if target_center_valid else None,
                    target_center_max_distance=(
                        self.trajectory_mask_target_hint_max_distance
                        if use_target_distance and target_center_valid
                        else None
                    ),
                    **segment_kwargs,
                )
        except NoDetectionsError as err:
            raw_mask = self._fallback_current_mask(str(err))
            segment_info = {
                "error": str(err),
                "area": _mask_area(raw_mask),
                "prompt": grounding_text,
                "target_center_hint_enabled": self.trajectory_mask_target_hint_enabled,
                "target_center_valid": bool(target_center_valid),
                "target_center_norm": None if target_center is None else target_center.tolist(),
            }
            source = f"fallback_{self.mask_missing_detection}"
        else:
            source = str(segment_info.get("mask_source", source))
        segment_s = time.perf_counter() - segment_t0
        self._timing["segment_s"] += segment_s

        if raw_mask.shape != self.mask_expert.image_size:
            mask = _resize_mask(raw_mask, self.mask_expert.image_size)
        else:
            mask = (np.asarray(raw_mask, dtype=np.float32) >= 0.5).astype(np.float32)
        record = MaskRecord(step=None if step is None else int(step), mask=mask, source=source)
        self.mask_records.append(record)
        return {
            "observed": True,
            "step": record.step,
            "source": source,
            "segmentation_mode": self.trajectory_mask_segmentation_mode,
            "grounding_text_source": self.grounding_text_source,
            "grounding_text": segment_info.get("prompt", grounding_text),
            "instruction": str(obs.get("task", "")),
            "target_hint_enabled": bool(self.trajectory_mask_target_hint_enabled),
            "target_center_valid": bool(segment_info.get("target_center_valid", target_center_valid)),
            "target_center_norm": _jsonable(segment_info.get("target_center_norm")),
            "target_center_source": str(obs.get("trajectory_mask_target_center_source", "")),
            "candidate_count": int(segment_info.get("candidate_count", 0)),
            "selection_mode": str(segment_info.get("selection_mode", "")),
            "selected_index": segment_info.get("selected_index"),
            "selected_candidate_distance": segment_info.get("selected_candidate_distance"),
            "segment_info": _jsonable(segment_info),
            "raw_area": float(segment_info.get("area", _mask_area(raw_mask))),
            "mask_area": _mask_area(mask),
            "mask_history": len(self.mask_records),
            "segment_s": float(segment_s),
        }

    def observe_mask(self, obs: Dict[str, Any], step: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            return self._observe_mask_unlocked(obs, step)

    def _select_history_masks_unlocked(self, current_step: Optional[int]) -> np.ndarray:
        if self.mask_expert is None:
            raise RuntimeError("Mask expert is unavailable.")
        records = list(self.mask_records)
        h, w = self.mask_expert.image_size
        if not records:
            return np.zeros((self.mask_expert.history_len, h, w), dtype=np.float32)

        if current_step is None or any(record.step is None for record in records):
            selected = records[-self.mask_expert.history_len :]
            if len(selected) < self.mask_expert.history_len:
                selected = [selected[0]] * (self.mask_expert.history_len - len(selected)) + selected
            return np.stack([record.mask for record in selected], axis=0).astype(np.float32)

        selected_records: list[MaskRecord] = []
        for i in range(self.mask_expert.history_len):
            offset = -(self.mask_expert.history_len - 1 - i) * self.mask_expert.frame_stride
            target_step = int(current_step) + int(offset)
            candidates = [record for record in records if record.step is not None and record.step <= target_step]
            if candidates:
                selected_records.append(candidates[-1])
            else:
                selected_records.append(records[0])
        return np.stack([record.mask for record in selected_records], axis=0).astype(np.float32)

    def _has_complete_mask_history_unlocked(self, current_step: Optional[int]) -> bool:
        if self.mask_expert is None or current_step is None:
            return False
        valid_steps = {
            int(record.step)
            for record in self.mask_records
            if record.step is not None and not record.source.startswith("fallback_")
        }
        required_steps = {
            int(current_step) - offset * self.mask_expert.frame_stride
            for offset in range(self.mask_expert.history_len)
        }
        return required_steps.issubset(valid_steps)

    def _predict_linear_mask_future_unlocked(
        self,
        current_step: Optional[int],
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        if self.mask_expert is None or current_step is None:
            raise RuntimeError("Linear mask bootstrap requires a numeric current step.")
        usable: list[tuple[int, np.ndarray, np.ndarray]] = []
        for record in self.mask_records:
            if record.step is None or record.source.startswith("fallback_"):
                continue
            center, valid = _mask_centroid_pixels(record.mask)
            if valid:
                usable.append((int(record.step), center, record.mask))
        if len(usable) < 2:
            raise RuntimeError(
                "Linear mask bootstrap requires at least two real mask observations."
            )

        latest_by_step: Dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for step, center, mask in usable:
            latest_by_step[step] = (center, mask)
        recent_steps = sorted(latest_by_step)[-max(self.mask_expert.history_len, 2) :]
        if len(recent_steps) < 2 or recent_steps[-1] <= recent_steps[0]:
            raise RuntimeError("Linear mask bootstrap observations must have distinct steps.")
        times = np.asarray(recent_steps, dtype=np.float32)
        centers = np.stack([latest_by_step[step][0] for step in recent_steps], axis=0)
        centered_times = times - times.mean()
        denominator = float(np.square(centered_times).sum())
        velocity = (
            (centered_times[:, None] * (centers - centers.mean(axis=0))).sum(axis=0)
            / max(denominator, 1e-6)
        ).astype(np.float32)
        initial_velocity_scale = 1.0
        if len(recent_steps) == 2:
            initial_velocity_scale = self.trajectory_mask_bootstrap_initial_velocity_scale
            velocity *= initial_velocity_scale
        speed = float(np.linalg.norm(velocity))
        if speed > self.trajectory_mask_bootstrap_max_speed:
            velocity *= self.trajectory_mask_bootstrap_max_speed / max(speed, 1e-6)
            speed = self.trajectory_mask_bootstrap_max_speed

        current_mask = latest_by_step[recent_steps[-1]][1]
        future = np.stack(
            [
                _translate_binary_mask(
                    current_mask,
                    velocity * float((index + 1) * self.mask_expert.frame_stride),
                )
                for index in range(self.mask_expert.future_len)
            ],
            axis=0,
        ).astype(np.float32)
        return future, {
            "bootstrap_observation_steps": recent_steps,
            "bootstrap_velocity_xy_px_per_step": velocity.astype(float).tolist(),
            "bootstrap_speed_px_per_step": speed,
            "bootstrap_initial_velocity_scale": initial_velocity_scale,
        }

    def _build_trajectory_mask_unlocked(
        self,
        current_step: Optional[int],
        observe_info: Optional[Dict[str, Any]] = None,
    ) -> tuple[Any, Dict[str, Any]]:
        if self.mask_expert is None:
            raise RuntimeError("Mask expert is unavailable.")
        torch = self.torch
        history = self._select_history_masks_unlocked(current_step)
        mask_t0 = time.perf_counter()
        history_complete = self._has_complete_mask_history_unlocked(current_step)
        bootstrap_info: Dict[str, Any] = {}
        if self.trajectory_mask_bootstrap_mode == "linear_velocity" and not history_complete:
            future, bootstrap_info = self._predict_linear_mask_future_unlocked(current_step)
            trajectory_source = "linear_velocity"
            if self._trajectory_mask_bootstrap_anchor_step is None:
                self._trajectory_mask_bootstrap_anchor_step = int(current_step)
        else:
            future = self.mask_expert.predict(history, threshold=self.trajectory_mask_threshold)
            trajectory_source = "mask_expert"
        mask_expert_s = time.perf_counter() - mask_t0
        self._timing["mask_expert_s"] += mask_expert_s
        self._record_mask_expert_video_unlocked(
            current_step=current_step,
            history=history,
            future=future,
            mask_expert_s=mask_expert_s,
            observe_info=observe_info,
        )

        sequence = np.concatenate([history[-1: ], future], axis=0)
        if sequence.shape[0] < self.num_video_frames:
            pad = np.repeat(sequence[-1: ], self.num_video_frames - sequence.shape[0], axis=0)
            sequence = np.concatenate([sequence, pad], axis=0)
        sequence = sequence[: self.num_video_frames]

        predicted_sequence = sequence
        if self.trajectory_mask_conditioning == "static":
            sequence = np.repeat(history[-1: ], self.num_video_frames, axis=0)
            conditioning_sequence_source = "current_observation_repeated"
        elif self.trajectory_mask_conditioning == "zero":
            sequence = np.zeros_like(sequence)
            conditioning_sequence_source = "all_zero"
        else:
            conditioning_sequence_source = "predicted"

        top_masks = [_resize_mask(mask, (256, 320)) for mask in sequence]
        bottom = np.zeros((128, 320), dtype=np.float32)
        full = np.stack([np.concatenate([top, bottom], axis=0) for top in top_masks], axis=0)
        trajectory_mask = torch.from_numpy(full).unsqueeze(0).unsqueeze(0).to(
            device=self.model.device,
            dtype=torch.float32,
        )
        predicted_top_masks = [_resize_mask(mask, (256, 320)) for mask in predicted_sequence]
        predicted_full = [np.concatenate([top, bottom], axis=0) for top in predicted_top_masks]
        pre_conditioning_control_area = [float(_mask_area(mask)) for mask in predicted_full]
        control_area = [float(_mask_area(mask)) for mask in full]
        recommended_exec_steps = self.replan_steps
        bootstrap_switch_step = None
        if trajectory_source == "linear_velocity":
            assert self._trajectory_mask_bootstrap_anchor_step is not None
            bootstrap_switch_step = (
                self._trajectory_mask_bootstrap_anchor_step
                + (self.mask_expert.history_len - 1) * self.mask_expert.frame_stride
            )
            recommended_exec_steps = max(
                1,
                min(self.replan_steps, bootstrap_switch_step - int(current_step)),
            )
        return trajectory_mask, {
            "trajectory_source": trajectory_source,
            "history_complete": history_complete,
            "history_area": [float(_mask_area(mask)) for mask in history],
            "future_area": [float(_mask_area(mask)) for mask in future],
            "trajectory_mask_conditioning": self.trajectory_mask_conditioning,
            "conditioning_sequence_source": conditioning_sequence_source,
            "pre_conditioning_control_area": pre_conditioning_control_area,
            "control_area": control_area,
            "mask_expert_s": float(mask_expert_s),
            "mask_history": len(self.mask_records),
            "bootstrap_anchor_step": self._trajectory_mask_bootstrap_anchor_step,
            "bootstrap_switch_step": bootstrap_switch_step,
            "recommended_exec_steps": int(recommended_exec_steps),
            **bootstrap_info,
        }

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            return self._infer_unlocked(obs)

    def _infer_unlocked(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        torch = self.torch
        image_tensor = self._build_robotwin_image_tensor(obs)
        state_vector = np.asarray(obs["observation.state"], dtype=np.float32)
        proprio = self._normalize_state(state_vector)
        instruction = str(obs.get("task", ""))
        prompt = self.DEFAULT_PROMPT.format(task=instruction)
        current_step = obs.get("trajectory_mask_step", obs.get("step"))
        current_step = None if _is_none_like(current_step) else int(current_step)

        trajectory_mask = None
        mask_debug: Dict[str, Any] = {}
        if self.use_online_masks:
            observed = self._observe_mask_unlocked(obs, current_step)
            if self.action_inference_mode == "joint_control":
                trajectory_mask, mask_debug = self._build_trajectory_mask_unlocked(
                    current_step,
                    observe_info=observed,
                )
            else:
                mask_debug = {
                    "mode": "observe_only",
                    "mask_history": len(self.mask_records),
                }
            mask_debug["observe"] = observed

        trajectory_control_gate = None
        gate_debug = obs.get("trajectory_control_gate_metadata", {})
        if not isinstance(gate_debug, dict):
            gate_debug = {}
        window_gate = obs.get("trajectory_control_window_gate")
        if not _is_none_like(window_gate):
            video_frame_gate = _all_or_none_video_frame_gate(
                window_gate,
                self.num_video_frames,
            )
            window_gate = float(video_frame_gate[0])
            if trajectory_mask is None:
                raise ValueError(
                    "trajectory_control_window_gate requires an online trajectory mask."
                )
            trajectory_control_gate = torch.from_numpy(video_frame_gate).to(
                device=self.model.device,
                dtype=torch.float32,
            )
            gate_debug = {
                **gate_debug,
                "window_control_enabled": bool(window_gate),
                "video_frame_gate": video_frame_gate.tolist(),
            }

        infer_t0 = time.perf_counter()
        decode_prediction_video = self._model_prediction_video_active()
        with torch.no_grad():
            if self.action_inference_mode == "fastwam_cache":
                infer_kwargs = {
                    "prompt": prompt,
                    "input_image": image_tensor,
                    "action_horizon": self.action_horizon,
                    "proprio": proprio,
                    "negative_prompt": self.negative_prompt,
                    "text_cfg_scale": self.text_cfg_scale,
                    "num_inference_steps": self.action_num_inference_steps,
                    "sigma_shift": self.sigma_shift,
                    "seed": self.seed,
                    "rand_device": self.rand_device,
                    "tiled": self.tiled,
                }
                if "num_video_frames" in inspect.signature(self.model.infer_action).parameters:
                    infer_kwargs["num_video_frames"] = int(self.num_video_frames)
                pred = self.model.infer_action(**infer_kwargs)
            else:
                pred = self.model.infer_joint(
                    prompt=prompt,
                    input_image=image_tensor,
                    num_video_frames=self.num_video_frames,
                    action_horizon=self.action_horizon,
                    action=None,
                    proprio=proprio,
                    negative_prompt=self.negative_prompt,
                    text_cfg_scale=self.text_cfg_scale,
                    num_inference_steps=self.num_inference_steps,
                    video_num_inference_steps=self.video_num_inference_steps,
                    action_num_inference_steps=self.action_num_inference_steps,
                    sigma_shift=self.sigma_shift,
                    seed=self.seed,
                    rand_device=self.rand_device,
                    tiled=self.tiled,
                    test_action_with_infer_action=False,
                    trajectory_mask=trajectory_mask,
                    trajectory_control_gate=trajectory_control_gate,
                    decode_video=decode_prediction_video,
                )
        infer_s = time.perf_counter() - infer_t0
        self._timing["infer_s"] += infer_s

        prediction_video_debug = self._write_model_prediction_video_unlocked(
            pred.get("video"),
            current_step=current_step,
            trajectory_mask=trajectory_mask,
        )

        action_norm = pred["action"]
        action_full = self._denormalize_action(action_norm)[0]
        recommended_exec_steps = int(mask_debug.get("recommended_exec_steps", self.replan_steps))
        n_exec = min(self.replan_steps, recommended_exec_steps, action_full.shape[0])
        action_output_diagnostic = None
        if self.action_output_diagnostic_enabled:
            action_norm_np = (
                action_norm.detach()
                .to(dtype=torch.float32, device="cpu")
                .numpy()
            )
            if action_norm_np.ndim == 3:
                action_norm_np = action_norm_np[0]
            action_output_diagnostic = _build_action_output_diagnostic(
                action_norm=action_norm_np,
                action_full=action_full,
                state_vector=state_vector,
                action_type=self.action_type,
                n_exec=n_exec,
            )
            _debug_print(
                "action output diagnostic | "
                f"norm=[{action_output_diagnostic['normalized_min']:.4f}, "
                f"{action_output_diagnostic['normalized_max']:.4f}] | "
                f"denorm=[{action_output_diagnostic['denormalized_min']:.4f}, "
                f"{action_output_diagnostic['denormalized_max']:.4f}] | "
                f"max_target_current_delta="
                f"{action_output_diagnostic.get('max_abs_target_current_delta', float('nan')):.4f}"
            )
        return {
            "action": np.asarray(action_full[:n_exec], dtype=np.float32),
            "action_output_diagnostic": action_output_diagnostic,
            "trajectory_mask_debug": mask_debug,
            "trajectory_control_gate_debug": gate_debug,
            "model_prediction_video": prediction_video_debug,
            "server_timing": {
                "action_inference_mode": self.action_inference_mode,
                "video_num_inference_steps": self.video_num_inference_steps,
                "action_num_inference_steps": self.action_num_inference_steps,
                "infer_s": float(infer_s),
                "total_infer_s": float(self._timing["infer_s"]),
                "total_segment_s": float(self._timing["segment_s"]),
                "total_mask_expert_s": float(self._timing["mask_expert_s"]),
            },
        }


class MotionWAMServer:
    def __init__(self, engine: MotionWAMInferenceEngine, host: str, port: int) -> None:
        self.engine = engine
        self.host = str(host)
        self.port = int(port)
        self.running = False
        self._sock: Optional[socket.socket] = None
        self._packer = _make_packer()
        self._metadata = {
            "policy": "MotionWAM",
            "action_dim": self.engine.action_dim,
            "action_type": self.engine.action_type,
            "replan_steps": self.engine.replan_steps,
            "action_horizon": self.engine.action_horizon,
            "num_video_frames": self.engine.num_video_frames,
            "action_inference_mode": self.engine.action_inference_mode,
            "video_num_inference_steps": self.engine.video_num_inference_steps,
            "action_num_inference_steps": self.engine.action_num_inference_steps,
            "trajectory_control_enabled": self.engine.trajectory_control_enabled,
            "trajectory_control_use_online_masks": self.engine.use_online_masks,
            "dataset_stats_path": str(self.engine.dataset_stats_path),
        }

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

    def _send(self, sock: socket.socket, payload: Dict[str, Any]) -> None:
        body = self._packer.pack(payload)
        sock.sendall(struct.pack(">I", len(body)))
        sock.sendall(body)

    def start(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(8)
        self.running = True
        _debug_print(f"listening on {self.host}:{self.port}")
        try:
            while self.running:
                client, addr = self._sock.accept()
                _debug_print(f"client connected: {addr}")
                thread = threading.Thread(target=self._handle_client, args=(client,), daemon=True)
                thread.start()
        finally:
            self.stop()

    def stop(self) -> None:
        self.running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _handle_client(self, sock: socket.socket) -> None:
        with sock:
            while self.running:
                try:
                    header = sock.recv(4)
                    if not header:
                        return
                    if len(header) < 4:
                        header += self._recv_exact(sock, 4 - len(header))
                    message_size = struct.unpack(">I", header)[0]
                    request = _unpackb(self._recv_exact(sock, message_size))
                    response = self._handle_request(request)
                except Exception as exc:
                    response = {
                        "ok": False,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                try:
                    self._send(sock, response)
                except OSError:
                    return

    def _handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        cmd = request.get("cmd")
        if cmd == "health":
            return {"ok": True, "metadata": self._metadata}
        if cmd == "reset":
            return {
                "ok": True,
                "result": self.engine.reset(
                    prompt=request.get("prompt"),
                    episode_index=request.get("episode_index"),
                ),
            }
        if cmd == "finalize_episode":
            return {"ok": True, "result": self.engine.finalize_episode()}
        if cmd == "observe_mask":
            result = self.engine.observe_mask(request["obs"], step=request.get("step"))
            return {"ok": True, "result": result}
        if cmd == "infer":
            ret = self.engine.infer(request["obs"])
            return {"ok": True, **ret}
        raise ValueError(f"Unsupported command: {cmd!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    cfg = _apply_cli_overrides(_load_yaml(config_path), args.overrides)
    if args.host is not None:
        cfg["fastwam_server_host"] = args.host
    if args.port is not None:
        cfg["fastwam_port"] = args.port

    host = str(cfg.get("fastwam_server_host") or cfg.get("fastwam_host") or "127.0.0.1")
    port = int(cfg.get("fastwam_port", 29057))
    engine = MotionWAMInferenceEngine(cfg)
    server = MotionWAMServer(engine=engine, host=host, port=port)
    try:
        server.start()
    except KeyboardInterrupt:
        _debug_print("received KeyboardInterrupt; stopping")
    finally:
        server.stop()


if __name__ == "__main__":
    main()
