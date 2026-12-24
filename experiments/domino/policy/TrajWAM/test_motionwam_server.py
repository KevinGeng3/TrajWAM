import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from policy.TrajWAM.deploy_policy import _binary_actor_mask
from policy.TrajWAM.motionwam_server import (
    _TASK_FIXED_GROUNDING_PROMPTS,
    _TASK_TARGET_SPECS,
    _build_action_output_diagnostic,
    _extract_grounding_prompt_from_instruction,
    _extract_known_task_target_description,
    _load_run_config,
    _make_trajectory_control_alignment_frames,
    _normalize_prompt,
    _mask_point_distance_norm,
    _mask_point_prompt_norm,
    _mask_point_prompt_grid_norm,
    _sam3_color_name_at_point,
    _sam3_fallback_prompts,
    _sam3_rectangular_target_color_from_instruction,
    _sam3_rectangular_grounding_prompt,
    _task_target_descriptions,
    _trajectory_control_mask_frames,
    _all_or_none_video_frame_gate,
)


class RunConfigTest(unittest.TestCase):
    def test_legacy_targets_only(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            path.write_text(
                "model:\n  _target_: fastwam.runtime.create_fastwam\n"
                "transforms:\n  - _target_: fastwam.datasets.lerobot.transforms.image.ToTensor\n"
                "  - _target_: torchvision.transforms.Resize\n"
                "checkpoint: fastwam.model.pt\ncopy: ${checkpoint}\n"
            )
            config = _load_run_config(path)
        self.assertEqual(config.model._target_, "trajwam.runtime.create_fastwam")
        self.assertEqual(config.transforms[0]._target_, "trajwam.datasets.lerobot.transforms.image.ToTensor")
        self.assertEqual(config.transforms[1]._target_, "torchvision.transforms.Resize")
        self.assertEqual(config["copy"], "fastwam.model.pt")


class GTActorMaskTest(unittest.TestCase):
    def test_extracts_actor_channel_without_uint8_aliasing(self):
        segmentation = np.zeros((3, 4, 4), dtype=np.uint32)
        segmentation[..., 1] = 7
        segmentation[1:, 2:, 1] = 263

        mask = _binary_actor_mask(segmentation, 263, (3, 4))

        expected = np.zeros((3, 4), dtype=np.float32)
        expected[1:, 2:] = 1
        np.testing.assert_array_equal(mask, expected)

    def test_rejects_segmentation_rgb_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            _binary_actor_mask(np.zeros((2, 4, 4), dtype=np.uint32), 3, (3, 4))


class AllOrNoneTrajectoryControlGateTest(unittest.TestCase):
    def test_expands_scalar_to_full_video_window(self):
        np.testing.assert_array_equal(
            _all_or_none_video_frame_gate(1, 9),
            np.ones((9,), dtype=np.float32),
        )
        np.testing.assert_array_equal(
            _all_or_none_video_frame_gate(0, 9),
            np.zeros((9,), dtype=np.float32),
        )

    def test_rejects_partial_gate(self):
        with self.assertRaisesRegex(ValueError, "exactly 0 or 1"):
            _all_or_none_video_frame_gate(0.5, 9)


class MaskPointDistanceTest(unittest.TestCase):
    def test_point_inside_elongated_mask_has_zero_distance(self):
        mask = np.zeros((101, 101), dtype=bool)
        mask[45:56, 10:91] = True

        self.assertEqual(
            _mask_point_distance_norm(mask, np.asarray([0.85, 0.5], dtype=np.float32)),
            0.0,
        )

    def test_point_outside_mask_uses_nearest_mask_pixel(self):
        mask = np.zeros((101, 101), dtype=bool)
        mask[40:61, 40:61] = True

        self.assertAlmostEqual(
            _mask_point_distance_norm(mask, np.asarray([0.8, 0.5], dtype=np.float32)),
            0.2,
            places=6,
        )


class SAM3FallbackPromptTest(unittest.TestCase):
    def test_color_prompt_uses_target_pixel_patch(self):
        image = np.full((20, 30, 3), 255, dtype=np.uint8)
        image[8:13, 13:18] = np.asarray([250, 5, 5], dtype=np.uint8)
        point = np.asarray([15 / 29, 10 / 19], dtype=np.float32)

        self.assertEqual(_sam3_color_name_at_point(image, point), "red")
        prompts = _sam3_fallback_prompts("place_shoe", image, point)
        self.assertIn("red rectangle.", prompts)
        self.assertEqual(prompts[-1], "object.")

    def test_task_fallbacks_work_without_target_hint(self):
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        prompts = _sam3_fallback_prompts("move_can_pot", image, None)
        self.assertIn("metal can.", prompts)
        self.assertIn("cylindrical container.", prompts)
        self.assertIn("object.", prompts)

    def test_rectangular_pad_tasks_use_shape_fallback_without_hint(self):
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        prompts = _sam3_fallback_prompts("move_pillbottle_pad", image, None)
        self.assertIn("square object.", prompts)
        self.assertIn("rectangular object.", prompts)

    def test_instruction_color_disambiguates_rectangular_target(self):
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        instruction = "Take hold of the dark gray mouse and place it on the Gray mat."

        self.assertEqual(
            _sam3_rectangular_target_color_from_instruction(instruction),
            "gray",
        )
        self.assertEqual(
            _sam3_rectangular_target_color_from_instruction("drop it onto the Cyan mat"),
            "cyan",
        )
        prompts = _sam3_fallback_prompts(
            "place_mouse_pad",
            image,
            None,
            instruction,
        )
        self.assertIn("gray mat.", prompts)
        self.assertIn("gray square.", prompts)

    def test_sam3_rectangular_grounding_prompt_prefers_direct_shape(self):
        self.assertEqual(
            _sam3_rectangular_grounding_prompt(
                "place it on the Cyan mat",
                "place_mouse_pad",
            ),
            "cyan rectangle.",
        )
        self.assertEqual(
            _sam3_rectangular_grounding_prompt(
                "set the bottle on the pad",
                "move_pillbottle_pad",
            ),
            "square object.",
        )

    def test_phone_stand_and_stamp_use_instruction_color(self):
        self.assertEqual(
            _sam3_rectangular_grounding_prompt(
                "Move the black phone onto the dark green holder.",
                "place_phone_stand",
            ),
            "green phone stand.",
        )
        self.assertEqual(
            _sam3_rectangular_grounding_prompt(
                "Pick the red seal and stamp it.",
                "stamp_seal",
            ),
            "red stamp.",
        )

    def test_color_fallbacks_are_added_only_with_target_hint(self):
        image = np.full((20, 30, 3), 255, dtype=np.uint8)
        image[8:13, 13:18] = np.asarray([250, 5, 5], dtype=np.uint8)
        no_hint = _sam3_fallback_prompts("place_shoe", image, None)
        with_hint = _sam3_fallback_prompts(
            "place_shoe",
            image,
            np.asarray([15 / 29, 10 / 19], dtype=np.float32),
        )
        self.assertNotIn("red rectangle.", no_hint)
        self.assertIn("red rectangle.", with_hint)


class SAM3PointPromptTest(unittest.TestCase):
    def test_point_prompt_is_foreground_pixel_near_centroid(self):
        mask = np.zeros((101, 101), dtype=bool)
        mask[40:61, 10:91] = True

        point, valid = _mask_point_prompt_norm(mask)

        self.assertTrue(valid)
        self.assertTrue(mask[int(round(point[1] * 100)), int(round(point[0] * 100))])
        self.assertLess(abs(point[0] - 0.5), 0.01)
        self.assertLess(abs(point[1] - 0.5), 0.01)

    def test_empty_mask_is_invalid(self):
        point, valid = _mask_point_prompt_norm(np.zeros((20, 30), dtype=bool))

        self.assertFalse(valid)
        np.testing.assert_array_equal(point, np.zeros(2, dtype=np.float32))

    def test_point_grid_covers_mask_quadrants(self):
        mask = np.zeros((101, 101), dtype=bool)
        mask[20:81, 10:91] = True

        points, valid = _mask_point_prompt_grid_norm(mask)

        self.assertTrue(valid)
        self.assertGreaterEqual(len(points), 3)
        self.assertLessEqual(len(points), 5)
        for x, y in points:
            self.assertTrue(mask[int(round(y * 100)), int(round(x * 100))])
        self.assertLess(min(x for x, _ in points), 0.25)
        self.assertGreater(max(x for x, _ in points), 0.65)


class ActionOutputDiagnosticTest(unittest.TestCase):
    def test_records_executed_qpos_chunk_and_both_delta_definitions(self):
        current = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        actions = np.array(
            [
                [1.5, 1.0, 3.0],
                [2.0, 4.0, 2.0],
                [99.0, 99.0, 99.0],
            ],
            dtype=np.float32,
        )
        diagnostic = _build_action_output_diagnostic(
            action_norm=actions / 10,
            action_full=actions,
            state_vector=current,
            action_type="qpos",
            n_exec=2,
        )

        np.testing.assert_allclose(diagnostic["executed_action_chunk"], actions[:2])
        np.testing.assert_allclose(
            diagnostic["target_current_delta"],
            [[0.5, -1.0, 0.0], [1.0, 2.0, -1.0]],
        )
        np.testing.assert_allclose(
            diagnostic["inter_action_delta"],
            [[0.5, -1.0, 0.0], [0.5, 3.0, -1.0]],
        )
        self.assertEqual(diagnostic["max_abs_target_current_delta_index"], [1, 1])
        self.assertEqual(diagnostic["max_abs_inter_action_delta_index"], [1, 1])
        self.assertEqual(diagnostic["max_abs_inter_action_delta"], 3.0)


class TrajectoryControlAlignmentVizTest(unittest.TestCase):
    def test_aligns_nine_bfloat16_control_frames_at_stride_four(self):
        import torch

        height, width = 4, 6
        predicted = [
            np.full((height, width, 3), frame_index, dtype=np.uint8)
            for frame_index in range(9)
        ]
        control = torch.zeros(
            (1, 1, 9, height, width),
            dtype=torch.bfloat16,
        )
        active_pixels = []
        for frame_index in range(9):
            y = frame_index % height
            x = (frame_index * 2) % width
            control[0, 0, frame_index, y, x] = 1
            active_pixels.append((y, x))

        masks = _trajectory_control_mask_frames(control)
        aligned, records = _make_trajectory_control_alignment_frames(
            predicted,
            control,
            frame_stride=4,
        )

        self.assertEqual(masks.dtype, np.float32)
        self.assertEqual(len(aligned), 9)
        self.assertEqual(
            [record["relative_action_step"] for record in records],
            [0, 4, 8, 12, 16, 20, 24, 28, 32],
        )
        self.assertEqual(
            [record["source"] for record in records],
            ["current"] + ["future"] * 8,
        )
        for frame_index, (frame, (y, x)) in enumerate(zip(aligned, active_pixels)):
            self.assertEqual(frame.shape, (height + 32, width * 3, 3))
            np.testing.assert_array_equal(
                frame[32:, :width],
                predicted[frame_index],
            )
            mask_panel = frame[32:, width : width * 2]
            np.testing.assert_array_equal(mask_panel[y, x], [255, 255, 255])
            self.assertEqual(int(mask_panel.sum()), 255 * 3)
            self.assertAlmostEqual(records[frame_index]["mask_area"], 1 / 24)

    def test_rejects_temporal_mismatch(self):
        predicted = [np.zeros((4, 6, 3), dtype=np.uint8) for _ in range(8)]
        control = np.zeros((1, 1, 9, 4, 6), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "frame mismatch"):
            _make_trajectory_control_alignment_frames(
                predicted,
                control,
                frame_stride=4,
            )

    def test_rejects_spatial_mismatch(self):
        predicted = [np.zeros((4, 6, 3), dtype=np.uint8) for _ in range(9)]
        control = np.zeros((1, 1, 9, 5, 6), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "spatial mismatch"):
            _make_trajectory_control_alignment_frames(
                predicted,
                control,
                frame_stride=4,
            )


class PlaceA2BGroundingPromptTest(unittest.TestCase):
    def test_regressions(self):
        cases = [
            (
                "place_a2b_left",
                "Position the rectangular playingcards case with patterns on the left of the compact tea box",
                "rectangular playingcards case with patterns.",
            ),
            (
                "place_a2b_left",
                "Set the stapler with silver metal top on the left side of the woodenblock with circular sides.",
                "stapler with silver metal top.",
            ),
            (
                "place_a2b_left",
                "Set the red, blue, green, yellow rubikscube down to the left of the beige box",
                "red, blue, green, yellow rubikscube.",
            ),
            (
                "place_a2b_left",
                "Adjust the rectangular coffee-box with smooth texture to rest on the soap bar's left",
                "rectangular coffee-box with smooth texture.",
            ),
            (
                "place_a2b_left",
                "Shift the small square rubikscube and position it left of the bell shaped like a dome.",
                "small square rubikscube.",
            ),
            (
                "place_a2b_left",
                "Place the dark mouse with logo on top carefully to the rectangular soap's left",
                "dark mouse with logo on top.",
            ),
            (
                "place_a2b_left",
                "Place the plastic stapler with metal on base carefully to the woodenblock's left",
                "plastic stapler with metal on base.",
            ),
            (
                "place_a2b_left",
                "Place the oval-shaped mouse carefully to the phone with camera lens at back's left",
                "oval-shaped mouse.",
            ),
            (
                "place_a2b_right",
                "Ensure the black stapler with curved top is placed on the right of the woodenblock.",
                "black stapler with curved top.",
            ),
            (
                "place_a2b_right",
                "Bring the bell to the right position of the phone.",
                "bell.",
            ),
            (
                "place_a2b_right",
                "Move the wireless mouse with left and right buttons to the phone's right.",
                "wireless mouse with left and right buttons.",
            ),
            (
                "place_a2b_right",
                "Place the gold text on playing cards box on the coffee box's right side.",
                "gold text on playing cards box.",
            ),
            (
                "place_a2b_right",
                "Set the phone with camera lens at back carefully on the mouse's right side.",
                "phone with camera lens at back.",
            ),
            (
                "place_a2b_right",
                "Move the small black box with cards to the box with coffee logo on top's right.",
                "small black box with cards.",
            ),
            (
                "place_a2b_right",
                "Place the wireless mouse on the gold text on playing cards box's right side.",
                "wireless mouse.",
            ),
            (
                "place_a2b_right",
                "Set the curved stapler right next to the woodenblock's right side.",
                "curved stapler.",
            ),
        ]
        for task_name, instruction, expected in cases:
            with self.subTest(instruction=instruction):
                self.assertEqual(
                    _extract_grounding_prompt_from_instruction(instruction, task_name),
                    expected,
                )

    def test_all_official_templates(self):
        domino_root = Path(os.environ.get('DOMINO_ROOT', Path(__file__).resolve().parents[2]))
        sources = (
            "red, blue, green source object",
            "dark source object with logo on top",
            "source object with metal on base",
            "source object with camera lens at back",
            "gold text on source object box",
        )

        for side in ("left", "right"):
            template_path = (
                domino_root / "description" / "task_instruction" / f"place_a2b_{side}.json"
            )
            templates = json.loads(template_path.read_text(encoding="utf-8"))
            for split in ("seen", "unseen"):
                for template in templates[split]:
                    for source in sources:
                        instruction = template.format(
                            A=source,
                            B="striped destination object",
                            a="left arm",
                        )
                        with self.subTest(
                            side=side,
                            split=split,
                            template=template,
                            source=source,
                        ):
                            self.assertEqual(
                                _extract_grounding_prompt_from_instruction(
                                    instruction,
                                    f"place_a2b_{side}",
                                ),
                                f"{source}.",
                            )


class AllTaskGroundingPromptTest(unittest.TestCase):
    def test_task_specific_regressions(self):
        cases = [
            (
                "put_object_cabinet",
                "Open the drawer of the cabinet with metal reinforcements and drop "
                "the bread with golden-brown crust into it.",
                "bread with golden-brown crust.",
            ),
            (
                "place_bread_basket",
                "Grab the golden brown bread with braided design for the wooden "
                "breadbasket with the left arm",
                "wooden breadbasket.",
            ),
            (
                "place_bread_skillet",
                "Lift the golden bread and drop it into the smooth round pan made of iron.",
                "golden bread.",
            ),
            (
                "place_container_plate",
                "Drop the container onto the smooth greenish table plate using the gray bowl",
                "smooth greenish table plate.",
            ),
            (
                "place_object_scale",
                "Lift the mouse with curved ergonomic shape and place on the "
                "electronicscale with round weight platform",
                "electronicscale with round weight platform.",
            ),
            (
                "beat_block_hammer",
                "Pick the hammer for nails and smash the block",
                "block.",
            ),
            (
                "stamp_seal",
                "Press the compact stone seal firmly onto Purple",
                "colored square.",
            ),
            (
                "move_pillbottle_pad",
                "Pick the white pillbottle and set it on the pad",
                "pad.",
            ),
            (
                "move_stapler_pad",
                "Move the black stapler to the purple mat",
                "colored mat.",
            ),
            (
                "place_empty_cup",
                "Place the empty cup on the grainy texture coaster",
                "grainy texture coaster.",
            ),
            (
                "place_fan",
                "Place the fan on the blue mat facing the robot",
                "colored mat.",
            ),
            (
                "place_mouse_pad",
                "Place the mouse on the green mat",
                "colored mat.",
            ),
            (
                "place_object_stand",
                "Place the phone on the displaystand with angled sides",
                "displaystand with angled sides.",
            ),
            (
                "place_phone_stand",
                "Move the phone onto the black phonestand",
                "black phonestand.",
            ),
            (
                "place_shoe",
                "Move the shoe from the table to the mat",
                "mat.",
            ),
            (
                "handover_block",
                "Use left arm to grab the block and hand it to the right.",
                "red block.",
            ),
        ]

        for task_name, instruction, expected in cases:
            with self.subTest(task=task_name, instruction=instruction):
                self.assertEqual(
                    _extract_grounding_prompt_from_instruction(instruction, task_name),
                    expected,
                )

    def test_category_names_require_word_boundaries(self):
        cases = [
            ("place_bread_basket", "Move the object into the wooden breadbasketlike tray"),
            ("place_phone_stand", "Move the object onto the black phonestandlike fixture"),
        ]
        for task_name, instruction in cases:
            with self.subTest(task=task_name, instruction=instruction):
                self.assertIsNone(
                    _extract_known_task_target_description(instruction, task_name)
                )

    def test_all_target_bearing_official_templates(self):
        domino_root = Path(os.environ.get('DOMINO_ROOT', Path(__file__).resolve().parents[2]))
        template_root = domino_root / "description" / "task_instruction"
        neutral_values = {
            "A": "striped destination fixture",
            "B": "smooth destination fixture",
            "C": "secondary fixture",
            "D": "large destination fixture",
            "a": "left arm",
            "b": "right arm",
        }
        checked = 0

        for task_name, (target_placeholder, _) in _TASK_TARGET_SPECS.items():
            template_path = template_root / f"{task_name}.json"
            templates = json.loads(template_path.read_text(encoding="utf-8"))

            if task_name in _TASK_FIXED_GROUNDING_PROMPTS:
                for split in ("seen", "unseen"):
                    for template in templates[split]:
                        actual = _extract_grounding_prompt_from_instruction(
                            template.format(**neutral_values), task_name
                        )
                        self.assertEqual(
                            actual,
                            _normalize_prompt(_TASK_FIXED_GROUNDING_PROMPTS[task_name]),
                            msg=f"task={task_name} split={split} template={template!r}",
                        )
                        checked += 1
                continue

            self.assertIsNotNone(target_placeholder, msg=f"task={task_name}")
            target_key = target_placeholder.strip("{}")
            descriptions = _task_target_descriptions(task_name)
            self.assertTrue(descriptions, msg=f"task={task_name}")

            for split in ("seen", "unseen"):
                for template in templates[split]:
                    # A few source templates contain only a generic category such as
                    # "container". There is no exact object description to recover.
                    if target_placeholder not in template:
                        continue
                    for description in descriptions:
                        values = dict(neutral_values)
                        values[target_key] = description
                        actual = _extract_grounding_prompt_from_instruction(
                            template.format(**values), task_name
                        )
                        self.assertEqual(
                            actual,
                            _normalize_prompt(description),
                            msg=(
                                f"task={task_name} split={split} "
                                f"template={template!r} description={description!r}"
                            ),
                        )
                        checked += 1

        self.assertGreater(checked, 250_000)


class TaskTargetMappingTest(unittest.TestCase):
    def test_scene_info_target_assets_match_task_specs(self):
        default_dataset_root = Path("datasets/domino_raw")
        dataset_root = Path(
            os.environ.get("DOMINO_TEST_DATASET_ROOT", str(default_dataset_root))
        )
        if not dataset_root.is_dir():
            self.skipTest(f"optional DOMINO dataset not found: {dataset_root}")

        dataset_tasks = {path.name for path in dataset_root.iterdir() if path.is_dir()}
        self.assertEqual(len(_TASK_TARGET_SPECS), 35)
        self.assertTrue(set(_TASK_TARGET_SPECS).issubset(dataset_tasks))

        checked_scenes = 0
        for task_name, (target_placeholder, allowed_asset_dirs) in _TASK_TARGET_SPECS.items():
            scene_paths = sorted((dataset_root / task_name).glob("*/scene_info.json"))
            self.assertTrue(scene_paths, msg=f"task={task_name}")
            for scene_path in scene_paths:
                scenes = json.loads(scene_path.read_text(encoding="utf-8"))
                for episode_name, scene in scenes.items():
                    if target_placeholder is None:
                        self.assertIn(task_name, _TASK_FIXED_GROUNDING_PROMPTS)
                        continue
                    info = scene["info"]
                    self.assertIn(
                        target_placeholder,
                        info,
                        msg=f"task={task_name} episode={episode_name}",
                    )
                    asset_dir = info[target_placeholder].split("/", 1)[0]
                    self.assertIn(
                        asset_dir,
                        allowed_asset_dirs,
                        msg=f"task={task_name} episode={episode_name}",
                    )
                    checked_scenes += 1

        self.assertGreater(checked_scenes, 1_000)


if __name__ == "__main__":
    unittest.main()
