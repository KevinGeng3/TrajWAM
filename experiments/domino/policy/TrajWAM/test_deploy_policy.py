import unittest
from collections import deque

import numpy as np

from policy.TrajWAM.deploy_policy import (
    MotionWAMTcpPolicy,
    _is_valid_startup_mask_observation,
    _target_gripper_contact,
)


class StartupMaskGateTest(unittest.TestCase):
    def test_rejects_missing_and_fallback_masks(self):
        self.assertFalse(
            _is_valid_startup_mask_observation(
                {"observed": False}, min_area=1e-4, max_area=0.25
            )
        )
        self.assertFalse(
            _is_valid_startup_mask_observation(
                {
                    "observed": True,
                    "source": "fallback_previous",
                    "mask_area": 0.03,
                },
                min_area=1e-4,
                max_area=0.25,
            )
        )

    def test_accepts_real_sam3_mask_in_area_range(self):
        self.assertTrue(
            _is_valid_startup_mask_observation(
                {"observed": True, "source": "sam3_text", "mask_area": 0.0261},
                min_area=1e-4,
                max_area=0.25,
            )
        )

    def test_rejects_empty_and_oversized_real_masks(self):
        for area in (0.0, 0.3):
            with self.subTest(area=area):
                self.assertFalse(
                    _is_valid_startup_mask_observation(
                        {"observed": True, "source": "sam3_text", "mask_area": area},
                        min_area=1e-4,
                        max_area=0.25,
                    )
                )


class _FakeActor:
    def __init__(self, name):
        self.name = name

    def get_name(self):
        return self.name


class adjust_bottle:
    def __init__(self):
        self.actor = _FakeActor("001_bottle")
        self.contact = False

    def get_dynamic_motion_config(self):
        return {"target_actor": self.actor}

    def get_gripper_actor_contact_position(self, actor_name):
        if actor_name != "001_bottle":
            raise AssertionError(actor_name)
        return [[0.0, 0.0, 0.0]] if self.contact else []


class click_bell(adjust_bottle):
    pass


class OracleWindowGateTest(unittest.TestCase):
    @staticmethod
    def make_policy(consecutive=1):
        policy = MotionWAMTcpPolicy.__new__(MotionWAMTcpPolicy)
        policy.trajectory_control_gate_mode = "oracle_contact_window"
        policy.trajectory_control_gate_contact_consecutive = consecutive
        policy.trajectory_control_gate_gripper_close_threshold = 0.95
        policy.trajectory_control_gate_gripper_close_consecutive = 1
        policy.trajectory_control_gate_gripper_poll_stride = 0
        policy.trajectory_control_gate_gripper_immediate_replan = False
        policy.trajectory_mask_target_hint_actor_source = "target_actor"
        policy._trajectory_control_handoff_latched = False
        policy._trajectory_control_contact_streak = 0
        policy._trajectory_control_closure_streak = 0
        policy._last_trajectory_control_closure_poll_step = None
        return policy

    def test_target_contact_uses_privileged_scene_signal(self):
        env = adjust_bottle()
        self.assertEqual(_target_gripper_contact(env)[0], False)
        env.contact = True
        detected, metadata = _target_gripper_contact(env)
        self.assertTrue(detected)
        self.assertEqual(metadata["actor_name"], "001_bottle")
        self.assertEqual(metadata["contact_count"], 1)

    def test_stage_split_gate_closes_as_a_whole_and_latches(self):
        policy = self.make_policy()
        env = adjust_bottle()

        payload = {}
        policy._attach_trajectory_control_gate(payload, env, {})
        self.assertEqual(payload["trajectory_control_window_gate"], 1.0)

        env.contact = True
        payload = {}
        policy._attach_trajectory_control_gate(payload, env, {})
        self.assertEqual(payload["trajectory_control_window_gate"], 0.0)
        self.assertTrue(payload["trajectory_control_gate_metadata"]["handoff_latched"])

        env.contact = False
        payload = {}
        policy._attach_trajectory_control_gate(payload, env, {})
        self.assertEqual(payload["trajectory_control_window_gate"], 0.0)

    def test_consecutive_contact_confirmation(self):
        policy = self.make_policy(consecutive=2)
        env = adjust_bottle()
        env.contact = True

        first = {}
        policy._attach_trajectory_control_gate(first, env, {})
        self.assertEqual(first["trajectory_control_window_gate"], 1.0)
        second = {}
        policy._attach_trajectory_control_gate(second, env, {})
        self.assertEqual(second["trajectory_control_window_gate"], 0.0)

    def test_always_mask_task_never_closes(self):
        policy = self.make_policy()
        env = click_bell()
        env.contact = True
        payload = {}
        policy._attach_trajectory_control_gate(payload, env, {})
        self.assertEqual(payload["trajectory_control_window_gate"], 1.0)
        self.assertEqual(
            payload["trajectory_control_gate_metadata"]["phase_class"],
            "always_mask",
        )


class GripperClosureWindowGateTest(unittest.TestCase):
    @staticmethod
    def make_observation(left=1.0, right=1.0):
        state = np.ones((14,), dtype=np.float32)
        state[6] = left
        state[13] = right
        return {"joint_action": {"vector": state}}

    @staticmethod
    def make_policy(consecutive=1):
        policy = MotionWAMTcpPolicy.__new__(MotionWAMTcpPolicy)
        policy.trajectory_control_gate_mode = "gripper_closure_window"
        policy.trajectory_control_gate_contact_consecutive = 1
        policy.trajectory_control_gate_gripper_close_threshold = 0.95
        policy.trajectory_control_gate_gripper_close_consecutive = consecutive
        policy.trajectory_control_gate_gripper_poll_stride = 2
        policy.trajectory_control_gate_gripper_immediate_replan = False
        policy.trajectory_mask_target_hint_actor_source = "target_actor"
        policy._trajectory_control_handoff_latched = False
        policy._trajectory_control_contact_streak = 0
        policy._trajectory_control_closure_streak = 0
        policy._last_trajectory_control_closure_poll_step = 0
        policy.pending_actions = deque(
            [np.zeros((14,), dtype=np.float32) for _ in range(6)]
        )
        return policy

    def test_stage_split_gate_closes_when_either_gripper_closes_and_latches(self):
        policy = self.make_policy()
        env = adjust_bottle()

        payload = {}
        policy._attach_trajectory_control_gate(
            payload, env, self.make_observation(left=1.0, right=0.94)
        )
        self.assertEqual(payload["trajectory_control_window_gate"], 0.0)
        metadata = payload["trajectory_control_gate_metadata"]
        self.assertTrue(metadata["closure_trigger"])
        self.assertEqual(metadata["closure_streak"], 1)
        self.assertAlmostEqual(metadata["left_gripper"], 1.0)
        self.assertAlmostEqual(metadata["right_gripper"], 0.94, places=5)

        payload = {}
        policy._attach_trajectory_control_gate(
            payload, env, self.make_observation(left=1.0, right=1.0)
        )
        self.assertEqual(payload["trajectory_control_window_gate"], 0.0)
        self.assertTrue(payload["trajectory_control_gate_metadata"]["handoff_latched"])

    def test_consecutive_closure_confirmation(self):
        policy = self.make_policy(consecutive=2)
        env = adjust_bottle()
        closed = self.make_observation(left=0.9, right=1.0)

        first = {}
        policy._attach_trajectory_control_gate(first, env, closed)
        self.assertEqual(first["trajectory_control_window_gate"], 1.0)
        self.assertEqual(first["trajectory_control_gate_metadata"]["closure_streak"], 1)
        second = {}
        policy._attach_trajectory_control_gate(second, env, closed)
        self.assertEqual(second["trajectory_control_window_gate"], 0.0)
        self.assertEqual(second["trajectory_control_gate_metadata"]["closure_streak"], 2)

    def test_always_mask_task_never_closes(self):
        policy = self.make_policy()
        payload = {}
        policy._attach_trajectory_control_gate(
            payload, click_bell(), self.make_observation(left=0.0, right=0.0)
        )
        self.assertEqual(payload["trajectory_control_window_gate"], 1.0)
        metadata = payload["trajectory_control_gate_metadata"]
        self.assertEqual(metadata["phase_class"], "always_mask")
        self.assertFalse(metadata["handoff_latched"])

    def test_missing_or_invalid_qpos_state_fails_clearly(self):
        policy = self.make_policy()
        env = adjust_bottle()
        with self.assertRaisesRegex(ValueError, "14-D qpos state"):
            policy._attach_trajectory_control_gate({}, env, {})
        with self.assertRaisesRegex(ValueError, "got shape"):
            policy._attach_trajectory_control_gate(
                {}, env, {"joint_action": {"vector": np.ones((13,), dtype=np.float32)}}
            )

    def test_stride_two_poll_latches_without_discarding_actions(self):
        policy = self.make_policy()
        env = adjust_bottle()
        env.take_action_cnt = 1
        self.assertFalse(policy._should_poll_gripper_closure(env))
        env.take_action_cnt = 2
        self.assertTrue(policy._should_poll_gripper_closure(env))
        self.assertTrue(
            policy._poll_gripper_closure(
                env, self.make_observation(left=0.9, right=1.0)
            )
        )
        self.assertTrue(policy._trajectory_control_handoff_latched)
        self.assertEqual(len(policy.pending_actions), 6)

    def test_immediate_replan_discards_remaining_actions(self):
        policy = self.make_policy()
        policy.trajectory_control_gate_gripper_immediate_replan = True
        env = adjust_bottle()
        env.take_action_cnt = 2
        self.assertTrue(
            policy._poll_gripper_closure(
                env, self.make_observation(left=1.0, right=0.9)
            )
        )
        self.assertEqual(len(policy.pending_actions), 0)


if __name__ == "__main__":
    unittest.main()
