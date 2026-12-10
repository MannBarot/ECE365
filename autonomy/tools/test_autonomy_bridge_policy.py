"""Decision tests for the simulator's configurable forward bias."""

from types import SimpleNamespace
import unittest

from autonomy_bridge import select_dfsm_action
from method_c_selector import MethodCSelector


class ModelOutputTests(unittest.TestCase):
    def test_model_left_is_preserved_when_forward_gap_exceeds_margin(self):
        output = SimpleNamespace(action="LEFT", risks=(0.50, 0.61, 0.80), all_high=True)
        self.assertEqual(select_dfsm_action(output, True, 0.05), "LEFT")

    def test_small_forward_risk_gap_favors_progress(self):
        output = SimpleNamespace(action="LEFT", risks=(0.50, 0.54, 0.80), all_high=True)
        self.assertEqual(select_dfsm_action(output, True, 0.05), "STRAIGHT")

    def test_zero_margin_sends_model_action(self):
        output = SimpleNamespace(action="LEFT", risks=(0.50, 0.54, 0.80), all_high=True)
        self.assertEqual(select_dfsm_action(output, True, 0.0), "LEFT")

    def test_model_right_is_preserved(self):
        output = SimpleNamespace(action="RIGHT", risks=(0.86, 0.76, 0.34), all_high=True)
        self.assertEqual(select_dfsm_action(output, True, 0.05), "RIGHT")

    def test_model_forward_is_preserved(self):
        output = SimpleNamespace(action="STRAIGHT", risks=(0.50, 0.61, 0.80), all_high=True)
        self.assertEqual(select_dfsm_action(output, True, 0.05), "STRAIGHT")

    def test_all_high_hover_gate_still_works(self):
        output = SimpleNamespace(action="LEFT", risks=(0.50, 0.61, 0.80), all_high=True)
        self.assertIsNone(select_dfsm_action(output, False, 0.05))

    def test_below_threshold_model_progress_choice_is_preserved(self):
        output = SimpleNamespace(action="STRAIGHT", risks=(0.01, 0.02, 0.03), all_high=False)
        self.assertEqual(select_dfsm_action(output, True, 0.05), "STRAIGHT")


class ValidationSelectorTests(unittest.TestCase):
    def setUp(self):
        self.selector = MethodCSelector((0.0, 0.5, 0.0), 0.10, 0.10, 0.05)

    def test_low_risk_keeps_original_progress_priority(self):
        self.assertEqual(self.selector.choose((0.02, 0.09, 0.01)), (1, False))
        self.assertEqual(self.selector.choose((0.02, 0.10, 0.01)), (2, False))

    def test_forward_bonus_applies_only_when_all_high(self):
        self.assertEqual(self.selector.choose((0.15, 0.20, 0.30)), (1, True))

    def test_hysteresis_prevents_small_switch_then_allows_large_switch(self):
        self.assertEqual(self.selector.choose((0.11, 0.50, 0.40)), (0, True))
        self.assertEqual(self.selector.choose((0.15, 0.50, 0.11)), (0, True))
        self.assertEqual(self.selector.choose((0.20, 0.50, 0.11)), (2, True))
        self.selector.reset()
        self.assertEqual(self.selector.choose((0.15, 0.50, 0.11)), (2, True))

    def test_inactive_inference_does_not_change_previous_action(self):
        self.selector.choose((0.11, 0.50, 0.40))
        self.selector.choose((0.90, 0.50, 0.11), remember=False)
        self.assertEqual(self.selector.prev, 0)

if __name__ == "__main__":
    unittest.main()
