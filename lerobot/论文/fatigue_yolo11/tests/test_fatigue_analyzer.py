"""Controlled timestamp/state sequences verify safety-related analysis behavior."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fatigue_analyzer import FatigueAnalyzer, Observation, observation_from_record, OPEN, CLOSED, UNKNOWN

CONFIG = yaml.safe_load((ROOT / "configs/fatigue.yaml").read_text())


class Sequence:
    def __init__(self, config=None):
        self.analyzer = FatigueAnalyzer(deepcopy(config or CONFIG))
        self.frame = 0
        self.results = []
        self.events = []

    def add(self, time, eye=OPEN, mouth=CLOSED, right=None):
        result = self.analyzer.update(Observation(round(time, 8), self.frame, eye, right or eye, mouth, "test"))
        self.frame += 1
        self.results.append(result)
        self.events.extend(result["events"])
        return result

    def through(self, end, eye=OPEN, mouth=CLOSED):
        t = round(self.results[-1]["timestamp_s"] + .1, 8) if self.results else 0.0
        while t <= end + 1e-8:
            self.add(t, eye, mouth)
            t = round(t + .1, 8)
        return self.results[-1]

    def count(self, kind):
        return sum(event["type"] == kind for event in self.events)


class FatigueTests(unittest.TestCase):
    def test_prolonged_closure_warns_then_alarms_once(self):
        sequence = Sequence()
        sequence.through(2.5, CLOSED)
        self.assertEqual(sequence.results[10]["fatigue_state"], "WARNING")
        self.assertEqual(sequence.results[20]["fatigue_state"], "FATIGUED")
        self.assertEqual(sequence.count("ALARM_TRIGGER"), 1)
        self.assertAlmostEqual(sequence.results[-1]["continuous_closed_s"], 2.5)

    def test_unknown_breaks_closure_without_counting_it_as_closed(self):
        sequence = Sequence()
        sequence.through(.8, CLOSED)
        unknown = sequence.through(2.9, UNKNOWN)
        self.assertIsNone(unknown["continuous_closed_s"])
        final = sequence.through(3.3, CLOSED)
        self.assertAlmostEqual(final["continuous_closed_s"], .3)
        self.assertEqual(sequence.count("ALARM_TRIGGER"), 0)
        self.assertGreater(sequence.analyzer.summary()["unknown_or_transition_eye_s"], 2)

    def test_missing_or_disagreeing_eye_pair_is_unknown(self):
        sequence = Sequence()
        for i in range(40):
            result = sequence.add(i / 10, CLOSED, right=UNKNOWN)
            self.assertEqual(result["eyes"], UNKNOWN)
        self.assertEqual(sequence.count("ALARM_TRIGGER"), 0)
        self.assertEqual(sequence.add(4, CLOSED, right=OPEN)["eyes"], UNKNOWN)

    def test_sample_time_gap_does_not_extend_closed_duration(self):
        sequence = Sequence()
        sequence.add(0, CLOSED)
        result = sequence.add(5, CLOSED)
        self.assertEqual(result["continuous_closed_s"], 0)
        self.assertEqual(sequence.count("SAMPLE_GAP"), 1)
        self.assertEqual(sequence.count("ALARM_TRIGGER"), 0)
        self.assertEqual(sequence.analyzer.summary()["observed_valid_eye_s"], 0)

    def test_missing_frame_index_breaks_continuity_even_with_short_time_gap(self):
        analyzer = FatigueAnalyzer(deepcopy(CONFIG))
        analyzer.update(Observation(0, 0, CLOSED, CLOSED, CLOSED))
        result = analyzer.update(Observation(.1, 3, CLOSED, CLOSED, CLOSED))
        self.assertEqual(result["continuous_closed_s"], 0)
        self.assertEqual(result["perclos_proxy"]["valid_eye_s"], 0)

    def test_perclos_uses_seconds_and_excludes_transition_intervals(self):
        config = deepcopy(CONFIG)
        config["timing"]["maximum_sample_gap_s"] = 2
        config["perclos"]["window_s"] = 10
        config["perclos"]["minimum_valid_s"] = 1
        sequence = Sequence(config)
        for t, eye in [(0, OPEN), (1, OPEN), (2, CLOSED), (3, CLOSED), (4, OPEN), (5, OPEN)]:
            result = sequence.add(t, eye)
        self.assertAlmostEqual(result["perclos_proxy"]["valid_eye_s"], 3)
        self.assertAlmostEqual(result["perclos_proxy"]["slow_closed_s"], 1)
        self.assertAlmostEqual(result["perclos_proxy"]["value"], 1 / 3)
        self.assertAlmostEqual(result["perclos_proxy"]["valid_fraction"], .6)
        for t in range(6, 14):
            result = sequence.add(t)
        self.assertEqual(result["perclos_proxy"]["slow_closed_s"], 0)

    def test_short_blink_not_in_slow_closure_numerator(self):
        sequence = Sequence()
        sequence.through(.5)
        sequence.through(.8, CLOSED)
        result = sequence.through(1.2)
        self.assertEqual(result["perclos_proxy"]["slow_closed_s"], 0)
        self.assertFalse(result["perclos_proxy"]["ready"])

    def test_irregular_sampling_is_time_weighted_not_frame_weighted(self):
        config = deepcopy(CONFIG)
        config["timing"]["maximum_sample_gap_s"] = 3
        config["perclos"]["window_s"] = 10
        config["perclos"]["minimum_valid_s"] = 1
        sequence = Sequence(config)
        for t, eye in [(0, OPEN), (.1, OPEN), (.2, OPEN), (1, CLOSED), (3, CLOSED), (3.1, OPEN), (3.2, OPEN)]:
            result = sequence.add(t, eye)
        self.assertAlmostEqual(result["perclos_proxy"]["slow_closed_s"], 2)
        self.assertAlmostEqual(result["perclos_proxy"]["valid_eye_s"], 2.3)
        self.assertAlmostEqual(result["perclos_proxy"]["value"], 2 / 2.3)
        self.assertNotAlmostEqual(result["perclos_proxy"]["value"], 2 / 7)

    def test_insufficient_observation_coverage_does_not_trigger_perclos_alarm(self):
        config = deepcopy(CONFIG)
        config["perclos"]["minimum_valid_s"] = 1
        sequence = Sequence(config)
        sequence.through(.5, CLOSED)
        sequence.through(5, UNKNOWN)
        result = sequence.through(5.1, OPEN)
        self.assertEqual(result["perclos_proxy"]["value"], 1)
        self.assertFalse(result["perclos_proxy"]["ready"])
        self.assertEqual(sequence.count("ALARM_TRIGGER"), 0)

    def test_unknown_cannot_clear_active_alarm(self):
        sequence = Sequence()
        sequence.through(2.1, CLOSED)
        result = sequence.through(6, UNKNOWN)
        self.assertEqual(result["fatigue_state"], UNKNOWN)
        self.assertTrue(result["alarm_active"])
        self.assertEqual(sequence.count("ALARM_CLEARED"), 0)

    def test_stable_recovery_and_next_episode_cooldown(self):
        sequence = Sequence()
        sequence.through(2.1, CLOSED)
        result = sequence.through(5.2, OPEN)
        self.assertEqual(result["fatigue_state"], "NORMAL")
        self.assertFalse(result["alarm_active"])
        self.assertEqual(sequence.count("ALARM_CLEARED"), 1)
        result = sequence.through(7.5, CLOSED)
        self.assertEqual(result["fatigue_state"], "FATIGUED")
        self.assertTrue(result["alarm_active"])
        self.assertEqual(sequence.count("ALARM_TRIGGER"), 1)
        self.assertEqual(sequence.count("ALARM_SUPPRESSED"), 1)

    def test_unknown_resets_recovery_confirmation(self):
        sequence = Sequence()
        sequence.through(2.1, CLOSED)
        sequence.through(3.1, OPEN)
        sequence.through(3.2, UNKNOWN)
        result = sequence.through(6.2, OPEN)
        self.assertTrue(result["alarm_active"])
        result = sequence.through(6.3, OPEN)
        self.assertFalse(result["alarm_active"])

    def test_rapid_speech_like_mouth_changes_not_yawns(self):
        sequence = Sequence()
        for frame in range(160):
            sequence.add(frame / 10, mouth=CLOSED if frame % 8 < 4 else OPEN)
        self.assertEqual(sequence.analyzer.yawn_count, 0)
        self.assertEqual(sequence.count("ALARM_TRIGGER"), 0)

    def test_yawn_detected_immediately_after_two_seconds_without_closing(self):
        sequence = Sequence()
        result = sequence.through(2.1, mouth=OPEN)
        self.assertEqual(result["yawn_count"], 1)
        self.assertTrue(result["yawn_in_progress"])
        self.assertIsNone(result["confirmed_yawn_count"])
        self.assertEqual(sequence.count("ALARM_TRIGGER"), 0)
        event = next(e for e in sequence.events if e["type"] == "YAWN_DETECTED")
        self.assertAlmostEqual(event["timestamp_s"], 2.1)
        self.assertEqual(event["comparison"], ">")
        self.assertFalse(event["verified_by_ground_truth"])

    def test_exactly_two_seconds_not_counted(self):
        sequence = Sequence()
        result = sequence.through(2.0, mouth=OPEN)
        self.assertEqual(result["yawn_count"], 0)
        self.assertFalse(result["yawn_in_progress"])
        sequence.through(2.1, mouth=CLOSED)
        self.assertEqual(sequence.count("YAWN_DETECTED"), 0)

    def test_long_opening_counts_once_and_has_no_old_eight_second_cap(self):
        sequence = Sequence()
        result = sequence.through(12, mouth=OPEN)
        self.assertEqual(result["yawn_count"], 1)
        self.assertEqual(sequence.count("YAWN_DETECTED"), 1)
        self.assertTrue(result["yawn_in_progress"])

    def test_closed_mouth_rearms_next_yawn_without_old_prefix_or_cooldown(self):
        sequence = Sequence()
        sequence.through(2.1, mouth=OPEN)
        sequence.through(2.2, mouth=CLOSED)
        result = sequence.through(4.4, mouth=OPEN)
        self.assertEqual(result["yawn_count"], 2)
        self.assertEqual(sequence.count("YAWN_DETECTED"), 2)
        self.assertEqual(sequence.count("YAWN_ENDED"), 1)

    def test_mouth_unknown_breaks_timer_without_combining_open_segments(self):
        sequence = Sequence()
        sequence.through(1.9, mouth=OPEN)
        unknown = sequence.through(3.0, mouth=UNKNOWN)
        self.assertIsNone(unknown["mouth_open_s"])
        result = sequence.through(5.1, mouth=OPEN)
        self.assertEqual(result["yawn_count"], 0)
        self.assertAlmostEqual(result["mouth_open_s"], 2.0)
        result = sequence.through(5.2, mouth=OPEN)
        self.assertEqual(result["yawn_count"], 1)

    def test_time_gap_does_not_turn_two_open_samples_into_yawn(self):
        sequence = Sequence()
        sequence.add(0, mouth=OPEN)
        result = sequence.add(5, mouth=OPEN)
        self.assertEqual(result["mouth_open_s"], 0)
        self.assertEqual(result["yawn_count"], 0)
        result = sequence.through(7.1, mouth=OPEN)
        self.assertEqual(result["yawn_count"], 1)

    def test_lost_mouth_ends_active_yawn_but_preserves_count(self):
        sequence = Sequence()
        sequence.through(2.1, mouth=OPEN)
        result = sequence.through(2.2, mouth=UNKNOWN)
        self.assertEqual(result["yawn_count"], 1)
        self.assertFalse(result["yawn_in_progress"])
        self.assertEqual(sequence.count("YAWN_ENDED"), 1)

    def test_yawn_uses_elapsed_source_time_at_different_sampling_rates(self):
        for fps in (10, 30, 60):
            sequence = Sequence()
            for frame in range(2 * fps + 1):
                result = sequence.add(frame / fps, mouth=OPEN)
            self.assertEqual(result["yawn_count"], 0)
            result = sequence.add((2 * fps + 1) / fps, mouth=OPEN)
            self.assertEqual(result["yawn_count"], 1)

    def test_stream_end_does_not_create_or_duplicate_yawn(self):
        short = Sequence()
        short.through(1.9, mouth=OPEN)
        short.analyzer.finish()
        self.assertEqual(short.analyzer.summary()["yawn_count"], 0)
        long = Sequence()
        long.through(2.1, mouth=OPEN)
        events = long.analyzer.finish()
        self.assertEqual(long.analyzer.summary()["yawn_count"], 1)
        self.assertEqual(sum(e["type"] == "YAWN_ENDED" for e in events), 1)

    def test_nonmonotonic_timestamp_and_new_source_rejected(self):
        analyzer = FatigueAnalyzer(deepcopy(CONFIG))
        analyzer.update(Observation(0, 0, source_run_id="a"))
        with self.assertRaises(ValueError):
            analyzer.update(Observation(0, 1, source_run_id="a"))
        with self.assertRaises(ValueError):
            analyzer.update(Observation(.1, 1, source_run_id="b"))

    def test_adapter_requires_spatial_evidence(self):
        with self.assertRaises(ValueError):
            observation_from_record({})
        record = {"run_id": "test", "frame_index": 0, "source_timestamp_s": 0,
                  "detections": [], "face_guidance": {"status": "FOUND", "slots":
                  {"image_left_eye": "closed_eye", "image_right_eye": "closed_eye", "mouth": "closed_mouth"}}}
        obs = observation_from_record(record)
        self.assertEqual(obs.image_left_eye, UNKNOWN)
        self.assertEqual(obs.image_right_eye, UNKNOWN)

    def test_finish_does_not_extrapolate_time_or_recover_alarm(self):
        sequence = Sequence()
        sequence.through(2.1, CLOSED)
        sequence.analyzer.finish()
        self.assertTrue(sequence.analyzer.summary()["alarm_active_at_end"])
        self.assertAlmostEqual(sequence.analyzer.summary()["maximum_continuous_closed_s"], 2.1)
        with self.assertRaises(ValueError):
            sequence.add(2.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
