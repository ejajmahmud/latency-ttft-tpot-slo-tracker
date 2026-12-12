"""Unit tests for latency-ttft-tpot-slo-tracker."""
import io
import json
import unittest
from contextlib import redirect_stdout

from latency_ttft_tpot_slo_tracker import (
    AlertSeverity,
    LatencySloTracker,
    SloTarget,
    compute_percentile,
)
from latency_ttft_tpot_slo_tracker.cli import main


class TestLatencyTtftTpotSloTracker(unittest.TestCase):
    def test_exact_percentiles_and_tpot_derivation(self) -> None:
        self.assertEqual(compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0), 25.0)
        tracker = LatencySloTracker()
        s = tracker.record("r1", "claude-sonnet", ttft_ms=100.0, total_latency_ms=300.0, output_tokens=11)
        self.assertAlmostEqual(s.tpot_ms, 20.0, places=3)

    def test_healthy_stream_has_no_alerts(self) -> None:
        tracker = LatencySloTracker(SloTarget(ttft_p95_ms=300.0, tpot_p95_ms=30.0))
        for i in range(20):
            tracker.record(f"r{i}", "m1", ttft_ms=120.0 + i, total_latency_ms=120.0 + i + 200.0, output_tokens=11, timestamp_s=float(i))
        rep = tracker.evaluate(model="m1")
        self.assertEqual(rep.status, AlertSeverity.NONE)
        self.assertEqual(rep.slo_attainment, 1.0)
        self.assertGreater(rep.throughput_tok_per_sec, 0.0)

    def test_fast_burn_and_p99_breach_trigger_page_alert(self) -> None:
        tracker = LatencySloTracker(SloTarget(ttft_p95_ms=200.0, ttft_p99_ms=400.0, error_budget_rate=0.05))
        for i in range(10):
            ttft = 600.0 if i >= 2 else 100.0  # 80% bad -> 16x burn rate >= 14.4x
            tracker.record(f"r{i}", "m1", ttft_ms=ttft, total_latency_ms=ttft + 100.0, output_tokens=11)
        rep = tracker.evaluate(model="m1")
        self.assertEqual(rep.status, AlertSeverity.PAGE)
        metrics = {a.metric for a in rep.alerts}
        self.assertIn("combined_slo_burn", metrics)
        self.assertIn("ttft_p99", metrics)

    def test_sliding_window_filters_old_incidents(self) -> None:
        tracker = LatencySloTracker(SloTarget(ttft_p95_ms=200.0, ttft_p99_ms=400.0))
        tracker.record("old-bad", "m1", ttft_ms=900.0, total_latency_ms=1000.0, output_tokens=5, timestamp_s=10.0)
        tracker.record("new-ok", "m1", ttft_ms=100.0, total_latency_ms=200.0, output_tokens=5, timestamp_s=1000.0)
        rep = tracker.evaluate(model="m1", window_seconds=100.0, now_s=1000.0)
        self.assertEqual(rep.sample_count, 1)
        self.assertEqual(rep.status, AlertSeverity.NONE)

    def test_validation_and_empty_handling(self) -> None:
        tracker = LatencySloTracker()
        self.assertEqual(tracker.evaluate().sample_count, 0)
        with self.assertRaises(ValueError):
            tracker.record("r", "m", ttft_ms=200.0, total_latency_ms=100.0, output_tokens=5)
        with self.assertRaises(ValueError):
            SloTarget(error_budget_rate=1.2)
        with self.assertRaises(ValueError):
            compute_percentile([1.0], 150.0)

    def test_cli_main_healthy_and_spike(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_ok = main([])
        self.assertEqual(rc_ok, 0)
        self.assertEqual(json.loads(buf.getvalue())["status"], "none")

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc_page = main(["--simulate-spike"])
        self.assertEqual(rc_page, 1)
        self.assertEqual(json.loads(buf2.getvalue())["status"], "page")
