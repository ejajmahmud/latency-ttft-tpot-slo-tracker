"""CLI entrypoint for latency-ttft-tpot-slo-tracker."""
import argparse
import json
import sys
from typing import List, Optional

from .core import AlertSeverity, LatencySloTracker, SloTarget


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="latency-ttft-tpot-slo-tracker",
        description="Compute streaming TTFT/TPOT percentiles and evaluate multi-tier SLO burn alerts.",
    )
    parser.add_argument("--model", default="gpt-4o", help="Model name to filter/evaluate")
    parser.add_argument("--ttft-p95", type=float, default=400.0, help="TTFT p95 target in ms")
    parser.add_argument("--tpot-p95", type=float, default=35.0, help="TPOT p95 target in ms")
    parser.add_argument("--simulate-spike", action="store_true", help="Inject high-latency tail samples")
    args = parser.parse_args(argv)

    try:
        tracker = LatencySloTracker(SloTarget(ttft_p95_ms=args.ttft_p95, tpot_p95_ms=args.tpot_p95))
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
        return 1

    for i in range(25):
        ttft = 180.0 + (i % 5) * 20.0
        tpot = 18.0 + (i % 4) * 2.0
        if args.simulate_spike and i >= 18:
            ttft = 950.0
            tpot = 80.0
        out_tokens = 30
        total_ms = ttft + tpot * (out_tokens - 1)
        tracker.record(f"req-{i}", args.model, ttft_ms=ttft, total_latency_ms=total_ms, output_tokens=out_tokens, timestamp_s=float(i))

    rep = tracker.evaluate(model=args.model)
    out = {
        "model": rep.model,
        "sample_count": rep.sample_count,
        "slo_attainment": rep.slo_attainment,
        "status": rep.status.value,
        "ttft_p50_ms": rep.ttft.p50_ms,
        "ttft_p95_ms": rep.ttft.p95_ms,
        "ttft_p99_ms": rep.ttft.p99_ms,
        "tpot_p50_ms": rep.tpot.p50_ms,
        "tpot_p95_ms": rep.tpot.p95_ms,
        "tpot_p99_ms": rep.tpot.p99_ms,
        "throughput_tok_per_sec": rep.throughput_tok_per_sec,
        "alerts": [a.message for a in rep.alerts],
    }
    print(json.dumps(out, indent=2))
    return 0 if rep.status != AlertSeverity.PAGE else 1


if __name__ == "__main__":
    sys.exit(main())
