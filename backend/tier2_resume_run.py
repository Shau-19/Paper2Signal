"""
Paper2Signal — Tier 2 Resume-Ready Run (small, clean, post-fix)

The original 40-paper Tier 2 run (eval_suite.py) took 37 minutes and was
hit by real Sentinel degradation after ~30 consecutive calls (latency
28s -> 90s+, eventually failing outright) plus the pre-fix correction
layer bug (scores clamped to exactly 3/5/6/7, zero HIGH scores).

Both root causes are now fixed:
  - Correction layer: bands widened, HIGH scores (8-10) no longer
    artificially blocked (agents/pipeline.py _correct_hype_score).
  - DeepSeek: direct API with thinking mode disabled, no more silent
    empty-content fallback to a dead/rate-limited HF router.

This is a SMALL (n=15, well under the ~30-call degradation threshold we
measured), randomized, live batch — fast enough to run clean in one
sitting, large enough to not be cherry-picked, giving a trustworthy
number for a resume line instead of either the inflated old 10-sample
claim or the degraded 40-sample run.

Run: python tier2_resume_run.py
Requires: backend server NOT required (calls analyze_paper directly,
same as eval_suite.py). Sentinel (hype_model.py :8001) must be running.
"""

import asyncio
import logging
import sys

sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(message)s")

from eval_suite import eval_robustness_batch, section, ok, warn, info


async def main():
    print("\n" + "=" * 64)
    print("  Paper2Signal — Tier 2 Resume-Ready Run (n=15, post-fix)")
    print("=" * 64)
    print("  Small randomized batch, run after fixing the correction-layer")
    print("  clamping bug and the DeepSeek silent-fallback bug. ~5-8 min.\n")

    result = await eval_robustness_batch(batch_size=15)

    section("RESUME-READY SUMMARY")
    print(f"\n  Copy-ready lines:\n")
    print(f"  - Live-scored {result['n_scored']} randomly-sampled, previously-unseen "
          f"ArXiv papers through the full 4-agent pipeline")
    if result.get("hype_std") is not None:
        print(f"  - Hype score StdDev: {result['hype_std']:.2f} "
              f"(post-fix — was effectively capped at 4 discrete values pre-fix)")
    if result.get("avg_consistency_delta") is not None:
        print(f"  - Scoring consistency: avg delta={result['avg_consistency_delta']:.2f} "
              f"across repeated runs on identical input")
    if result.get("agent_latency"):
        scorer_lat = result["agent_latency"].get("scorer", {}).get("avg_s")
        if scorer_lat:
            print(f"  - Scorer agent (DeepSeek direct) avg latency: {scorer_lat:.1f}s "
                  f"(post-fix — was failing through 2 dead fallback paths pre-fix)")


if __name__ == "__main__":
    asyncio.run(main())
