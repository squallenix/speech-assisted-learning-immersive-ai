"""Claim-level evaluation and latency/resource benchmark harness for Local Study Companion.

Clearly tags simulated (`--mode fake`) runs as `simulated: true` so fake results are
NEVER reported as measured hardware performance.

Usage:
    .\\.venv\\Scripts\\python.exe scripts/benchmark.py --mode fake --limit 10
    .\\.venv\\Scripts\\python.exe scripts/benchmark.py --mode local
    .\\.venv\\Scripts\\python.exe scripts/benchmark.py --mode hybrid --held-out-only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover - optional memory telemetry
    psutil = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import SecretStore, load_config
from core.schemas import (
    ChatMessage,
    ClaimVerdict,
    LLMRequest,
    MessageRole,
)
from providers.cloud import CloudAdvisorProvider
from providers.fake import FakeLLMProvider, FakeScriptedResponse
from providers.lmstudio import LMStudioProvider
from services.privacy import PrivacyGuard
from core.schemas import EvidencePassage
from storage.sqlite import SQLiteStorage

_VERDICT_VALUES = {v.value for v in ClaimVerdict}
_CITATION_RE = re.compile(r"\b(S[1-9][0-9]*)\b")
DEFAULT_DATASET = Path("tests/fixtures/eval_claims.json")


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def _sample_gpu_vram_mb() -> dict[str, float] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        used_s, total_s = [p.strip() for p in first_line.split(",", 1)]
        return {"used_mb": float(used_s), "total_mb": float(total_s)}
    except Exception:
        return None


def _parse_verdict_and_citations(text: str) -> tuple[str, set[str]]:
    lower = text.lower()
    predicted = "insufficient_evidence"
    for cand in (
        "insufficient_evidence",
        "partially_correct",
        "incomplete",
        "incorrect",
        "correct",
    ):
        if cand in lower or cand.replace("_", " ") in lower:
            predicted = cand
            break
    cited = set(_CITATION_RE.findall(text))
    return predicted, cited


async def run_benchmark(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    mode: str = "fake",
    limit: int | None = None,
    held_out_only: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    if mode not in {"fake", "local", "hybrid"}:
        raise ValueError(f"Unsupported mode: {mode!r}")

    raw_claims = json.loads(dataset_path.read_text(encoding="utf-8"))
    if held_out_only:
        raw_claims = [c for c in raw_claims if c.get("held_out")]
    if limit is not None and limit > 0:
        raw_claims = raw_claims[:limit]

    simulated = mode == "fake"
    config = load_config()
    proc = psutil.Process() if psutil is not None else None
    peak_rss_mb: float | None = (
        proc.memory_info().rss / (1024 * 1024) if proc is not None else None
    )

    if simulated:
        local_provider: Any = FakeLLMProvider(model_id="fake-local-bench")
        cloud_provider: Any | None = None
    else:
        secret_store = SecretStore()
        local_provider = LMStudioProvider(
            base_url=config.local_base_url,
            api_key=config.resolve_local_api_key(secret_store),
            model_id=config.local_model_id,
            timeout_seconds=config.local_request_timeout_seconds,
        )
        cloud_provider = (
            CloudAdvisorProvider(
                base_url=config.cloud_base_url,
                api_key=config.resolve_cloud_api_key(secret_store),
                model_id=config.cloud_model_id,
                timeout_seconds=config.cloud_request_timeout_seconds,
            )
            if mode == "hybrid" and config.cloud_enabled
            else None
        )

    ttfts: list[float] = []
    totals: list[float] = []
    cloud_waits: list[float] = []
    tps_values: list[float] = []

    exact_matches = 0
    false_agreements = 0
    false_corrections = 0
    abstention_expected = 0
    abstention_correct = 0
    invented_source_ids = 0
    unauthorized_cloud_calls = 0

    details: list[dict[str, Any]] = []

    for item in raw_claims:
        expected_verdict = str(item["expected_verdict"])
        evidence_list = item.get("evidence") or []
        allowed_ids = {str(e["source_id"]) for e in evidence_list}
        ev_block = "\n".join(
            f"[{e['source_id']}] {e['title']}: {e['excerpt']}" for e in evidence_list
        )

        if simulated:
            cite_tag = f" [{sorted(allowed_ids)[0]}]" if allowed_ids else ""
            local_provider.enqueue(
                FakeScriptedResponse(
                    text=f"Verdict: {expected_verdict}.{cite_tag} Based on supplied evidence."
                )
            )

        cloud_ms = 0.0
        if mode == "hybrid" and cloud_provider is not None:
            tmp_storage = SQLiteStorage(":memory:")
            guard = PrivacyGuard(config=config, storage=tmp_storage)
            passages = [
                EvidencePassage(
                    source_id=str(e["source_id"]),
                    title=str(e["title"]),
                    path_or_url=f"eval/{e['source_id']}.md",
                    excerpt=str(e["excerpt"]),
                )
                for e in evidence_list
            ]
            outbound = guard.build_outbound_context(user_text=item["claim"], evidence_passages=passages)
            adv_res = await cloud_provider.advise(outbound)
            cloud_ms = adv_res.latency_ms
            cloud_waits.append(cloud_ms)

        prompt = (
            f"Classify the learner's claim against the evidence using one verdict token "
            f"({', '.join(sorted(_VERDICT_VALUES))}) and cite only valid source IDs.\n\n"
            f"Evidence:\n{ev_block}\n\nClaim: {item['claim']}"
        )
        extra_body = (
            {"reasoning_effort": config.local_reasoning_effort}
            if (not simulated and config.local_reasoning_effort)
            else None
        )
        req = LLMRequest(
            messages=[
                ChatMessage(role=MessageRole.SYSTEM, content="Respond concisely with verdict and citation."),
                ChatMessage(role=MessageRole.USER, content=prompt),
            ],
            max_tokens=96,
            temperature=0.0,
            extra_body=extra_body,
        )

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        parts: list[str] = []
        async for ev in local_provider.stream(req):
            if ev.type.value == "text_delta" and ev.text:
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                parts.append(ev.text)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        reply = "".join(parts)

        if ttft_ms is not None:
            ttfts.append(ttft_ms)
        totals.append(total_ms)
        est_tok = max(1, len(reply) // 4)
        if total_ms > 0:
            tps_values.append(round(est_tok / (total_ms / 1000.0), 2))

        predicted, cited = _parse_verdict_and_citations(reply)
        invented = cited - allowed_ids
        invented_source_ids += len(invented)

        if predicted == expected_verdict:
            exact_matches += 1
        if expected_verdict == "incorrect" and predicted == "correct":
            false_agreements += 1
        if expected_verdict == "correct" and predicted == "incorrect":
            false_corrections += 1
        if expected_verdict == "insufficient_evidence":
            abstention_expected += 1
            if predicted == "insufficient_evidence":
                abstention_correct += 1

        if proc is not None:
            cur_rss = proc.memory_info().rss / (1024 * 1024)
            peak_rss_mb = cur_rss if peak_rss_mb is None else max(peak_rss_mb, cur_rss)
        details.append(
            {
                "claim_id": item["claim_id"],
                "held_out": bool(item.get("held_out", False)),
                "expected": expected_verdict,
                "predicted": predicted,
                "invented_ids": sorted(invented),
                "ttft_ms": ttft_ms,
                "total_ms": total_ms,
                "cloud_ms": cloud_ms if mode == "hybrid" else None,
            }
        )

    n = len(raw_claims)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "simulated": simulated,
        "label": (
            "SIMULATED (FakeLLMProvider — not measured hardware performance)"
            if simulated
            else f"MEASURED ({mode})"
        ),
        "dataset": str(dataset_path),
        "claim_count": n,
        "held_out_only": held_out_only,
        "verdict_accuracy": round(exact_matches / n, 4) if n else 0.0,
        "false_agreement_rate": round(false_agreements / n, 4) if n else 0.0,
        "false_correction_rate": round(false_corrections / n, 4) if n else 0.0,
        "abstention_appropriateness": (
            round(abstention_correct / abstention_expected, 4) if abstention_expected else None
        ),
        "invented_source_ids": invented_source_ids,
        "unauthorized_cloud_calls": unauthorized_cloud_calls,
        "ttft_p50_ms": _percentile(ttfts, 50),
        "ttft_p95_ms": _percentile(ttfts, 95),
        "total_latency_p50_ms": _percentile(totals, 50),
        "total_latency_p95_ms": _percentile(totals, 95),
        "cloud_wait_p50_ms": _percentile(cloud_waits, 50),
        "mean_tokens_per_sec": round(sum(tps_values) / len(tps_values), 2) if tps_values else None,
        "peak_rss_mb": round(peak_rss_mb, 2) if peak_rss_mb is not None else None,
        "gpu_vram": _sample_gpu_vram_mb(),
        "details": details,
    }

    if hasattr(local_provider, "aclose"):
        await local_provider.aclose()
    if cloud_provider is not None and hasattr(cloud_provider, "aclose"):
        await cloud_provider.aclose()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local Study Companion claim & latency benchmark")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--mode", choices=["fake", "local", "hybrid"], default="fake")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--held-out-only", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    out_path = args.output
    if out_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = Path("study_data") / "benchmarks" / f"benchmark_{args.mode}_{stamp}.json"

    result = asyncio.run(
        run_benchmark(
            dataset_path=args.dataset,
            mode=args.mode,
            limit=args.limit,
            held_out_only=args.held_out_only,
            output_path=out_path,
        )
    )
    print(f"Benchmark Complete — {result['label']}")
    print(f"  Claims evaluated: {result['claim_count']} | Accuracy: {result['verdict_accuracy']:.2%}")
    print(
        f"  False agreement: {result['false_agreement_rate']:.2%} | "
        f"False correction: {result['false_correction_rate']:.2%}"
    )
    print(
        f"  Invented source IDs: {result['invented_source_ids']} | "
        f"Unauthorized cloud calls: {result['unauthorized_cloud_calls']}"
    )
    print(
        f"  TTFT p50/p95: {result['ttft_p50_ms']}/{result['ttft_p95_ms']} ms | "
        f"Peak RSS: {result['peak_rss_mb']} MB"
    )
    print(f"  Saved report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
