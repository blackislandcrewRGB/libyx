#!/usr/bin/env python3
"""H13 Mistral runtime-verification — TIMEOUT_EXCEEDED → finalize absorbs partial results.

Submits a batch large enough that some requests expire, waits for TIMEOUT_EXCEEDED,
then calls our own fetch_batch_results to confirm partial results are absorbed.

Usage:
    .venv/bin/python scripts/verify_mistral_timeout.py --key sk-...
    .venv/bin/python scripts/verify_mistral_timeout.py        # reads MISTRAL_API_KEY env var

    # Resume polling an already-submitted job:
    .venv/bin/python scripts/verify_mistral_timeout.py --key sk-... --job-id batch_abc123

Note on timeout:
    Mistral's minimum accepted timeout_hours is 1. With 300 requests at
    mistral-small-latest the batch typically doesn't complete in 1h, giving us
    succeeded_requests > 0 before the cutoff — exactly what H13 needs to verify.
    If Mistral rejects timeout_hours=1, try 2.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.batch_providers import fetch_batch_results

MODEL = "mistral-small-latest"
DEFAULT_TIMEOUT_HOURS = 1
DEFAULT_NUM_REQUESTS = 300

_PROMPT = (
    "Translate the following English passage into Swedish. Preserve all formatting "
    "and produce a natural, idiomatic translation.\n\n"
    "The history of computing spans decades of rapid innovation. From the earliest "
    "mechanical calculators to modern neural networks, each generation of technology "
    "built upon the discoveries of the last. The invention of the transistor in 1947 "
    "fundamentally changed what was possible, enabling the miniaturisation that would "
    "eventually give rise to personal computers, mobile devices, and the global internet. "
    "Today's chips contain billions of transistors etched onto silicon no larger than a "
    "fingernail — a feat that would have seemed impossible to the engineers of the 1950s."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key", default=os.environ.get("MISTRAL_API_KEY", ""),
                        help="Mistral API key (default: $MISTRAL_API_KEY)")
    parser.add_argument("--timeout-hours", type=float, default=DEFAULT_TIMEOUT_HOURS,
                        help="Batch timeout in hours (default: 1)")
    parser.add_argument("--num-requests", type=int, default=DEFAULT_NUM_REQUESTS,
                        help="Number of requests in the batch (default: 300)")
    parser.add_argument("--job-id", default="",
                        help="Resume polling an already-submitted job, skip submission")
    args = parser.parse_args()

    if not args.key:
        sys.exit("ERROR: pass --key or set MISTRAL_API_KEY")

    try:
        from mistralai import Mistral
    except ImportError:
        sys.exit("ERROR: mistralai not installed in this venv — run: pip install mistralai")

    client = Mistral(api_key=args.key)

    job_id = args.job_id or _submit(client, args.num_requests, args.timeout_hours)
    _poll_and_verify(client, args.key, job_id)


def _submit(client, n: int, timeout_hours: float) -> str:
    print(f"Building {n} requests (model={MODEL}, timeout={timeout_hours}h) …")

    lines = [
        json.dumps({
            "custom_id": f"req-{i:04d}",
            "body": {
                "model": MODEL,
                "max_tokens": 512,
                "messages": [{"role": "user", "content": _PROMPT}],
            },
        })
        for i in range(n)
    ]
    payload = "\n".join(lines).encode()

    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
        tmp.write(payload)
        tmp_path = tmp.name

    print(f"Uploading {len(payload):,} bytes …")
    try:
        with open(tmp_path, "rb") as f:
            uploaded = client.files.upload(
                file={"file_name": "h13-verify.jsonl", "content": f},
                purpose="batch",
            )
    finally:
        os.unlink(tmp_path)

    print(f"File uploaded: {uploaded.id}")

    job = client.batch.jobs.create(
        model=MODEL,
        input_files=[uploaded.id],
        endpoint="/v1/chat/completions",
        metadata={"purpose": "h13-verification"},
        timeout_hours=timeout_hours,
    )

    print(f"\nJob submitted : {job.id}")
    print(f"Resume command: .venv/bin/python scripts/verify_mistral_timeout.py "
          f"--key $MISTRAL_API_KEY --job-id {job.id}\n")
    return job.id


def _poll_and_verify(client, key: str, job_id: str) -> None:
    _TERMINAL = {"SUCCESS", "FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"}

    print(f"Polling {job_id} every 30s …")
    while True:
        job = client.batch.jobs.get(job_id=job_id)
        status = job.status
        succeeded = getattr(job, "succeeded_requests", "?")
        total = getattr(job, "total_requests", "?")
        print(f"  {time.strftime('%H:%M:%S')}  status={status}  "
              f"succeeded={succeeded}/{total}")

        if status in _TERMINAL:
            break
        time.sleep(30)

    print(f"\nTerminal status: {status}\n")

    if status == "TIMEOUT_EXCEEDED":
        _verify_fetch(client, key, job_id)
    elif status == "SUCCESS":
        print("Batch finished before timeout — no partial results to verify.")
        print("Increase --num-requests or decrease --timeout-hours and retry.")
    else:
        print(f"Unexpected terminal status ({status}) — manual inspection needed.")
        _dump_job_attrs(client, job_id)


def _verify_fetch(client, key: str, job_id: str) -> None:
    print("--- Testing fetch_batch_results ---")
    result = fetch_batch_results("mistral", job_id, key)

    print(f"  texts absorbed : {len(result.text_by_custom_id)}")
    print(f"  failed_count   : {result.failed_count}")
    print(f"  truncated_count: {result.truncated_count}")
    if result.usage_records:
        print(f"  usage_records  : {len(result.usage_records)}")

    if result.text_by_custom_id:
        sample_key = next(iter(result.text_by_custom_id))
        sample_val = result.text_by_custom_id[sample_key][:100]
        print(f"\n  sample ({sample_key}): {sample_val!r}")
        print("\nPASS — partial results absorbed. H13 Mistral path is release-verified.")
    else:
        print("\nFAIL — 0 texts returned despite TIMEOUT_EXCEEDED.")
        print("  Raw job attributes:")
        _dump_job_attrs(client, job_id)
        print("\nNext step: report back — the Mistral STATUS_EXPIRED routing should be "
              "reverted to STATUS_FAILED until the fetch path is confirmed.")


def _dump_job_attrs(client, job_id: str) -> None:
    job = client.batch.jobs.get(job_id=job_id)
    for attr in ("outputs", "results", "output_file", "output_file_id",
                 "error_file", "error_file_id", "succeeded_requests",
                 "failed_requests", "total_requests"):
        val = getattr(job, attr, "<absent>")
        if val != "<absent>":
            print(f"    job.{attr} = {val!r}")


if __name__ == "__main__":
    main()
