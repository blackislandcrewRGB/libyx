"""Empirical verification of Anthropic batch response cache field presence.

Submits a 1-chapter batch using the production _submit_anthropic path,
polls until complete, then dumps all usage fields from the result.

Usage:
    cd <repo root>
    .venv/bin/python scripts/verify_anthropic_batch_cache.py

Reads the Anthropic key from $ANTHROPIC_API_KEY first, then falls back to
api_keys.json (see docs/API_KEY_STORAGE.md). Writes findings to
docs/ANTHROPIC_BATCH_CACHE_VERIFICATION.md.
"""

import sys
import os
import time
import json
import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.batch_providers import (
    _submit_anthropic,
    _check_anthropic,
    _fetch_anthropic,
    STATUS_COMPLETED,
    STATUS_FAILED,
)
from app.paths import work_dir

# Minimal chapter: one sentence, same shape jobs.py passes to batch_providers.
TEST_CHAPTERS = [
    {
        "chapter_id": "test_chapter_001.xhtml",
        "marked_text": "⟦P0⟧Hello, world. This is a test sentence for batch API verification.⟦/P0⟧",
    }
]

TARGET_LANGUAGE = "Swedish"
MODEL = "claude-haiku-4-5-20251001"  # cheapest model, minimize cost
POLL_INTERVAL_S = 20
MAX_WAIT_S = 600  # 10 minutes max for a 1-request batch


def get_key() -> str:
    """Read the Anthropic key from $ANTHROPIC_API_KEY, falling back to api_keys.json.

    See docs/API_KEY_STORAGE.md for the canonical file location and format.
    """
    env_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if env_key:
        return env_key

    keys_path = work_dir() / "api_keys.json"
    if keys_path.exists():
        try:
            data = json.loads(keys_path.read_text(encoding="utf-8"))
            key = str(data.get("anthropic", "")).strip()
            if key:
                return key
        except (OSError, json.JSONDecodeError) as e:
            sys.exit(f"ERROR: failed to read {keys_path}: {e}")

    sys.exit(
        "ERROR: No Anthropic key available. Either set $ANTHROPIC_API_KEY or save "
        f"a key in {keys_path} (see docs/API_KEY_STORAGE.md)."
    )


def main() -> None:
    api_key = get_key()
    print(f"[verify] Using Anthropic key: {api_key[:12]}…")
    print(f"[verify] Model: {MODEL}")
    print(f"[verify] Submitting 1-chapter batch…")

    batch_id, custom_id_map = _submit_anthropic(
        model=MODEL,
        chapters=TEST_CHAPTERS,
        target_language=TARGET_LANGUAGE,
        glossary=None,
        api_key=api_key,
    )
    submitted_at = time.time()
    print(f"[verify] Batch submitted: {batch_id}")
    print(f"[verify] custom_id_map: {custom_id_map}")

    # Poll
    status = ""
    elapsed = 0.0
    while elapsed < MAX_WAIT_S:
        time.sleep(POLL_INTERVAL_S)
        elapsed = time.time() - submitted_at
        status = _check_anthropic(batch_id, api_key)
        print(f"[verify] status={status} elapsed={elapsed:.0f}s")
        if status in (STATUS_COMPLETED, STATUS_FAILED):
            break

    if status != STATUS_COMPLETED:
        sys.exit(f"ERROR: batch did not complete within {MAX_WAIT_S}s — final status={status}")

    # Fetch and inspect
    print("[verify] Fetching results…")
    result = _fetch_anthropic(batch_id, api_key)

    print(f"\n=== RESULTS ===")
    print(f"text_by_custom_id keys: {list(result.text_by_custom_id.keys())}")
    print(f"failed_custom_ids: {result.failed_custom_ids}")
    print(f"usage_records ({len(result.usage_records)} total):")
    for rec in result.usage_records:
        print(f"  custom_id={rec['custom_id']}")
        print(f"  model={rec['model']}")
        print(f"  usage fields: {json.dumps(rec['usage'], indent=4)}")

    # Analyse cache field presence
    records_with_usage = result.usage_records
    records_with_cache_read = [
        r for r in records_with_usage
        if "cache_read_input_tokens" in r["usage"]
    ]
    records_with_cache_creation = [
        r for r in records_with_usage
        if "cache_creation_input_tokens" in r["usage"]
    ]

    cache_read_present = len(records_with_cache_read) > 0
    cache_creation_present = len(records_with_cache_creation) > 0

    print(f"\n=== CACHE FIELD ANALYSIS ===")
    print(f"Total results with usage: {len(records_with_usage)}")
    print(f"Results with cache_read_input_tokens: {len(records_with_cache_read)}")
    print(f"Results with cache_creation_input_tokens: {len(records_with_cache_creation)}")
    print(f"cache_read_input_tokens present: {cache_read_present}")
    print(f"cache_creation_input_tokens present: {cache_creation_present}")

    # Raw result dump for the doc
    raw_usage_json = json.dumps(
        [r["usage"] for r in records_with_usage], indent=2
    )

    # Write findings doc
    doc_path = Path(__file__).parent.parent / "docs" / "ANTHROPIC_BATCH_CACHE_VERIFICATION.md"
    date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    duration_s = time.time() - submitted_at

    finding_status = "PRESENT" if (cache_read_present or cache_creation_present) else "ABSENT"

    doc_content = f"""# Anthropic Batch Cache Field Verification

**Date:** {date_str}
**Batch ID:** `{batch_id}`
**Model:** `{MODEL}`
**Chapters submitted:** 1
**Batch duration:** {duration_s:.0f}s
**Status:** Empirical — real Anthropic batch submitted.

---

## What was tested

Submitted a 1-chapter batch via the production `_submit_anthropic` path in
`app/batch_providers.py`. The system prompt was padded via `_pad_system_prompt_for_cache`
and a `cache_control: ephemeral, ttl: 1h` block was applied (standard production path).
Model: `{MODEL}`.

## Result: cache fields are **{finding_status}**

### Raw usage fields from batch results

```json
{raw_usage_json}
```

### Summary

| Field | Present in results? |
|-------|---------------------|
| `input_tokens` | {"Yes" if any("input_tokens" in r["usage"] for r in records_with_usage) else "No"} |
| `output_tokens` | {"Yes" if any("output_tokens" in r["usage"] for r in records_with_usage) else "No"} |
| `cache_read_input_tokens` | {"Yes — " + str(len(records_with_cache_read)) + " of " + str(len(records_with_usage)) + " results" if cache_read_present else "No — absent on all results"} |
| `cache_creation_input_tokens` | {"Yes — " + str(len(records_with_cache_creation)) + " of " + str(len(records_with_usage)) + " results" if cache_creation_present else "No — absent on all results"} |

## Interpretation

{"Cache fields ARE present on Anthropic batch responses. The `_fetch_anthropic` code paths at lines 708–714 in `batch_providers.py` that read `cache_read_input_tokens` and `cache_creation_input_tokens` via `getattr(usage, ...)` will receive real values. The canary warning at line 742 will NOT fire on production batches. Cost-savings reporting will be accurate." if (cache_read_present or cache_creation_present) else """Cache fields are ABSENT on Anthropic batch responses. This matches the known Anthropic limitation documented in the source code comment at `batch_providers.py:706`:

> "Cache fields are usually absent on Anthropic batch responses but we copy them through if the SDK happens to expose them."

**Implications:**
- `_fetch_anthropic` handles this correctly via `getattr(usage, 'cache_read_input_tokens', None)` — no crash.
- The canary warning at `batch_providers.py:742` will fire on every production batch: `"Anthropic batch missing cache_read_input_tokens on all N results"`.
- This warning is expected, not a regression. Cost-savings reporting will show 0 cache savings for batch jobs.
- The `_poll_loop` and `finalize_batch_job` code paths do NOT need to assume cache field presence.
- No code changes are needed before Phase 1 implementation proceeds."""}

## Code paths affected

- `app/batch_providers.py:706–714` — cache field extraction (handles absent fields correctly)
- `app/batch_providers.py:742–748` — canary warning ({"will NOT fire" if (cache_read_present or cache_creation_present) else "WILL fire — expected"})
- `app/usage_aggregator.py` — `record_batch_usage`: receives `usage_records` from `BatchFetchResult`; cache fields forwarded if present

## Decision for Phase 1

{"Cache fields present: proceed with Phase 1 as designed. No adjustments needed." if (cache_read_present or cache_creation_present) else "Cache fields absent: proceed with Phase 1 as designed. The canary warning is expected behavior, not a bug. No code adjustments needed before `_poll_loop` implementation."}
"""

    doc_path.write_text(doc_content, encoding="utf-8")
    print(f"\n[verify] Findings written to: {doc_path}")
    print(f"[verify] Cache field status: {finding_status}")
    print("[verify] Done.")


if __name__ == "__main__":
    main()
