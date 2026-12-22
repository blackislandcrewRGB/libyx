"""CLI for preview_chapter_job — translate one chapter as a sanity check.

Usage examples:

    # Run a preview for an epub_id already in the work dir:
    python -m cli.preview_chapter <epub_id> --language Swedish

    # All toggles on:
    python -m cli.preview_chapter <epub_id> --language Swedish \\
        --glossary --voice-analysis --polish

    # Discard the preview dir for an epub (no translation):
    python -m cli.preview_chapter --discard <epub_id>

The --discard switch is a flag, not a subcommand, so the positional
epub_id is always required.

The script reuses the production state DB so the sidecar (if running)
can observe the job.  Do not run this while the sidecar has a job
active for the same epub_id — the concurrency guard will reject it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import sys
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("cli.preview_chapter")


async def _discard(epub_id: str, db_path: str) -> int:
    from app.job_runner import JobRunner
    from app.storage import book_paths

    runner = JobRunner(db_path)
    await runner.start()
    try:
        paths = book_paths(epub_id)
        preview_dir = paths.preview_root
        if preview_dir.exists():
            shutil.rmtree(preview_dir)
            logger.info("discarded preview dir: %s", preview_dir)
            return 0
        else:
            logger.warning("no preview dir found for epub_id=%s", epub_id)
            return 1
    finally:
        await runner.stop()


async def _run_preview(args: argparse.Namespace, db_path: str) -> int:
    from app.job_runner import JobRunner
    from app.jobs import preview_chapter_job
    from app.storage import book_paths

    epub_id = args.epub_id
    paths = book_paths(epub_id)
    if not paths.source.exists():
        logger.error("source EPUB not found for epub_id=%s (expected %s)", epub_id, paths.source)
        return 1

    job_id = f"preview-cli-{epub_id[:8]}"
    runner = JobRunner(db_path)
    await runner.start()
    try:
        result = await preview_chapter_job(
            runner,
            job_id=job_id,
            epub_id=epub_id,
            target_language=args.language,
            model=args.model,
            enable_glossary=args.glossary,
            enable_voice_analysis=args.voice_analysis,
            enable_polish=args.polish,
            polish_model=args.polish_model,
            polish_intensity=args.polish_intensity,
            word_threshold=args.word_threshold,
        )
    finally:
        await runner.stop()

    print(json.dumps(result, indent=2, ensure_ascii=False))
    logger.info("preview EPUB: %s", result.get("output_path"))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--db-path",
        default=None,
        help="Override SQLite state DB path (default: app.paths.state_db_path()).",
    )

    # --discard is a flag rather than a subcommand: argparse's subparsers +
    # positional `nargs="?"` shadow each other (the positional value is parsed
    # as a subcommand name), which silently breaks the flat-mode entry point
    # advertised in this module's docstring.
    parser.add_argument("--discard", action="store_true",
                        help="Delete the preview/ dir for epub_id instead of running.")
    parser.add_argument("epub_id", help="epub_id to preview (or discard with --discard).")
    parser.add_argument("--language", "-l", default="Swedish",
                        help="Target language (default: Swedish).")
    parser.add_argument("--model", "-m", default="claude-haiku-4-5-20251001",
                        help="Translation model.")
    parser.add_argument("--glossary", action="store_true",
                        help="Enable glossary generation/reuse.")
    parser.add_argument("--voice-analysis", action="store_true",
                        help="Enable voice-analysis pass (requires --glossary).")
    parser.add_argument("--polish", action="store_true",
                        help="Enable polish pass.")
    parser.add_argument("--polish-model", default=None,
                        help="Override polish model (default: same as --model).")
    parser.add_argument("--polish-intensity", default="standard",
                        choices=["light", "standard", "thorough"],
                        help="Polish intensity (default: standard).")
    parser.add_argument("--word-threshold", type=int, default=1500,
                        help="Minimum words for chapter selection (default: 1500).")

    args = parser.parse_args()

    # Resolve DB path
    if args.db_path is None:
        from app.paths import state_db_path
        db_path = str(state_db_path())
    else:
        db_path = args.db_path

    if args.discard:
        sys.exit(asyncio.run(_discard(args.epub_id, db_path)))
    else:
        sys.exit(asyncio.run(_run_preview(args, db_path)))


if __name__ == "__main__":
    main()
