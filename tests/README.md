# Tests

Regression tests for the malformed-XML recovery cascade and the
hot-fix script. No LLM calls — these exercise just the parser logic in
`app/translator.py` and the helpers in `tools/patch_untranslated_blocks.py`.

## Setup

```sh
pip install -r requirements-dev.txt
```

## Run

From the repo root:

```sh
pytest tests/ -v
```

`pyproject.toml` declares `pythonpath=["."]` and `testpaths=["tests"]`, so
no `PYTHONPATH` env var or `python3 -m` prefix is required. A bare
`pytest` (no args) discovers the suite too.

Run a single test:

```sh
pytest tests/test_malformed_xml_recovery.py::test_well_formed_input_uses_strict_parse_not_recover -v
```

If you don't have `pytest` installed and don't want to install it:

```sh
python3 -c "
import importlib.util, sys
sys.path.insert(0, '.')
spec = importlib.util.spec_from_file_location('t', 'tests/test_malformed_xml_recovery.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for name in dir(m):
    if name.startswith('test_'):
        try: getattr(m, name)(); print(f'PASS  {name}')
        except AssertionError as e: print(f'FAIL  {name}: {e}')
"
```

## What's tested

### `test_malformed_xml_recovery.py` — the strict/recover cascade

Covers the three-tier cascade in `_try_apply_translation`:

1. **`test_well_formed_input_uses_strict_parse_not_recover`** — negative
   test. Asserts that on well-formed input the strict parse succeeds and
   `_set_inner_html_recover` is *never invoked*. Protects the hot path
   (99%+ of blocks) from accidental refactor regressions that would
   silently degrade performance.

2. **`test_unclosed_span_strict_fails_recover_succeeds`** — the actual bug
   reproduction. Mistral Large produced unclosed `<span>` for drop-cap-
   heavy paragraphs in `work/<book id>/output.epub`; strict parse
   rejected, leaving two chapters in English. This test confirms recover-
   mode salvages every character of translated text.

3. **`test_recover_rejects_block_element_in_inline_context`** — guard
   against recover-mode happily producing `<p>` inside `<p>` (or `<div>`
   mid-`<span>`). Spec-invalid; must escalate to self-correcting LLM
   retry instead.

4. **`test_strict_parse_unchanged_for_clean_inputs`** — backstop for the
   refactor that extracted `_build_wrap_str` / `_apply_wrap_children`
   helpers. Confirms straightforward inline shapes still parse strict.

### `test_patch_untranslated_blocks.py` — hot-fix script robustness

Covers `tools.patch_untranslated_blocks._is_readable_epub` against the
exact crash surface that motivated the robustness fix (a half-written
`_patched.epub` left behind by a previous crashed run blocking
subsequent runs):

1. Empty file (zero bytes) → unreadable.
2. Non-zip bytes → unreadable.
3. Valid zip without EPUB structure (the `KeyError: "There is no item
   named 'EPUB/toc.ncx'"` shape) → unreadable.
4. Completely empty zip → unreadable.
5. Real EPUB from `work/` (positive backstop). Skipped if no `work/`
   exists.

## Adding new tests

Tests in this directory must:
- Run without network access (no LLM calls, no Redis).
- Run without setup beyond `pip install -r requirements-dev.txt`.
- Have a docstring naming what regression it guards against.
