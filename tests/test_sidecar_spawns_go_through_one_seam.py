"""Every spawn of the sidecar must be built by `sidecar::sidecar_command`.

D-667. While two EPUB backends existed, the selected one was injected into the
sidecar's environment at spawn (D-665) — and that injection lived in
`spawn_sidecar`, the long-running process, while the twenty-two one-shot
commands in `lib.rs` each built their own `Command` from
`app.shell().sidecar("libyx-sidecar")`, so each of them ran the other backend
regardless. Nothing was noisy about it: the sidecar's startup line said
`libyx`, because that process really did have the variable; the one-shot that
opened the dropped book did not.

The switch is gone (D-671). The seam stays, because the failure shape is not
about backends: anything that has to reach every sidecar process — a key, a
flag, a working directory — has one place to be added and no way to miss a
spawn. A helper cannot stop the next call site from spelling the spawn out
again, so this test does.
"""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src-tauri" / "src"

#: The one function permitted to name the sidecar binary.
SEAM = "sidecar_command"


def _rust_sources() -> list[Path]:
    return sorted(SRC.rglob("*.rs"))


def test_only_the_seam_names_the_sidecar_binary() -> None:
    offenders: list[str] = []
    for path in _rust_sources():
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r'\.sidecar\("libyx-sidecar"\)', text):
            line_no = text.count("\n", 0, match.start()) + 1
            # Walk back to the enclosing `fn` and allow only the seam.
            head = text[: match.start()]
            fns = re.findall(r"\bfn\s+(\w+)", head)
            enclosing = fns[-1] if fns else "<none>"
            if enclosing != SEAM:
                offenders.append(
                    f"{path.relative_to(SRC.parent.parent)}:{line_no} "
                    f"in fn {enclosing}()"
                )
    assert not offenders, (
        "these spawn the sidecar without going through "
        f"sidecar::{SEAM}(), so whatever that seam injects never reaches "
        "them (D-667):\n  " + "\n  ".join(offenders)
    )
