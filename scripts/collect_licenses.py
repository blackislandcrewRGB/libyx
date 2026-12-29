"""Write the licence texts of everything inside one finished Libyx build.

MIT, BSD, Apache-2.0, OFL and the rest ask that their notice follows every copy
that is handed out, and PyInstaller, Cargo and Vite all leave it behind. So the
build asks what it actually bundled, rather than trusting a hand-kept list
(D-737): the frozen modules for Python, `cargo metadata` for Rust, the lockfile
for npm.

A component with no text and no usable licence name FAILS the build. Run by
`build_app.sh` / `build_app.ps1` with the interpreter that ran PyInstaller:

    python scripts/collect_licenses.py --bundle dist/libyx-sidecar \
        --target aarch64-apple-darwin --out src-tauri/_internal/THIRD_PARTY_LICENSES.txt
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys
import sysconfig
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXTS = ROOT / "licenses"
_IS_TEXT = re.compile(r"licen[cs]e|copying|notice|copyright", re.I)
_NOT_TEXT = (".py", ".pyc", ".pyi", ".spdx", ".json", ".toml", ".html", ".rs", ".js", ".ts")
#: Used only for a package that ships no text. First match wins, so a dual
#: licence resolves to the one named first here.
_STANDARD = (("MIT", "MIT"), ("Apache-2.0", "Apache-2.0"), ("Apache", "Apache-2.0"),
             ("BSD-3-Clause", "BSD-3-Clause"), ("MPL-2.0", "MPL-2.0"))
#: Installed next to Libyx's own code but not somebody else's work.
_OURS = {"libyx-desktop"}


@dataclass
class Component:
    kind: str
    name: str
    version: str
    licence: str
    url: str = ""
    holder: str = ""
    texts: list[str] = field(default_factory=list)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip()


def _texts_in(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    return [_read(p) for p in sorted(folder.iterdir())
            if p.is_file() and _IS_TEXT.search(p.name) and p.suffix.lower() not in _NOT_TEXT]


def with_standard_text(c: Component) -> Component:
    """Give a component without a text the standard one for its licence name."""
    if c.texts:
        return c
    for needle, name in _STANDARD:
        if needle.lower() in c.licence.lower():
            who = c.holder or f"the {c.name} authors"
            c.texts = [f"Copyright (c) {who}\n\n" + _read(TEXTS / f"{name}.txt")]
            return c
    return c


# ── Python ──────────────────────────────────────────────────────────────────

def frozen_top_levels(bundle: Path) -> set[str]:
    """Top-level import names inside a PyInstaller onedir bundle."""
    from PyInstaller.archive.readers import CArchiveReader

    exe = next(p for p in (bundle / "libyx-sidecar", bundle / "libyx-sidecar.exe") if p.is_file())
    archive = CArchiveReader(str(exe))
    pyz = archive.open_embedded_archive(next(k for k in archive.toc if "PYZ" in k))
    names = {m.split(".")[0] for m in pyz.toc}
    return names | {p.name.split(".")[0] for p in (bundle / "_internal").iterdir()}


def python_components(tops: set[str]) -> list[Component]:
    owners = md.packages_distributions()
    out = []
    for name in sorted({d for t in tops for d in owners.get(t, [])}, key=str.lower):
        if name.lower() in _OURS:
            continue
        meta = md.metadata(name)
        licence = (meta.get("License-Expression") or meta.get("License") or "").strip()
        if not licence or len(licence) > 80:
            licence = "; ".join(c.split("::")[-1].strip() for c in meta.get_all("Classifier") or []
                                if c.startswith("License ::")) or licence[:80]
        texts = [_read(Path(str(f.locate()))) for f in md.files(name) or []
                 if _IS_TEXT.search(f.name) and Path(f.name).suffix.lower() not in _NOT_TEXT
                 and Path(str(f.locate())).is_file()]
        urls = [u.split(",", 1)[-1].strip() for u in meta.get_all("Project-URL") or []]
        out.append(Component("Python", name, md.version(name), licence,
                             meta.get("Home-page") or (urls[0] if urls else ""),
                             meta.get("Author") or "", list(dict.fromkeys(texts))))
    return out


def python_itself() -> Component:
    places = [Path(sysconfig.get_path("stdlib")) / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE.txt"]
    texts = [_read(p) for p in places if p.is_file()][:1]
    # OpenSSL, expat, libffi, zlib and the others frozen in with it.
    texts.append(_read(TEXTS / "PYTHON-INCORPORATED-SOFTWARE.txt"))
    texts.append("OpenSSL 3 is licensed under the Apache License 2.0.\n"
                 "Copyright (c) 1998-2026 The OpenSSL Project Authors\n\n" + _read(TEXTS / "Apache-2.0.txt"))
    return Component("Python", "Python and the libraries it includes", sys.version.split()[0],
                     "PSF-2.0 and others", "https://www.python.org", texts=texts)


# ── Rust ────────────────────────────────────────────────────────────────────

def shipped_crates(meta: dict) -> list[dict]:
    """Packages reachable from the root through normal dependencies."""
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    seen: set[str] = set()
    stack = [meta["resolve"]["root"]]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack += [d["pkg"] for d in nodes[cur]["deps"]
                  if any(k["kind"] is None for k in d["dep_kinds"])]
    return [p for p in meta["packages"] if p["id"] in seen]


def rust_components(target: str) -> list[Component]:
    raw = subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked",
                          "--filter-platform", target], cwd=ROOT / "src-tauri",
                         check=True, stdout=subprocess.PIPE).stdout
    out = []
    for p in sorted(shipped_crates(json.loads(raw)), key=lambda p: (p["name"], p["version"])):
        if p["name"] in _OURS:
            continue
        out.append(Component("Rust", p["name"], p["version"], p["license"] or "",
                             p["repository"] or f"https://crates.io/crates/{p['name']}",
                             ", ".join(re.sub(r"\s*<[^>]*>", "", a) for a in p["authors"]),
                             _texts_in(Path(p["manifest_path"]).parent)))
    return out


# ── npm ─────────────────────────────────────────────────────────────────────

def npm_components() -> list[Component]:
    lock = json.loads((ROOT / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    out = []
    for key, v in sorted(lock.items()):
        if not key or any(v.get(f) for f in ("dev", "optional", "devOptional", "peer")):
            continue
        out.append(Component("JavaScript", key.split("node_modules/")[-1], v["version"],
                             v.get("license", ""), f"https://www.npmjs.com/package/{key.split('node_modules/')[-1]}",
                             texts=_texts_in(ROOT / key)))
    return out


def own_components() -> list[Component]:
    """Work that lives in this repository."""
    fonts = ROOT / "src/assets/fonts"
    out = [Component("Font", p.stem.removeprefix("OFL-"), "", "OFL-1.1", texts=[_read(p)])
           for p in sorted(fonts.glob("OFL-*.txt"))]
    notices = _read(ROOT / "THIRD_PARTY_NOTICES.md")
    kepubify = re.search(r"### kepubify.*?```\n(.*?)```", notices, re.S)
    if kepubify is None:
        raise SystemExit("THIRD_PARTY_NOTICES.md lost its kepubify licence")
    out.append(Component("Included code", "kepubify", "", "MIT",
                         "https://github.com/pgaskin/kepubify", texts=[kepubify.group(1).strip()]))
    return out


# ── The file ────────────────────────────────────────────────────────────────

def render(components: list[Component]) -> str:
    """One list, then each distinct text once with the names it covers."""
    missing = [f"{c.kind} {c.name} {c.version} ({c.licence or 'no licence named'})"
               for c in components if not c.texts]
    if missing:
        raise SystemExit("No licence text for:\n  " + "\n  ".join(missing))
    covers: dict[str, list[str]] = {}
    for c in components:
        for text in c.texts:
            covers.setdefault(text, []).append(f"{c.name} {c.version}".strip())
    lines = ["Libyx is free software under the GNU Affero General Public License, version 3 or later.",
             "Source code: https://github.com/blackislandcrewRGB/libyx", "",
             "It includes the work of others, listed here. Their licence texts follow the list,",
             "and Libyx's own licence is last.", ""]
    for kind in dict.fromkeys(c.kind for c in components):
        lines += [kind, "-" * len(kind)]
        lines += [" · ".join(x for x in (f"{c.name} {c.version}".strip(), " ".join(c.licence.split()), c.url) if x)
                  for c in components if c.kind == kind]
        lines.append("")
    for text, names in covers.items():
        lines += ["=" * 78, ", ".join(dict.fromkeys(names)), "=" * 78, "", text, ""]
    lines += ["=" * 78, "Libyx", "=" * 78, "", _read(ROOT / "LICENSE"), ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    os.chdir(ROOT)
    parts = [*own_components(), python_itself(), *python_components(frozen_top_levels(a.bundle)),
             *npm_components(), *rust_components(a.target)]
    text = render([with_standard_text(c) for c in parts])
    a.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"  Licences: {len(parts)} components, {len(text) // 1024} KB -> {a.out}")


if __name__ == "__main__":
    main()
