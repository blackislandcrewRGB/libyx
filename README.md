# Libyx

Translate EPUB books and PDFs into your own language with AI, on your own
computer and with your own API key.

You drop in a book, choose a model and a language, and get back an EPUB that
keeps the book's structure and opens in any e-reader. There is no Libyx server
and no Libyx account: the text goes straight from your computer to the AI
provider you choose, or to a model you run yourself.

**Download the finished app for macOS and Windows at [libyx.app](https://libyx.app).**

![Libyx](website/assets/screenshot.png)

## What it does

- Translates EPUBs, PDFs and collected web articles.
- Works with Anthropic, OpenAI, Google Gemini, Mistral, DeepSeek, OpenRouter
  and any OpenAI-compatible endpoint, including local ones.
- Shows an estimated cost before you start.
- Can send the work as a batch, which most providers bill at half price.
- Builds a glossary so names and terms stay the same through the book.
- Resumes after an interruption without paying twice for finished chapters.
- Makes bilingual editions, and lets you compare and edit the result.

## Privacy

Your books, translations and API keys stay on your computer. Only the text to be
translated is sent, and only to the provider you chose. Details:
[PRIVACY.md](PRIVACY.md).

You are responsible for having the right to translate the books you use.

## How it is built

| Folder | Contents |
|---|---|
| `app/`, `cli/` | The translation pipeline, in Python |
| `src/`, `index.html` | The interface, in TypeScript |
| `src-tauri/` | The desktop shell, in Rust ([Tauri 2](https://tauri.app)) |
| `tests/` | The Python test suite |
| `dev/` | Runs the interface in a browser with invented data |
| `scripts/` | Build, checks and measurements |
| `website/`, `workers/` | libyx.app and its provider status feed |

The Python part is packaged with PyInstaller and shipped inside the app, so
people who use Libyx do not need Python.

## Build and test

You need Python 3.12, Node.js 24, Rust (stable) and, on macOS, the Xcode command
line tools.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,package]"
npm ci
npm run verify
```

`npm run verify` runs every check: types, interface texts, Python tests and Rust
tests. On Windows the interpreter is `.venv\Scripts\python.exe`.

To build the app on macOS:

```bash
source .venv/bin/activate
bash scripts/build_app.sh
```

The app ends up in `src-tauri/target/release/bundle/macos/`. Without an Apple
certificate it is not notarized, so macOS warns the first time you open it. On
Windows, run `pwsh -File scripts\build_app.ps1`.

`npm run tauri build` on its own gives an app without the Python part, which
cannot translate anything.

## About this repository

Development happens in a private repository, and each release is copied here as
one commit. That is why the history is short. Comments in the code sometimes
point to `D-123` or a file under `docs/`: those are internal notes that are not
published. The comment next to the reference is meant to be enough on its own.

Found a bug or have an idea? See [CONTRIBUTING.md](CONTRIBUTING.md). Security
problems: [SECURITY.md](SECURITY.md).

## Licence

Copyright © 2026 the Libyx authors.

Libyx is free software under the [GNU Affero General Public License](LICENSE),
version 3 or, at your option, any later version. In short: you may use, change
and share it, but if you distribute a changed version, or let others use one
over a network, you must offer them its source code under the same licence. It
comes without any warranty.

The licence covers the code. It does not give permission to use the name Libyx
or the Libyx icon for another product. If you publish your own version, give it
another name and icon, and change `identifier`, the updater `endpoints` and
`pubkey` in `src-tauri/tauri.conf.json`, so that it does not receive Libyx's
updates.

Work by others that Libyx builds on is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
