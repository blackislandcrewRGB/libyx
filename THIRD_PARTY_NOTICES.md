# Third-party notices

Libyx itself is licensed under the GNU Affero General Public License, version 3
or later (see `LICENSE`). It contains or depends on the work of others, listed
here under their own licences.

Every built app also carries the full licence texts of what is inside it, written by
`scripts/collect_licenses.py` and shown under Settings, Open source.

## Included in this repository

### kepubify

`app/kepub.py` is a Python port of the conversion rules in
[kepubify](https://github.com/pgaskin/kepubify) (`kepub/transform.go`).

```
MIT License

Copyright (c) 2017-2026 Patrick Gaskin

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### Fonts

Fraunces and Schibsted Grotesk are licensed under the SIL Open Font License 1.1.
The full texts are next to the font files:
`src/assets/fonts/OFL-Fraunces.txt`, `src/assets/fonts/OFL-SchibstedGrotesk.txt`
and `website/assets/fonts/OFL-Fraunces.txt`.

## Installed as dependencies

Not included in this repository. They are fetched when you build Libyx, and the
finished app contains them. The lists were read from the packages' own metadata
on 2026-12-22.

### Python

| Package | Licence |
|---|---|
| aiohappyeyeballs | Python Foundation |
| aiohttp | Apache-2.0 AND MIT |
| aiosignal | Apache |
| aiosqlite | MIT |
| annotated-doc | MIT |
| annotated-types | MIT |
| anthropic | MIT |
| anyio | MIT |
| attrs | MIT |
| certifi | Mozilla Public 2.0 (MPL 2.0) |
| cffi | MIT |
| chardet | 0BSD |
| charset-normalizer | MIT |
| click | BSD |
| cryptography | Apache-2.0 OR BSD-3-Clause |
| cssselect | BSD-3-Clause |
| distro | Apache |
| docstring_parser | MIT |
| eval_type_backport | MIT |
| fastuuid | BSD |
| filelock | MIT |
| frozenlist | Apache-2.0 |
| fsspec | BSD-3-Clause |
| google-auth | Apache |
| google-genai | Apache-2.0 |
| h11 | MIT |
| hf-xet | Apache-2.0 |
| httpcore | BSD-3-Clause |
| httpx | BSD |
| huggingface_hub | Apache |
| idna | BSD-3-Clause |
| importlib_metadata | Apache |
| Jinja2 | BSD |
| jiter | MIT |
| jsonpath-python | MIT |
| jsonschema | MIT |
| jsonschema-specifications | MIT |
| litellm | MIT |
| lxml | BSD-3-Clause |
| lxml_html_clean | BSD-3-Clause |
| markdown-it-py | MIT |
| MarkupSafe | BSD-3-Clause |
| mdurl | MIT |
| mistralai | Apache-2.0 |
| multidict | Apache 2.0 |
| mypy_extensions | MIT |
| numpy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| openai | Apache |
| packaging | Apache-2.0 OR BSD-2-Clause |
| pdfminer.six | MIT |
| platformdirs | MIT |
| propcache | Apache |
| py3langid | BSD |
| pyasn1 | BSD-2-Clause |
| pyasn1_modules | BSD |
| pycparser | BSD-3-Clause |
| pydantic | MIT |
| pydantic_core | MIT |
| Pygments | BSD-2-Clause |
| python-dateutil | BSD, Apache |
| python-dotenv | BSD-3-Clause |
| PyYAML | MIT |
| readability-lxml | Apache 2.0 |
| referencing | MIT |
| regex | Apache-2.0 AND CNRI-Python |
| requests | Apache |
| rich | MIT |
| rpds-py | MIT |
| shellingham | ISC (ISCL) |
| six | MIT |
| sniffio | MIT, Apache |
| tenacity | Apache |
| tiktoken | MIT |
| tokenizers | Apache |
| tqdm | MPL-2.0 AND MIT |
| typer | MIT |
| typing-inspect | MIT |
| typing-inspection | MIT |
| typing_extensions | PSF-2.0 |
| urllib3 | MIT |
| websockets | BSD-3-Clause |
| yarl | Apache-2.0 |
| zipp | MIT |

The app is packaged with PyInstaller, which is GPL-2.0-or-later with an
exception that lets the packaged program use any licence.

### Rust

573 crates in `src-tauri/Cargo.lock`, on all platforms together. Almost all are
MIT, Apache-2.0, BSD, ISC, Zlib or Unicode-3.0. These are MPL-2.0, used
unmodified, with their source on [crates.io](https://crates.io):
`cssparser`, `cssparser-macros`, `dtoa-short`, `option-ext`, `selectors`.
`webpki-roots` and `webpki-root-certs` are CDLA-Permissive-2.0.

For the full list: `cargo metadata --format-version 1` in `src-tauri/`.

### JavaScript

`@tauri-apps/api` and its plugins (MIT or Apache-2.0) and `i18next` (MIT).
