# Real excerpts, captured 2026-09-04

Cut from the live pages, not written by hand. Each one is the smallest slice
that still carries what the matcher in `workers/status/src/index.js` reads —
small enough to read in a diff, real enough that a test against it is a test
against the vendor's actual markup.

| File | What it proves |
|---|---|
| `anthropic_components.json` | Statuspage v2, one component for the whole API |
| `openai_components.json` | `Batch` and `Chat Completions` as separate components — and `Login` present twice, which is why the matcher is exact-name and not substring |
| `mistral_root.html` | the state is a Tailwind class (`bg-green-500`) beside `aria-label="Service …"`, the most fragile matcher of the six |
| `openrouter_root.html` | the state is a literal word in a `<span>` |
| `deepseek_root.html` | no components at all — one global sentence |

Re-capture with `curl` against the hosts in
`docs/PROVIDER_STATUS_INVESTIGATION.md` §0a when a matcher needs re-checking.
A fixture that no longer matches the live page is the *point*: it is how a
vendor restyle becomes a red test instead of a silent `unknown` in production.
