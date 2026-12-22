# website/

Static landing page for [libyx.app](https://libyx.app). No build tooling — just HTML, CSS, and assets.

## Structure

```
website/
  index.html          Main landing page
  privacy.html        Privacy Policy (converted from PRIVACY.md)
  terms.html          Terms of Use (converted from TERMS.md)
  style.css           Shared stylesheet — CSS custom properties, mobile-first
  assets/
    libyx-icon.svg    SVG master icon (source of truth)
    favicon.ico       Multi-size favicon (16+32+48px)
    favicon-32x32.png
    apple-touch-icon.png  (180px, for iOS home screen)
    screenshot-placeholder.svg  Placeholder — replace with real screenshot
  README.md           This file
```

## Preview locally

Open `index.html` directly in a browser, or serve it with Python for correct MIME types:

```bash
cd website
python3 -m http.server 8000
# then open http://localhost:8000
```

## Deployment

Deployed to Cloudflare Pages — project `libyx-desktop`, live at [libyx.app](https://libyx.app).

To deploy a new version after editing files in `website/`:

```bash
npx wrangler pages deploy website/ --project-name libyx-desktop --branch main
```

The site is fully static — no server-side logic, no build step required.

## Pending items

- **Screenshot**: `assets/screenshot.png` is the live app screenshot used in `index.html`. Re-capture it whenever the app UI changes meaningfully (e.g. new default model, new controls) so it doesn't drift from the shipped app.
- **Model names / pricing**: `guide.html` lists model names and a pricing table. Keep these in sync with the app's model set (`app/pricing.py` is authoritative). The default translation model is Claude Sonnet 4.6; the default voice/style-analysis model is Claude Opus 4.8.
- **Download URLs**: Download links and the version number in `index.html` are filled in at runtime from `/updates/latest.json` (deployed by CI on every release), with static fallbacks baked into the HTML. Bump the fallbacks when a new version ships.
- **PRIVACY / TERMS sync**: `privacy.html` and `terms.html` are manual HTML conversions of `PRIVACY.md` and `TERMS.md`. If either markdown source changes, re-sync the HTML by hand.
