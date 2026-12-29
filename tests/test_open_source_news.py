"""The open-source announcement (D-738): seen once after the update, with a way there."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "index.html").read_text(encoding="utf-8")
MAIN_TS = (ROOT / "src/main.ts").read_text(encoding="utf-8")
REPO = "https://github.com/blackislandcrewRGB/libyx"


def test_the_window_leads_with_open_source_and_its_button_opens_the_repository() -> None:
    dialog = HTML[HTML.index('<dialog id="whats-new-modal"'):]
    dialog = dialog[:dialog.index("</dialog>")]
    assert dialog.index("whatsNew.openSource.title") < dialog.index("whatsNew.also")
    assert 'id="whats-new-source"' in dialog
    handler = MAIN_TS[MAIN_TS.index('$("whats-new-source")'):][:200]
    assert f'openUrl("{REPO}")' in handler


def test_the_new_copy_has_a_new_revision() -> None:
    """The flag name carries the revision; without a bump nobody sees it again."""
    assert int(re.search(r"WHATS_NEW_REVISION = (\d+)", MAIN_TS).group(1)) >= 2


def test_update_notes_get_links_without_ever_becoming_markup() -> None:
    body = MAIN_TS[MAIN_TS.index("function fillWithLinks"):]
    body = body[:body.index("\n}\n")]
    assert "innerHTML" not in body and "createTextNode" in body
    assert "fillWithLinks(updateDialogNotes, notes)" in MAIN_TS


def test_every_line_of_the_window_exists_in_english() -> None:
    en = json.loads((ROOT / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    assert {k for k in re.findall(r'data-i18n="(whatsNew\.[^"]+)"', HTML)} == {
        k for k in en if k.startswith("whatsNew.")}
