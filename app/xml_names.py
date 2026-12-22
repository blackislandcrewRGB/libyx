"""Element names that never raise.

`etree.QName(el).localname` validates the tag string and raises ValueError on
one that is not a legal XML name. A strict parse never produces such a tag,
but `XMLParser(recover=True)` does: it keeps an unbound or empty prefix as the
literal tag, so a model reply carrying `<:>` or `<a:b>` yields elements whose
`.tag` is `':'` or `'a:b'`. One such paragraph raised out of a link check
during batch finalize and failed an entire paid book (D-723,
docs/BATCH_FINALIZE_USER_REPORT_INVESTIGATION.md).

Use `local_name` wherever the tree came from a recovering parse — which is
every tree built from a model's reply.
"""
from __future__ import annotations


def local_name(el) -> str:
    """The element's tag without its namespace; `""` for a comment, a
    processing instruction, or a tag carrying an unbound prefix.

    An illegal tag is not an error here: `':'` simply matches no tag rule,
    which is the truth about it.
    """
    tag = getattr(el, "tag", None)
    if not isinstance(tag, str):
        return ""
    if tag.startswith("{"):
        tag = tag.rpartition("}")[2]
    # A bound prefix never reaches `.tag` — lxml stores it as `{namespace}`.
    # A colon left in the string is therefore an UNBOUND prefix the recovering
    # parser kept verbatim: not `<b>` behind a prefix but garbage, and reading
    # `a:b` as `b` would count it as bold.
    return "" if ":" in tag else tag
