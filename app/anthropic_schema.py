"""Native structured outputs for the Claude models that refuse a forced tool.

A schema used to reach Anthropic as a single tool plus a `tool_choice` forcing
it — litellm does that in realtime, `batch_schema.py` mirrors it in the queue.
Sonnet 5.5 and the 5.6 pair answer that with 400 `tool_choice: type "tool" and
"any" are not supported for this model` (measured 2026-12-22), so every glossary
call on them died. They take the schema as `output_config.format` instead and
answer with the JSON as ordinary text.

Named per model rather than switched for all of Claude: the older models'
forced-tool request is what the glossary was measured on, and it still works.
"""

from __future__ import annotations

# Haiku 5.5 and everything older accept the forced tool (measured 2026-12-22).
_ANTHROPIC_REFUSES_FORCED_TOOL: frozenset[str] = frozenset({
    "claude-sonnet-5-5", "claude-opus-5-6", "claude-sonnet-5-6",
})

# The only keywords carried over. Anthropic refuses the numeric and length
# constraints, and `default` says nothing a grammar can enforce; pydantic still
# validates the answer against the original model, so nothing is lost.
_KEPT_KEYWORDS = ("$ref", "type", "enum", "const", "description", "title", "required")


def refuses_forced_tool(model: str) -> bool:
    """True for a native Claude id that 400s on a forced `tool_choice`."""
    bare = (model or "").strip().lower().removeprefix("anthropic/")
    return bare in _ANTHROPIC_REFUSES_FORCED_TOOL


def _is_free_map(node: dict) -> bool:
    return isinstance(node.get("additionalProperties"), dict)


def _strict(node: dict, path: str) -> dict:
    out = {k: node[k] for k in _KEPT_KEYWORDS if k in node}
    for key in ("anyOf", "oneOf", "allOf"):
        if key in node:
            # Anthropic has no oneOf; anyOf is the same set of legal answers.
            out["anyOf" if key == "oneOf" else key] = [
                _strict(option, f"{path}.{key}") for option in node[key]]
    if "$defs" in node:
        out["$defs"] = {k: _strict(v, f"$defs.{k}") for k, v in node["$defs"].items()}
    if "items" in node:
        out["items"] = _strict(node["items"], f"{path}[]")
    if node.get("type") == "object" or "properties" in node:
        if _is_free_map(node):
            # An open-ended map cannot be expressed: closing it would make the
            # field come back empty, with no error anywhere.
            raise ValueError(
                f"schema field {path or '(root)'} is a free-form map, which "
                "Anthropic's structured outputs cannot express")
        required = node.get("required") or ()
        out["type"] = "object"
        # An OPTIONAL free-form map is left out instead: the only two are
        # `Glossary.extracted_by` and `.user_authored`, bookkeeping Libyx stamps
        # itself and never asks a model for. Their defaults apply.
        out["properties"] = {k: _strict(v, f"{path}.{k}".lstrip("."))
                             for k, v in (node.get("properties") or {}).items()
                             if k in required or not _is_free_map(v)}
        out["additionalProperties"] = False
    return out


def output_format(schema: dict) -> dict:
    """`output_config.format` for a pydantic-generated JSON schema."""
    return {"type": "json_schema", "schema": _strict({"type": "object", **schema}, "")}
