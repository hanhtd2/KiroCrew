"""Shell text reader: the variable-value spellings the local-assignment resolver reads.

A ``$VAR`` whose value the command computes or transforms has no literal to carry
forward, so :func:`kiro_crew.security.shell_normalizer._resolve_local_assignments`
reads it through the helpers here: the protected program name a substitution could
produce, and the parameter-transform and indirect-use spellings that expand to a
tracked value. ``shell_normalizer`` reads them and re-exports every name; this module
imports only the layers below it.
"""

from __future__ import annotations

import re

from .call_views import once_per_call
from .shell_normalizer_walk import _VAR_USE_RE, _shell_quote_walk
from .vocabulary import _KILL_BY_NAME_PROGRAMS, _SELF_NAME_RE


def _protected_name_in_substitution(tokens: "list[str]", start: int) -> str:
    """The protected program name a substitution starting at *start* could produce.

    Scans forward until the substitution closes (``shlex`` splits it across tokens
    because it splits on whitespace only) and returns the product name, or a
    by-name kill program, if either appears inside it.  Returns "" when neither does.

    The depth is read from the shared quote-aware walk, with the quote state
    carried ACROSS tokens because ``shlex`` splits on whitespace and a quoted word
    can span one. A private ``str.count`` walk closed the substitution at a QUOTED
    ``)`` and stopped scanning there, so a name hidden after it was never seen --
    an UNDER-deny for this rule, not the over-deny a previous audit of this line
    recorded.
    """
    depth = 0
    state = 0
    ansi = False
    for token in tokens[start:]:
        walk = _shell_quote_walk(token, state=state, ansi=ansi)
        depth += walk.paren_delta
        state, ansi = walk.end_state, walk.end_ansi
        m = _SELF_NAME_RE.search(token)
        if m:
            return m.group(0)
        for verb in _KILL_BY_NAME_PROGRAMS:
            if verb in token:
                return verb
        if depth <= 0 and state == 0 and token is not tokens[start]:
            break
    return ""


# ``${VAR:0}`` / ``${VAR^^}`` / ``${VAR/x/y}`` and friends TRANSFORM a variable's own
# value.  The ``:-``/``:+``/``:=``/``:?`` default forms are deliberately NOT matched here --
# those carry a literal of their own and are handled by ``_resolve_param_defaults``.
_PARAM_TRANSFORM_RE = re.compile(r"\$\{([A-Za-z_]\w*)(?::(?![-+=?])[^}]*|[#%^,/@][^}]*)\}")


# ``${!VAR}`` expands to the value of the variable NAMED by ``VAR`` -- one more hop
# than ``${VAR}``, through the same table.
_INDIRECT_VAR_USE_RE = re.compile(r"\$\{!([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_variable_uses(token: str, values: "dict[str, str]") -> str:
    """Expand ``$NAME`` / ``${NAME}`` in *token* from *values*, preserving an escape.

    A use written ``\\$NAME`` keeps a backslash in front of the value. Without it the
    substitution would leave ``\\`` directly before a value that starts with ``t``,
    ``n``, ``r``, ``v`` or ``f``, and the later printf-escape decode would eat those two
    characters (``\\token`` -> a tab and ``oken``). Keeping the escape leaves the value
    word intact for the structural readers.
    """

    def expand(pattern, text: str, lookup) -> str:
        def replace(match) -> str:
            value = lookup(match)
            if match.start() and text[match.start() - 1] == "\\":
                return "\\" + value
            return value

        return pattern.sub(replace, text)

    token = expand(_PARAM_TRANSFORM_RE, token, lambda m: values.get(m.group(1), m.group(0)))
    token = expand(
        _INDIRECT_VAR_USE_RE,
        token,
        lambda m: values.get(values.get(m.group(1), ""), m.group(0)),
    )
    return expand(_VAR_USE_RE, token, lambda m: values.get(m.group(1) or m.group(2), m.group(0)))


@once_per_call()
def _mint_verb_in_suffix(joined: str) -> bool:
    """Main's mint read of an assignment's whole suffix, for a frame that is not padded."""
    from . import _submodule  # the reader imports this module

    reader = _submodule("shell_normalizer")
    for body in reader._substitution_bodies(joined):
        if any(reader._is_mint_verb(word) for word in body.split()):
            return True
    return False


@once_per_call()
def _mint_verb_in_text(joined: str) -> bool:
    """True if *joined* -- a raw assignment value -- computes the credential-minting verb;
    the per-call memo of :func:`shell_normalizer_glue._minting_names`.

    Pure in its text, so a repeat read is the same answer. A chain of assignments whose
    values repeat shares its value text; without the memo each frame reads each value again.
    """
    from . import _submodule  # the reader imports this module

    return _submodule("shell_normalizer")._value_mints_verb(joined)
