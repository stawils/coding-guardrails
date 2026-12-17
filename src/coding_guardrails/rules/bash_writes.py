"""Extract file writes hidden inside shell commands.

An agent that writes files with `cat > f <<'EOF' ... EOF` never touches the
`write`/`edit` tools, so every edit-class rule silently skips it: prerequisites
(read-before-edit) sees no edit, lint never runs, dup_write never hashes the
content, and path/sensitive-file checks only ever saw the command string.
Measured 2026-11-22: an Inkling 2 Mini worker wrote both of its files this way
and 0 of 3 edit-class rules applied (plans/2026-11-22_inkling-worker-eval.md).

This module turns a command string into the writes it performs, so the
middleware can re-check them as edit-class actions. Deliberately conservative:
it recognizes common shapes and returns nothing when unsure. A false negative
costs coverage on an exotic spelling; a false positive would block a legitimate
command, which is worse.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass

#: Redirect targets that are never real file writes.
_IGNORED_TARGETS = {
    "/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty", "/dev/zero",
    "/dev/random", "/dev/urandom",
}

#: `cat > file`, `cat >> file`, `cat <<'EOF' > file`, ...
_HEREDOC_RE = re.compile(
    r"<<-?\s*(?P<q>['\"]?)(?P<tag>[A-Za-z_][A-Za-z0-9_]*)(?P=q)"
)

#: A redirect appearing anywhere in a segment: `>`, `>>`, `&>`, `&>>` + target.
_REDIRECT_RE = re.compile(
    r"(?<![0-9<>&])(?P<op>&>>?|>>?)\s*(?P<target>\"[^\"]+\"|'[^']+'|[^\s;&|<>]+)"
)

#: Tools whose output is a file write when combined with a redirect.
_WRITER_RE = re.compile(r"\b(?:cat|tee|printf|echo)\b")

#: `tee [-a] path` (optionally with a heredoc feeding it).
_TEE_RE = re.compile(
    r"\btee\b(?P<flags>(?:\s+-[a-zA-Z]+)*)\s+(?P<target>\"[^\"]+\"|'[^']+'|[^\s;&|<]+)"
)


#: `python -c "open('f','w')..."` / `Path('f').write_text(...)` — a write whose
#: path is a literal in the code string. Content stays invisible (None).
_PYTHON_RE = re.compile(r"(?:^|[\s;&|])(?:\S*/)?(?:python[0-9.]*|py)[\s;&|]")
_PY_OPEN_RE = re.compile(
    r"""open\(\s*(?P<q>['"])(?P<path>[^'"\n]+)(?P=q)\s*,\s*['"][^'"\n]*[wax][^'"\n]*['"]"""
)
_PY_PATH_WRITE_RE = re.compile(
    r"""Path\(\s*(?P<q>['"])(?P<path>[^'"\n]+)(?P=q)\s*\)\s*\.\s*(?:write_text|write_bytes|open)\s*\("""
)

#: `echo ...` / `printf ...` — the literal argument is the written content.
_ECHO_PRINTF_RE = re.compile(r"^\s*(?:\S*/)?(?:echo|printf)\b(?P<args>.*)$")

#: `sed -i ...` flags.
_SED_INPLACE_RE = re.compile(r"^\s*(?:\S*/)?sed\b(?P<args>.*)$")


def split_shell_commands(text: str, seps: str = ";&|") -> list[str]:
    """Split on unquoted `;` `&` `|` only.

    `sed -i 's/a;b/c/' f; echo "exit:$?"` is TWO commands, and the `;` inside the
    quotes is part of the script. A plain regex split gets both wrong; the live
    probe on 2026-12-10 hit exactly this shape (agents append `; echo "exit:$?"`)
    and the projected path came out as `/tmp/probe.txt;` — a path that does not
    exist, so the write was silently reclassified as a file *creation*.
    """
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for char in text:
        if quote is not None:
            current.append(char)
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            current.append(char)
            continue
        if char in seps:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part for part in parts if part.strip()]


def _heredoc_spans(command: str) -> list[tuple[int, int]]:
    """Line-index ranges (inclusive) covered by heredoc bodies.

    A body is data, not commands: `x > y` inside `cat > f <<EOF` must not
    project a write to `y`, and a python snippet quoted in a fixture must not
    project its `open('f','w')`.
    """
    lines = command.splitlines()
    spans: list[tuple[int, int]] = []
    for match in _HEREDOC_RE.finditer(command):
        tag = match.group("tag")
        marker_line = command.count("\n", 0, match.end())
        start = marker_line + 1
        end = None
        for offset, line in enumerate(lines[start:], start=start):
            if line.strip() == tag:
                end = offset - 1
                break
        if end is None:
            end = len(lines) - 1
        if end >= start:
            spans.append((start, end))
    return spans


def _in_span(index: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= index <= end for start, end in spans)


def _literal_shell_text(text: str) -> str | None:
    """The visible text of a redirect source, or None when it is not literal.

    `echo "hi" > f` writes exactly `hi` plus a newline, so two identical
    commands write identical content — enough for dup_write to compare them.
    Anything with a substitution (`$VAR`, `$(...)`, backticks) or a pipe is not
    visible from the command string; returning None keeps the rule honest
    rather than hashing a placeholder.
    """
    if not text or "$" in text or "`" in text or "$(" in text:
        return None
    try:
        tokens = shlex.split(text)
    except ValueError:
        tokens = text.split()
    # Drop the tool's own flags: `echo -n hi` writes `hi`.
    literal = [t for t in tokens if not t.startswith("-")]
    if not literal:
        return None
    joined = " ".join(literal)
    return joined or None


def _inplace_sed_writes(line: str) -> list[ShellWrite]:
    """`sed -i 's/a/b/' f [g]` — in-place edits with invisible content.

    Token-based so a quoted script (`'s/a;b/c/'`) survives, and conservative:
    it requires the file operands to be literal, plain tokens after the script
    (no `-e`/`-f` variants, no multiple files it cannot name).
    """
    writes: list[ShellWrite] = []
    for command in split_shell_commands(line):
        try:
            tokens = shlex.split(command)
        except ValueError:
            continue
        index = next(
            (i for i, tok in enumerate(tokens) if tok.rsplit("/", 1)[-1] == "sed"), None
        )
        if index is None:
            continue
        args = tokens[index + 1:]
        if any(tok in ("-e", "--expression", "-f", "--file") for tok in args):
            continue  # script supplied by flag — operand order is ambiguous
        inplace = any(
            tok == "--in-place" or tok.startswith("--in-place=") or tok.startswith("-i")
            for tok in args
            if tok.startswith("-")
        )
        if not inplace:
            continue
        operands = [tok for tok in args if not tok.startswith("-")]
        if len(operands) < 2:
            continue
        writes.extend(
            ShellWrite(path=path, content=None, append=False)
            for path in operands[1:]
            if not _is_ignored(path)
        )
    return writes


def _python_writes(line: str) -> list[ShellWrite]:
    """Literal-path writes inside a python command string."""
    writes: list[ShellWrite] = []
    for command in split_shell_commands(line):
        if _PYTHON_RE.search(command) is None:
            continue
        paths: list[str] = []
        for match in _PY_OPEN_RE.finditer(command):
            paths.append(match.group("path"))
        for match in _PY_PATH_WRITE_RE.finditer(command):
            paths.append(match.group("path"))
        writes.extend(
            ShellWrite(path=p, content=None, append=False)
            for p in paths
            if not _is_ignored(p)
        )
    return writes


@dataclass(frozen=True)
class ShellWrite:
    """A file write performed by a shell command."""

    path: str
    content: str | None  # None = content not visible in the command (e.g. `> f`)
    append: bool = False


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _is_ignored(path: str) -> bool:
    p = path.strip()
    if not p:
        return True
    if p in _IGNORED_TARGETS:
        return True
    # Process substitution / fd duplication leftovers.
    if p.startswith("(") or p.startswith("&") or p.isdigit():
        return True
    return False


def _heredoc_bodies(command: str) -> list[tuple[str, str]]:
    """Return [(tag, body)] for each heredoc in the command.

    Bodies are taken verbatim between the marker line and a line that is exactly
    the terminator (leading tabs stripped for `<<-`).
    """
    out: list[tuple[str, str]] = []
    for match in _HEREDOC_RE.finditer(command):
        tag = match.group("tag")
        rest = command[match.end():]
        if rest.startswith("\n"):
            rest = rest[1:]
        else:
            # Marker not at end of line: `cat <<EOF > f` — body starts after
            # the newline that follows the segment.
            nl = rest.find("\n")
            if nl == -1:
                continue
            rest = rest[nl + 1:]
        body_lines: list[str] = []
        for line in rest.splitlines():
            if line.strip() == tag:
                out.append((tag, "\n".join(body_lines)))
                break
            body_lines.append(line.lstrip("\t") if match.group(0).startswith("<<-") else line)
    return out


def _iter_segments(command: str) -> list[str]:
    """Split a command into simple segments on ; && || | and newlines.

    Heredoc bodies are intentionally left in place: segment splitting runs on the
    full string, and redirect detection is anchored to the line that carries the
    `cat`/`tee`/`printf` command, so the body never contributes a spurious
    redirect for these shapes.
    """
    return [seg for seg in re.split(r"&&|\|\||;|\n", command) if seg.strip()]


def extract_writes(command: str) -> list[ShellWrite]:
    """Return the file writes a shell command performs.

    Recognizes (per segment):
      - `cat > f <<'EOF' ...` / `cat >> f <<EOF ...` / `cat <<EOF > f`
      - `tee f <<EOF`, `tee -a f <<EOF`
      - `echo ... > f`, `printf ... > f`, `printf ... >> f`
      - `tee f` fed by a pipe (content invisible)
      - `sed -i ... f` (in-place, content invisible)
      - `python -c "open('f','w')..."` / `Path('f').write_text(...)` literals
      - bare `> f` truncation and `>> f` append
    Returns [] when nothing recognizable is found.
    """
    if not command:
        return []

    bodies = _heredoc_bodies(command)
    spans = _heredoc_spans(command)
    writes: list[ShellWrite] = []

    # Line-level scans (sed -i, python literals) run per line so a quoted script
    # or a `python -c` string containing `;` is not shredded by segment splitting,
    # and skip heredoc bodies, which are data rather than commands.
    for index, line in enumerate(command.splitlines()):
        if _in_span(index, spans):
            continue
        writes.extend(_inplace_sed_writes(line))
        writes.extend(_python_writes(line))

    body_texts = {body for _, body in bodies}
    body_lines = {
        line.strip()
        for body in body_texts
        for line in body.splitlines()
        if line.strip()
    }

    for segment in _iter_segments(command):
        if segment.strip() in body_lines:
            continue  # heredoc body line, not a command
        redirects = [
            (m.group("op"), _strip_quotes(m.group("target")))
            for m in _REDIRECT_RE.finditer(segment)
        ]
        redirects = [(op, tgt) for op, tgt in redirects if not _is_ignored(tgt)]

        # `tee [-a] file <<EOF` writes without any `>` redirect.
        tee = _TEE_RE.search(segment)
        if tee is not None:
            target = _strip_quotes(tee.group("target"))
            if not _is_ignored(target):
                flags = tee.group("flags") or ""
                append = bool(re.search(r"-\w*a", flags))
                writes.append(ShellWrite(
                    path=target,
                    # `tee f <<EOF` carries the body; `cmd | tee f` does not.
                    content=bodies[0][1] if (bodies and "<<" in segment) else None,
                    append=append,
                ))

        if not redirects:
            continue

        has_writer = bool(_WRITER_RE.search(segment))
        echo_text = _ECHO_PRINTF_RE.match(segment)
        echo_content = (
            _literal_shell_text(re.split(r"(?:\d?>|&>|\|)",
                                        echo_text.group("args"))[0])
            if echo_text is not None else None
        )
        for op, target in redirects:
            append = op.endswith(">>")
            content: str | None = None
            if has_writer and bodies and "<<" in segment:
                # First heredoc body belongs to the first heredoc on this line.
                content = bodies[0][1]
            elif echo_text is not None:
                # `echo "hi" > f` — the argument text IS the content, which is
                # what makes dup_write able to compare these redirects at all.
                content = echo_content
            elif not has_writer:
                # Bare `> f` truncation — a write with invisible content.
                content = ""
            writes.append(ShellWrite(path=target, content=content, append=append))

    # Deduplicate by (path, append) keeping the first — `cat > f <<EOF` yields
    # one redirect and must not be reported twice.
    seen: set[tuple[str, bool]] = set()
    unique: list[ShellWrite] = []
    for w in writes:
        key = (w.path, w.append)
        if key in seen:
            continue
        seen.add(key)
        unique.append(w)
    return unique


def shell_tool_args(args: dict, command_args: tuple[str, ...] = ("command", "cmd", "script")) -> str:
    """Return the command string from a tool call's args, or ''."""
    for name in command_args:
        value = args.get(name)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _shlex_quote_for_log(path: str) -> str:  # pragma: no cover - helper for tests
    return shlex.quote(path)
