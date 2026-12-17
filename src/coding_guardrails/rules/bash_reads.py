"""Extract file reads hidden inside shell commands.

The mirror image of :mod:`bash_writes`. `prerequisites` records reads by tool
name, so an agent that reads with `cat src/app.py` (or `sed -n '1,40p' src/app.py`)
records nothing, and its later edit is nudged — then blocked after two
violations — for "editing without reading" even though it did read. Measured
2026-11-22/2026-12-10: shell-native workers read this way by default.

Deliberately conservative: it recognizes a small set of display commands with
literal, unambiguous operands and returns nothing otherwise. A false negative
costs nothing (same behaviour as before this module); a false positive would
mark a file read that was never opened, which hides a real prerequisite miss.
"""

from __future__ import annotations

import re
import shlex

from coding_guardrails.rules.bash_writes import split_shell_commands

#: Commands that show a file's contents to the agent.
READ_TOOLS = ("cat", "head", "tail", "less", "more", "bat", "nl", "sed", "xxd", "od")

#: Flags whose NEXT token is a value, not a file operand — per tool, because the
#: same letter means different things (`cat -n` numbers lines, `head -n 5`).
_VALUE_FLAGS: dict[str, set[str]] = {
    "head": {"-n", "-c", "--lines", "--bytes"},
    "tail": {"-n", "-c", "--lines", "--bytes"},
    "sed": {"-e", "-f", "--expression", "--file"},
    "od": {"-N", "-j", "-A", "-t"},
}

#: Operands that are patterns or streams rather than files.
_LOOKS_LIKE_PATTERN = re.compile(r"[*?\[\]|^$<>{}]")

def _operands(tokens: list[str], value_flags: set[str]) -> list[str]:
    """Non-flag tokens of a command, with flag values consumed."""
    out: list[str] = []
    skip_next = False
    for token in tokens:
        if skip_next:
            skip_next = False
            continue
        if token in value_flags:
            skip_next = True
            continue
        if token.startswith("-"):
            continue
        out.append(token)
    return out


def _readable(path: str) -> bool:
    if not path or path == "-":
        return False
    if path.startswith(("/dev/", "&")):
        return False
    if path.startswith("-") or "$" in path or "`" in path:
        return False
    return _LOOKS_LIKE_PATTERN.search(path) is None


def extract_reads(command: str) -> list[str]:
    """Return the file paths a shell command displays.

    Recognizes `cat f`, `head/tail [-n N] f`, `less/more/bat/nl f`,
    `sed [-n] 'script' f` and `xxd/od f`, in any `;`/`&&`/`|` chain. `sed -i`
    is a write, not a read, and is skipped. Duplicates are collapsed in order.
    """
    if not command:
        return []

    found: list[str] = []
    for segment in split_shell_commands(command):
        segment = segment.strip()
        if not segment:
            continue
        try:
            tokens = shlex.split(segment)
        except ValueError:
            continue
        if not tokens:
            continue
        tool = tokens[0].rsplit("/", 1)[-1]
        if tool not in READ_TOOLS:
            continue
        args = tokens[1:]

        if tool == "sed":
            if any(t == "--in-place" or t.startswith("-i") for t in args):
                continue  # an in-place edit is a write
            operands = _operands(args, _VALUE_FLAGS["sed"])
            # With -e/-f the script came from a flag, so every operand is a file.
            flagged_script = any(
                t in ("-e", "--expression", "-f", "--file") for t in args
            )
            files = operands if flagged_script else operands[1:]
        else:
            files = _operands(args, _VALUE_FLAGS.get(tool, set()))

        found.extend(path for path in files if _readable(path))

    seen: set[str] = set()
    unique: list[str] = []
    for path in found:
        if path in seen:
            continue
        seen.add(path)
        unique.append(path)
    return unique


def shell_reads_as_read_calls(command: str) -> list[tuple[str, str]]:
    """(tool, path) pairs for the reads in a shell command."""
    return [("read", path) for path in extract_reads(command)]
