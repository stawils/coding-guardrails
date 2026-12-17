"""Shell-command read extraction.

`prerequisites` records reads by tool name, so a worker that reads with `cat`
recorded nothing and was nudged — then blocked — for "editing without reading"
while having read the file. Measured 2026-11-22 / 2026-12-10 on shell-native
workers. Both directions matter: a missed read costs coverage, an invented read
hides a real prerequisite violation.
"""

import pytest

from coding_guardrails.rules.bash_reads import extract_reads


class TestExtraction:
    @pytest.mark.parametrize(("cmd", "expected"), [
        ("cat src/app.py", ["src/app.py"]),
        ("cat -n src/app.py", ["src/app.py"]),
        ("cat a.py b.py", ["a.py", "b.py"]),
        ("cat src/app.py | grep def", ["src/app.py"]),
        ("cat < src/app.py", ["src/app.py"]),
        ("head -n 5 src/app.py", ["src/app.py"]),
        ("head -5 src/app.py", ["src/app.py"]),
        ("tail -c 100 src/app.py", ["src/app.py"]),
        ("less src/app.py", ["src/app.py"]),
        ("bat src/app.py", ["src/app.py"]),
        ("sed -n '1,40p' src/app.py", ["src/app.py"]),
        ("sed -e 's/a/b/' src/app.py", ["src/app.py"]),
        ("cd src && cat app.py", ["app.py"]),
    ])
    def test_reads_are_extracted(self, cmd, expected):
        assert extract_reads(cmd) == expected

    @pytest.mark.parametrize("cmd", [
        "sed -i 's/a/b/' src/app.py",   # in-place edit, not a read
        "cat missing/*.py",             # glob: cannot name the file
        "cat $FILE",                    # substitution: invisible
        "cat -",                        # stdin
        "cat /dev/null",
        "grep -n foo src/app.py",       # search, not a display
        "python -c \"print(open('a').read())\"",
        "echo hi",
        "",
    ])
    def test_non_reads_are_not_projected(self, cmd):
        assert extract_reads(cmd) == []

    def test_duplicates_collapse(self):
        assert extract_reads("cat a.py; cat a.py") == ["a.py"]


class TestPrerequisitesSeeShellReads:
    """End-to-end through the middleware: a shell read must satisfy the gate."""

    def _file(self, tmp_path):
        path = tmp_path / "app.py"
        path.write_text("x = 1\n")
        return str(path)

    @pytest.mark.parametrize("command", ["cat {p}", "sed -n '1,5p' {p}", "head -n 5 {p}"])
    def test_shell_read_satisfies_prerequisites(self, tmp_path, command):
        from coding_guardrails.middleware import CodingGuardrails
        from coding_guardrails.rules.base import ToolCall

        path = self._file(tmp_path)
        gw = CodingGuardrails.defaults()
        gw.record([ToolCall(tool="bash", args={"command": command.format(p=path)})])
        res = gw.check([ToolCall(tool="write", args={"path": path, "content": "y = 2\n"})])
        assert "prerequisites" not in {n.rule_name for n in res.nudges}
        assert not res.has_blocks

    def test_an_unrelated_command_still_leaves_the_gate_armed(self, tmp_path):
        from coding_guardrails.middleware import CodingGuardrails
        from coding_guardrails.rules.base import ToolCall

        path = self._file(tmp_path)
        gw = CodingGuardrails.defaults()
        gw.record([ToolCall(tool="bash", args={"command": "ls -la"})])
        res = gw.check([ToolCall(tool="write", args={"path": path, "content": "y = 2\n"})])
        assert "prerequisites" in {n.rule_name for n in res.nudges}


class TestQuotedSeparators:
    """`sed -n '1,5p' f; echo ok` must read f, not `f;`. (Live probe 2026-12-10.)"""

    def test_semicolon_chained_read(self):
        assert extract_reads("cat f.py; echo hi") == ["f.py"]

    def test_quoted_semicolon_in_sed_script(self):
        assert extract_reads("sed -n '1;5p' f.py; echo ok") == ["f.py"]
