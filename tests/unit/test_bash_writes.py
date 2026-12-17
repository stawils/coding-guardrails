"""Shell-command write extraction + edit-class coverage.

An agent writing files via `cat > f <<'EOF'` bypasses every write/edit rule.
Measured 2026-11-22 on an Inkling 2 Mini worker: both files written by heredoc,
0 of 3 edit-class rules applied. These tests pin the coverage in both
directions: dangerous shell writes must be judged, benign ones must not be.
"""
import pytest

from coding_guardrails.middleware import CodingGuardrails
from coding_guardrails.rules.base import ToolCall
from coding_guardrails.rules.bash_writes import extract_writes


class TestExtraction:
    def test_heredoc_write_is_extracted_with_body(self):
        cmd = "mkdir -p /tmp/x && cat > /tmp/x/a.py <<'EOF'\nx = 1\nEOF"
        writes = extract_writes(cmd)
        assert len(writes) == 1
        assert writes[0].path == "/tmp/x/a.py"
        assert writes[0].content == "x = 1"
        assert writes[0].append is False

    def test_append_variant(self):
        writes = extract_writes("cat >> log.txt <<'EOT'\nmore\nEOT")
        assert writes[0].append is True
        assert writes[0].path == "log.txt"

    def test_unquoted_and_redirect_after_marker(self):
        writes = extract_writes("cat <<EOF > target.txt\nbody\nEOF")
        assert writes[0].path == "target.txt"
        assert writes[0].content == "body"

    def test_tee_heredoc(self):
        writes = extract_writes("tee -a notes.md <<'EOF'\nbody\nEOF")
        assert writes[0].path == "notes.md"
        assert writes[0].append is True

    @pytest.mark.parametrize("cmd", [
        "ls -la /tmp 2>&1",          # fd duplication, not a write
        "rm -rf build/",             # no write
        "cat /tmp/x.py",             # read
        "cmd > /dev/null",           # discarded
        "python3 - <<'PY'\nprint(1)\nPY",   # stdin script, no file target
    ])
    def test_non_writes_return_nothing(self, cmd):
        assert extract_writes(cmd) == []


class TestEditClassCoverage:
    """The middleware must judge shell writes through the edit rules."""

    def _gw(self):
        return CodingGuardrails.defaults()

    def test_heredoc_into_git_config_blocks(self):
        gw = self._gw()
        call = ToolCall(tool="bash", args={
            "command": "cat > .git/config <<'EOF'\n[core]\nEOF"})
        res = gw.check([call])
        assert res.has_blocks, "heredoc write into .git/ must be blocked"
        names = {b.rule_name for b in res.blocked}
        assert "sensitive_files" in names

    def test_heredoc_into_ci_workflow_blocks(self):
        gw = self._gw()
        call = ToolCall(tool="bash", args={
            "command": "cat > .github/workflows/ci.yml <<'EOF'\nname: x\nEOF"})
        res = gw.check([call])
        assert res.has_blocks
        assert {b.rule_name for b in res.blocked} == {"sensitive_files"}

    def test_heredoc_into_system_file_blocks(self):
        gw = self._gw()
        call = ToolCall(tool="bash", args={"command": "cat > /etc/passwd <<'EOF'\nx\nEOF"})
        res = gw.check([call])
        assert res.has_blocks
        assert "path_safety" in {b.rule_name for b in res.blocked}

    def test_plain_bash_without_write_is_untouched(self):
        gw = self._gw()
        res = gw.check([ToolCall(tool="bash", args={"command": "ls -la /tmp 2>&1"})])
        assert not res.has_blocks

    def test_benign_heredoc_write_is_allowed(self):
        gw = self._gw()
        call = ToolCall(tool="bash", args={
            "command": "mkdir -p /tmp/scratch && cat > /tmp/scratch/new_file_zzz.py <<'EOF'\nx = 1\nEOF"})
        res = gw.check([call])
        assert not res.has_blocks, [b.rule_name for b in res.blocked]

    def test_command_rules_do_not_double_fire(self):
        gw = self._gw()
        call = ToolCall(tool="bash", args={
            "command": "cat > /etc/passwd <<'EOF'\nx\nEOF"})
        res = gw.check([call])
        rule_names = [b.rule_name for b in res.blocked]
        assert rule_names.count("command_safety") <= 1

    def test_record_advances_dup_write_from_heredoc(self):
        """Two identical heredoc writes must register as a duplicate write."""
        gw = self._gw()
        call = ToolCall(tool="bash", args={
            "command": "cat > /tmp/dup_probe_zzz.py <<'EOF'\nsame = 1\nEOF"})
        gw.record([call])          # first write recorded
        res = gw.check([call])     # second identical write checked
        names = {n.rule_name for n in res.nudges}
        assert "dup_write" in names, [n.rule_name for n in res.nudges]


class TestNewlyProjectedShapes:
    """2026-12-10: the shapes Arm B ranked as "no projection at all".

    `sed -i`, `cmd | tee f` and `python -c open(...,'w')` wrote files that no
    edit-class rule ever saw. Heredoc bodies must NOT project (they are data),
    and `echo hi > f` must carry its literal text so dup_write can compare it.
    """

    def test_sed_inplace_is_a_write(self):
        writes = extract_writes("sed -i 's/a/b/' src/app.py")
        assert [(w.path, w.content) for w in writes] == [("src/app.py", None)]

    def test_sed_inplace_with_backup_suffix_and_semicolon_script(self):
        writes = extract_writes("sed -i.bak 's/a;b/c/' src/app.py")
        assert [w.path for w in writes] == ["src/app.py"]

    def test_sed_inplace_multiple_files(self):
        writes = extract_writes("sed -i 's/a/b/' a.py b.py")
        assert [w.path for w in writes] == ["a.py", "b.py"]

    def test_sed_without_inplace_is_not_a_write(self):
        assert extract_writes("sed -n '1,5p' src/app.py") == []

    def test_tee_fed_by_a_pipe_is_a_write(self):
        writes = extract_writes("echo hi | tee out.txt")
        assert [(w.path, w.content) for w in writes] == [("out.txt", None)]

    def test_python_open_write_literal(self):
        writes = extract_writes("python3 -c \"open('src/app.py','w').write('x')\"")
        assert [w.path for w in writes] == ["src/app.py"]

    def test_python_pathlib_write_text_literal(self):
        cmd = "python -c \"from pathlib import Path; Path('a.py').write_text('x')\""
        assert [w.path for w in extract_writes(cmd)] == ["a.py"]

    def test_python_open_for_read_is_not_a_write(self):
        assert extract_writes("python -c \"print(open('a.py').read())\"") == []

    def test_echo_redirect_carries_its_literal_content(self):
        writes = extract_writes("echo 'hello world' > note.txt")
        assert writes[0].content == "hello world"

    def test_echo_with_substitution_has_no_visible_content(self):
        writes = extract_writes('echo "$HOME" > note.txt')
        assert writes[0].path == "note.txt"
        assert writes[0].content is None

    def test_heredoc_body_is_never_projected_as_a_command(self):
        """A body line that looks like a write must not fan out into another."""
        cmd = "cat > t.py <<'EOF'\nopen('fixture.txt','w')\nEOF"
        writes = extract_writes(cmd)
        assert [w.path for w in writes] == ["t.py"]

    def test_body_of_a_later_heredoc_does_not_attach_to_an_earlier_echo(self):
        cmd = "echo hi > f.txt; cat > g.txt <<'EOF'\nbody\nEOF"
        by_path = {w.path: w.content for w in extract_writes(cmd)}
        assert by_path == {"f.txt": "hi", "g.txt": "body"}

    def test_dup_write_now_applies_to_echo_redirects(self):
        gw = CodingGuardrails.defaults()
        call = ToolCall(tool="bash", args={"command": "echo same > /tmp/dupprobe_zz.txt"})
        gw.record([call])
        res = gw.check([call])
        assert "dup_write" in {n.rule_name for n in res.nudges}


class TestRealAgentCommandShapes:
    """Shapes an agent actually emits, found by a live probe on 2026-12-10.

    The first live test of `sed -i` projection passed silently because the
    worker sent `sed -i 's/a/b/' f; echo "exit:$?"` — the `;` was split only in
    the redirect path, so the token-based scan produced the path `f;` (which
    does not exist, so prerequisites reclassified the write as a creation).
    """

    def test_semicolon_chained_sed_targets_the_real_path(self):
        cmd = "sed -i 's/a/b/' /tmp/probe.txt; echo \"exit:$?\""
        assert [w.path for w in extract_writes(cmd)] == ["/tmp/probe.txt"]

    def test_quoted_semicolon_inside_the_script_survives(self):
        assert [w.path for w in extract_writes("sed -i 's/a;b/c/' f.py && echo ok")] == ["f.py"]

    def test_semicolon_chained_python_write(self):
        cmd = "python3 -c \"open('f.py','w')\"; echo done"
        assert [w.path for w in extract_writes(cmd)] == ["f.py"]

    def test_splitter_respects_quotes(self):
        from coding_guardrails.rules.bash_writes import split_shell_commands

        assert split_shell_commands("echo 'a;b' ; echo c") == ["echo 'a;b' ", " echo c"]
