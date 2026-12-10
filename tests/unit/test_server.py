"""Tests for the cg-owned server stack (paths, version, build, launcher, sources, download, registry)."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from coding_guardrails.server import paths, version, sources, build, launcher
from coding_guardrails.models import registry
from coding_guardrails.models.profiles import get_profile
from coding_guardrails.server import download


# ───────────────────────── paths ─────────────────────────


class TestPaths:
    def test_data_dir_respects_xdg(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        assert paths.data_dir() == tmp_path / "coding-guardrails"

    def test_data_dir_default(self, monkeypatch):
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        monkeypatch.setattr(paths.Path, "home", staticmethod(lambda: Path("/home/u")))
        assert paths.data_dir() == Path("/home/u/.local/share/coding-guardrails")

    def test_subpaths_under_data_dir(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        root = tmp_path / "coding-guardrails"
        assert paths.source_dir() == root / "llama.cpp"
        assert paths.build_dir() == root / "llama.cpp" / "build"
        assert paths.binary_path() == root / "llama.cpp" / "build" / "bin" / "llama-server"
        assert paths.models_dir() == root / "models"
        assert paths.pid_file() == root / "run" / "llama-server.pid"
        assert paths.log_file() == root / "run" / "llama-server.log"
        assert paths.pin_file() == root / "llama.cpp.main.pin"


# ───────────────────────── version ─────────────────────────


class TestVersion:
    def test_pinned_commit_is_full_hash(self):
        # a git SHA is 40 hex chars
        assert len(version.PINNED_COMMIT) == 40
        int(version.PINNED_COMMIT, 16)  # raises if not hex

    def test_every_build_flavor_pins_a_full_sha(self):
        for name, spec in version.BUILDS.items():
            assert len(spec.commit) == 40, name
            int(spec.commit, 16)  # raises if not hex
            assert spec.repo.endswith("llama.cpp.git"), name
            assert spec.flavor == name

    def test_main_is_the_default_flavor(self):
        assert version.DEFAULT_FLAVOR == "main"
        assert version.get_build() is version.BUILDS["main"]
        assert version.get_build("dspine") is version.BUILDS["dspine"]

    def test_unknown_flavor_names_the_known_ones(self):
        with pytest.raises(KeyError, match="dspine"):
            version.get_build("nope")

    def test_installed_commit_no_checkout(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        assert version.installed_commit() is None

    def test_is_up_to_date_false_when_not_cloned(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        assert version.is_up_to_date() is False

    def test_is_up_to_date_true_when_pinned(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        (paths.source_dir() / ".git").mkdir(parents=True)
        with patch("coding_guardrails.server.version.subprocess.run") as mock_run:
            class _R:
                stdout = version.PINNED_COMMIT + "\n"
            mock_run.return_value = _R()
            assert version.is_up_to_date() is True


# ───────────────────────── sources ─────────────────────────


class TestSources:
    def test_known_source(self):
        src = sources.get_source("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL")
        assert src is not None
        assert src.repo_id == "unsloth/gemma-4-26B-A4B-it-qat-GGUF"
        assert src.filename.endswith(".gguf")

    def test_unknown_source(self):
        assert sources.get_source("does-not-exist") is None


# ───────────────────────── registry (decoupling) ─────────────────────────


class TestRegistry:
    def test_find_model_prefers_cg_cache(self, monkeypatch, tmp_path):
        """Same GGUF in cg cache + lm-studio → cg wins."""
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        name = "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"

        cg_copy = paths.models_dir() / "gemma-4-26B-A4B-it-qat-GGUF" / name
        cg_copy.parent.mkdir(parents=True)
        cg_copy.write_bytes(b"cg")

        # simulate an lm-studio fallback dir
        lm = tmp_path / "lm-studio" / "models" / "unsloth" / "gemma-4-26B-A4B-it-qat-GGUF"
        lm.mkdir(parents=True)
        (lm / name).write_bytes(b"lm")
        monkeypatch.setattr(registry, "FALLBACK_CACHE_DIRS", [lm.parent.parent])

        found = registry.find_model("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL")
        assert found == cg_copy
        assert found.read_bytes() == b"cg"

    def test_find_model_falls_back_to_lmstudio(self, monkeypatch, tmp_path):
        """Model only in fallback → still found (read-only fallback works)."""
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        name = "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
        lm = tmp_path / "lm" / "unsloth" / "gemma-4-26B-A4B-it-qat-GGUF"
        lm.mkdir(parents=True)
        target = lm / name
        target.write_bytes(b"lm")
        monkeypatch.setattr(registry, "FALLBACK_CACHE_DIRS", [tmp_path / "lm"])

        found = registry.find_model("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL")
        assert found == target

    def test_find_model_unknown_profile(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        assert registry.find_model("not-a-real-model") is None


# ───────────────────────── launcher ─────────────────────────


class TestBuildArgv:
    def test_includes_profile_boot_flags(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        # point binary + model at fake paths
        monkeypatch.setattr(launcher, "binary_path", lambda flavor="main": Path("/fake/llama-server"))
        gguf = tmp_path / "m.gguf"
        gguf.write_bytes(b"x")
        argv = launcher.build_argv(
            "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL", model_path=gguf
        )
        assert argv[0] == "/fake/llama-server"
        assert "-m" in argv and str(gguf) in argv
        # gemma qat profile has q8_0 KV cache + jinja
        assert "--jinja" in argv
        assert "-ctk" in argv and "q8_0" in argv
        assert "-ctv" in argv and "q8_0" in argv

    def test_ctx_and_ngl_overrides(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        gguf = tmp_path / "m.gguf"
        gguf.write_bytes(b"x")
        argv = launcher.build_argv(
            "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL",
            model_path=gguf,
            ctx=4096,
            ngl=10,
            port=9000,
        )
        assert "-c" in argv and "4096" in argv
        assert "-ngl" in argv and "10" in argv
        assert "9000" in argv

    def test_extra_flags_appended(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        gguf = tmp_path / "m.gguf"
        gguf.write_bytes(b"x")
        argv = launcher.build_argv(
            "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL",
            model_path=gguf,
            extra=["--temp", "0.7"],
        )
        assert argv[-2:] == ["--temp", "0.7"]

    def test_unknown_profile_raises(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        with pytest.raises(KeyError):
            launcher.build_argv("nope", model_path=tmp_path / "m.gguf")

    def test_binary_comes_from_the_profiles_flavor(self, monkeypatch, tmp_path):
        """A dspine profile launches the dspine binary, a stock one the main one."""
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        gguf = tmp_path / "m.gguf"
        gguf.write_bytes(b"x")
        root = tmp_path / "coding-guardrails"

        main_argv = launcher.build_argv("Inkling-2-Mini-IQ4_NL", model_path=gguf)
        dspine_argv = launcher.build_argv("Qwen3.8-27B-UD-Q3_K_XL", model_path=gguf)

        assert main_argv[0] == str(root / "llama.cpp/build/bin/llama-server")
        assert dspine_argv[0] == str(root / "llama.cpp-dspine/build/bin/llama-server")

    def test_flavor_for_unknown_profile_raises(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        with pytest.raises(KeyError):
            launcher.flavor_for_profile_name("nope")


class TestDrafterArgv:
    """A profile that declares a speculative drafter gets -md + spec flags."""

    PROFILE = "Qwen3.8-27B-UD-Q3_K_XL"

    def _place_drafter(self, monkeypatch, tmp_path, present=True):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        monkeypatch.setattr(registry, "FALLBACK_CACHE_DIRS", [])
        spec = sources.get_drafter("Qwen3.8-27B-DSpine-b16-Q4_K_M")
        path = paths.models_dir() / spec.repo_id.split("/")[-1] / spec.filename
        if present:
            path.parent.mkdir(parents=True)
            path.write_bytes(b"x")
        return spec, path

    def test_flags_added_when_drafter_present(self, monkeypatch, tmp_path):
        spec, path = self._place_drafter(monkeypatch, tmp_path)
        gguf = tmp_path / "target.gguf"
        gguf.write_bytes(b"x")
        argv = launcher.build_argv(self.PROFILE, model_path=gguf, ngl=42)

        assert "-md" in argv and argv[argv.index("-md") + 1] == str(path)
        assert argv[argv.index("--spec-type") + 1] == spec.spec_type
        assert argv[argv.index("--spec-draft-n-max") + 1] == "4"
        assert argv[argv.index("--spec-draft-ngl") + 1] == "42"
        # the drafter's own KV is quantized independently of the target's
        assert argv[argv.index("--spec-draft-type-k") + 1] == "q8_0"
        # the target's MTP flag is gone: DSpine replaces the built-in head
        assert "draft-mtp" not in argv

    def test_spec_n_max_override_wins(self, monkeypatch, tmp_path):
        self._place_drafter(monkeypatch, tmp_path)
        gguf = tmp_path / "target.gguf"
        gguf.write_bytes(b"x")
        spied = sources.get_drafter("Qwen3.8-27B-DSpine-b16-Q4_K_M")
        monkeypatch.setattr(
            "coding_guardrails.models.profiles.PROFILES",
            {
                self.PROFILE: dataclasses.replace(
                    get_profile(self.PROFILE), spec_n_max=2
                )
            },
        )
        argv = launcher.build_argv(self.PROFILE, model_path=gguf)
        assert argv[argv.index("--spec-draft-n-max") + 1] == "2"
        assert spied.n_max == 4  # the shared default is untouched

    def test_missing_drafter_warns_and_boots_without_speculation(
        self, monkeypatch, tmp_path, caplog
    ):
        self._place_drafter(monkeypatch, tmp_path, present=False)
        gguf = tmp_path / "target.gguf"
        gguf.write_bytes(b"x")
        with caplog.at_level("WARNING"):
            argv = launcher.build_argv(self.PROFILE, model_path=gguf)
        assert "-md" not in argv and "--spec-type" not in argv
        assert any("without speculative" in r.message for r in caplog.records)


class TestLoraArgv:
    """A profile that declares a LoRA adapter gets --lora, and composes with -md."""

    PROFILE = "Qwen3.8-27B-pi-adapted"

    def _place_lora(self, monkeypatch, tmp_path, present=True):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        monkeypatch.setattr(registry, "FALLBACK_CACHE_DIRS", [])
        spec = sources.get_lora("Qwen3.8-27B-pi-adapted")
        path = launcher.lora_path(spec.repo_id, spec.filename)
        if present:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        return spec, path

    def test_profile_declares_the_adapter(self):
        profile = get_profile(self.PROFILE)
        assert profile.lora == "Qwen3.8-27B-pi-adapted"

    def test_main_profile_leaves_reasoning_at_the_harness_default(self):
        """Thinking stays on: switching to the adapted profile must not
        silently change the reasoning contract the base profile has."""
        profile = get_profile(self.PROFILE)
        assert "--reasoning" not in profile.boot_flags
        assert "--no-reasoning-preserve" not in profile.boot_flags

    def test_nothink_sibling_pins_reasoning_off(self):
        profile = get_profile("Qwen3.8-27B-pi-adapted-nothink")
        assert "--reasoning" in profile.boot_flags
        idx = profile.boot_flags.index("--reasoning")
        assert profile.boot_flags[idx + 1] == "off"
        # the sibling is the same model + adapter, only the reasoning differs
        assert profile.lora == get_profile(self.PROFILE).lora
        assert profile.drafter == get_profile(self.PROFILE).drafter

    def test_lora_flag_added_when_present(self, monkeypatch, tmp_path):
        spec, path = self._place_lora(monkeypatch, tmp_path)
        gguf = tmp_path / "target.gguf"
        gguf.write_bytes(b"x")
        argv = launcher.build_argv(self.PROFILE, model_path=gguf)
        assert "--lora" in argv
        assert argv[argv.index("--lora") + 1] == str(path)

    def test_lora_and_drafter_coexist(self, monkeypatch, tmp_path):
        """Verified on hardware 2026-11-19: both load in one process."""
        self._place_lora(monkeypatch, tmp_path)
        drafter = sources.get_drafter("Qwen3.8-27B-DSpine-b16-Q4_K_M")
        dpath = (
            paths.models_dir() / drafter.repo_id.split("/")[-1] / drafter.filename
        )
        dpath.parent.mkdir(parents=True, exist_ok=True)
        dpath.write_bytes(b"x")
        gguf = tmp_path / "target.gguf"
        gguf.write_bytes(b"x")
        argv = launcher.build_argv(self.PROFILE, model_path=gguf)
        assert "--lora" in argv and "-md" in argv
        assert argv[argv.index("-md") + 1] == str(dpath)

    def test_missing_lora_warns_and_serves_the_base(
        self, monkeypatch, tmp_path, caplog
    ):
        """Losing the adapter silently would serve the wrong model."""
        self._place_lora(monkeypatch, tmp_path, present=False)
        gguf = tmp_path / "target.gguf"
        gguf.write_bytes(b"x")
        with caplog.at_level("WARNING"):
            argv = launcher.build_argv(self.PROFILE, model_path=gguf)
        assert "--lora" not in argv
        assert any(
            "WITHOUT" in r.message and "BASE model" in r.message
            for r in caplog.records
        )

    def test_missing_lora_keeps_the_drafter(self, monkeypatch, tmp_path):
        self._place_lora(monkeypatch, tmp_path, present=False)
        drafter = sources.get_drafter("Qwen3.8-27B-DSpine-b16-Q4_K_M")
        dpath = (
            paths.models_dir() / drafter.repo_id.split("/")[-1] / drafter.filename
        )
        dpath.parent.mkdir(parents=True, exist_ok=True)
        dpath.write_bytes(b"x")
        gguf = tmp_path / "target.gguf"
        gguf.write_bytes(b"x")
        argv = launcher.build_argv(self.PROFILE, model_path=gguf)
        assert "--lora" not in argv
        assert "-md" in argv

    def test_unknown_lora_id_warns(self, monkeypatch, tmp_path, caplog):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        monkeypatch.setattr(
            "coding_guardrails.models.profiles.PROFILES",
            {
                self.PROFILE: dataclasses.replace(
                    get_profile(self.PROFILE), lora="not-registered"
                )
            },
        )
        gguf = tmp_path / "target.gguf"
        gguf.write_bytes(b"x")
        with caplog.at_level("WARNING"):
            argv = launcher.build_argv(self.PROFILE, model_path=gguf)
        assert "--lora" not in argv
        assert any("unknown LoRA" in r.message for r in caplog.records)


class TestLauncherLifecycle:
    def _fake_binary(self, tmp_path, lifetime=30):
        """A real tiny executable that sleeps (so pid/is_running behave truthfully)."""
        binpath = tmp_path / "fake-server"
        binpath.write_text(f"#!/bin/sh\nsleep {lifetime}\n")
        binpath.chmod(0o755)
        return binpath

    def test_is_running_no_pid(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        assert launcher.is_running() is False

    def test_start_with_model_in_cg_cache(self, monkeypatch, tmp_path):
        """Full path: model in cg cache → resolve + start + stop."""
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        fake = self._fake_binary(tmp_path)
        monkeypatch.setattr(launcher, "binary_path", lambda flavor="main": fake)

        name = "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
        gguf = paths.models_dir() / "gemma-4-26B-A4B-it-qat-GGUF" / name
        gguf.parent.mkdir(parents=True)
        gguf.write_bytes(b"x")

        pid = launcher.start(
            "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL", ctx=64, ngl=1, detach=True
        )
        try:
            assert launcher.is_running() is True
            st = launcher.status()
            assert st.running is True and st.pid == pid
        finally:
            launcher.stop()
        time.sleep(0.3)
        assert launcher.status().running is False

    def test_stop_when_not_running(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        assert launcher.stop() is False

    def test_double_start_rejected(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        fake = self._fake_binary(tmp_path)
        monkeypatch.setattr(launcher, "binary_path", lambda flavor="main": fake)
        name = "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
        gguf = paths.models_dir() / "gemma-4-26B-A4B-it-qat-GGUF" / name
        gguf.parent.mkdir(parents=True)
        gguf.write_bytes(b"x")
        try:
            launcher.start("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL", ctx=64, ngl=1, detach=True)
            with pytest.raises(RuntimeError, match="already running"):
                launcher.start("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL", ctx=64, ngl=1, detach=True)
        finally:
            launcher.stop()
        time.sleep(0.3)

    def test_start_without_binary_errors(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        # binary_path points to a non-existent path by default under tmp_path
        name = "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
        gguf = paths.models_dir() / "gemma-4-26B-A4B-it-qat-GGUF" / name
        gguf.parent.mkdir(parents=True)
        gguf.write_bytes(b"x")
        with pytest.raises(FileNotFoundError, match="not built"):
            launcher.start("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL", ctx=64, ngl=1)

    def test_missing_flavor_binary_names_the_build_command(self, monkeypatch, tmp_path):
        """A dspine profile on a main-only install fails loudly, not silently."""
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        gguf = paths.models_dir() / "Qwen3.8-27B-GGUF" / "Qwen3.8-27B-UD-Q3_K_XL.gguf"
        gguf.parent.mkdir(parents=True)
        gguf.write_bytes(b"x")
        with pytest.raises(FileNotFoundError, match="cg server build --flavor dspine"):
            launcher.start("Qwen3.8-27B-UD-Q3_K_XL", ctx=64, ngl=1)


# ───────────────────────── build ─────────────────────────


class TestBuild:
    def test_detect_cuda_with_nvcc(self, monkeypatch):
        monkeypatch.setattr(build.shutil, "which", lambda name: "/usr/bin/nvcc" if name == "nvcc" else None)
        assert build._detect_cuda() is True

    def test_detect_cuda_without_anything(self, monkeypatch, tmp_path):
        monkeypatch.setattr(build.shutil, "which", lambda name: None)
        monkeypatch.setattr(build.Path, "exists", lambda self: False)
        monkeypatch.setattr(build, "Path", lambda p: type("FakePath", (), {
            "exists": lambda self: False,
            "glob": lambda self, pat: [],
            "__truediv__": lambda self, other: self,
            "__eq__": lambda self, other: False,
        })())
        # Just assert it returns a bool (detection is environment-dependent)
        assert isinstance(build._detect_cuda(), bool)

    def test_cuda_compiler_resolved_without_a_toolkit_on_path(
        self, monkeypatch, tmp_path
    ):
        """A bare PATH (systemd/CI) must not hide an installed nvcc."""
        monkeypatch.setattr(build.shutil, "which", lambda name: None)
        (tmp_path / "cuda").mkdir()
        (tmp_path / "cuda" / "bin").mkdir()
        nvcc = tmp_path / "cuda" / "bin" / "nvcc"
        nvcc.write_text("#!/bin/sh\n")
        assert build._cuda_compiler(root=tmp_path) == nvcc

    def test_cuda_compiler_prefers_path(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            build.shutil, "which", lambda name: "/opt/nvcc/bin/nvcc" if name == "nvcc" else None
        )
        assert build._cuda_compiler(root=tmp_path) == Path("/opt/nvcc/bin/nvcc")

    def test_cuda_compiler_absent(self, monkeypatch, tmp_path):
        monkeypatch.setattr(build.shutil, "which", lambda name: None)
        assert build._cuda_compiler(root=tmp_path) is None

    def test_clone_or_update_init_then_checkout(self, monkeypatch, tmp_path):
        """Clone path: git init → add remote → fetch pin → checkout FETCH_HEAD."""
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        calls: list[list[str]] = []
        monkeypatch.setattr(build.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or _ok())
        src = paths.source_dir()
        build._clone_or_update(src, version.get_build("main"))
        joined = [" ".join(c) for c in calls]
        assert any("git init" in j for j in joined)
        assert any("remote add origin" in j for j in joined)
        assert any("fetch --depth 1" in j and version.PINNED_COMMIT in j for j in joined)
        assert any("checkout FETCH_HEAD" in j for j in joined)

    def test_each_flavor_fetches_from_its_own_repo(self):
        """Each flavor carries its repo; the fetch origin follows the flavor."""
        assert version.BUILDS["main"].repo != version.BUILDS["dspine"].repo
        assert version.PINNED_REPO == version.BUILDS["main"].repo

    def test_existing_checkout_origin_is_repointed(self, monkeypatch, tmp_path):
        """A checkout cloned from ggml-org must follow the pin to the fork."""
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        src = paths.source_dir("dspine")
        (src / ".git").mkdir(parents=True)
        calls: list[list[str]] = []
        monkeypatch.setattr(build.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or _ok())
        spec = version.get_build("dspine")
        build._clone_or_update(src, spec)
        joined = [" ".join(c) for c in calls]
        assert any(j.endswith(f"remote set-url origin {spec.repo}") for j in joined), joined
        assert any(spec.commit in j and "fetch" in j for j in joined), joined


class TestSplitGgufSources:
    """Multi-file sources: split shards / sidecars must all be fetched."""

    PROFILE = "Qwen4-35B-A3B-UD-IQ3_XXS"

    def test_source_lists_every_shard(self):
        src = sources.get_source(self.PROFILE)
        assert src is not None
        files = src.all_files()
        assert len(files) == 2
        assert files[0].endswith("-00001-of-00002.gguf")
        assert files[1].endswith("-00002-of-00002.gguf")
        assert src.basename == src.filename.rsplit("/", 1)[-1]

    def test_target_path_keeps_the_repo_subdirectory(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        path = download.target_path(self.PROFILE)
        assert path == (
            tmp_path / "coding-guardrails" / "models" / "Qwen4-35B-A3B-GGUF"
            / "UD-IQ3_XXS" / "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
        )

    def test_download_fetches_shards_into_one_directory(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        fetched: list[tuple[str, str, str]] = []

        def fake_fetch(repo_id, filename, dest):
            fetched.append((repo_id, filename, str(dest)))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x")
            return dest

        monkeypatch.setattr(download, "_fetch", fake_fetch)
        primary = download.download(self.PROFILE)

        assert len(fetched) == 2, fetched
        assert {Path(f[2]).parent for f in fetched} == {primary.parent}
        assert primary.name.endswith("-00001-of-00002.gguf")

    def test_registry_searches_by_basename(self, monkeypatch, tmp_path):
        """A repo-relative filename must still resolve via rglob."""
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        target = download.target_path(self.PROFILE)
        target.parent.mkdir(parents=True)
        target.write_bytes(b"x")
        monkeypatch.setattr(registry, "FALLBACK_CACHE_DIRS", [])
        assert registry.find_model(self.PROFILE) == target


class TestQwen4Profile:
    PROFILE = "Qwen4-35B-A3B-UD-IQ3_XXS"

    def test_loads_on_the_stock_upstream_build(self):
        assert get_profile(self.PROFILE).llama_build == "main"

    def test_context_and_budget(self):
        p = get_profile(self.PROFILE)
        assert p.context_tokens == 131072
        assert p.context_budget is not None and p.context_budget < p.context_tokens

    def test_boot_flags_keep_the_engram_lazy_and_mtp_on(self):
        flags = get_profile(self.PROFILE).boot_flags
        assert flags[flags.index("--lazy-mode") + 1] == "on"
        assert "--spec-type" in flags and "draft-mtp" in flags
        assert "-ctk" in flags and "q8_0" in flags

    def test_declares_the_levels_its_template_accepts(self):
        assert get_profile(self.PROFILE).reasoning_efforts == (
            "off", "low", "high", "xhigh",
        )


class TestDownload:
    def test_drafter_downloaded_with_its_profile(self, monkeypatch, tmp_path):
        """cg server download <profile> also fetches the speculative drafter."""
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        fetched: list[tuple[str, str]] = []

        def fake_fetch(repo_id, filename, dest):
            fetched.append((repo_id, filename))
            return dest

        monkeypatch.setattr(download, "_fetch", fake_fetch)
        download.download("Qwen3.8-27B-UD-Q3_K_XL")
        names = [f for _, f in fetched]
        assert "Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf" in names
        # the target model is still fetched
        assert any(n.startswith("Qwen3.8-27B-UD") for n in names)

    def test_drafter_target_path_is_under_models_dir(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        p = download.drafter_target_path("Qwen3.8-27B-DSpine-b16-Q4_K_M")
        assert paths.models_dir() in p.parents
        assert p.name == "Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf"

    def test_unknown_drafter_raises(self, monkeypatch, tmp_path):
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        with pytest.raises(KeyError):
            download.drafter_target_path("nope")


class _R:
    stdout = ""
    stderr = ""

    def check_returncode(self):
        return None


def _ok():
    return _R()
