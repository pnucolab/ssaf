"""Host compatibility regressions. No network, real host config or package installs.

Run: python3 -m unittest discover -s tools -p 'test_*.py'
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ssaf-t" / "scripts"))
import host_runtime as hr
import launch_cellman as launch
import status

spec = importlib.util.spec_from_file_location("bootstrap", ROOT / "ssaf-t" / "bootstrap.py")
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


class HostCompatibility(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.env_patch = patch.dict(os.environ, {}, clear=True)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.home_patch = patch.object(Path, "home", return_value=self.home)
        self.home_patch.start()
        self.addCleanup(self.home_patch.stop)
        self.source = self.root / "source"
        self.venv = self.root / "env"
        self.log = self.root / "install.log"
        for name in bootstrap.CELLMAN_SKILLS:
            p = self.source / "CeLLMan" / "skills" / name / "SKILL.md"
            p.parent.mkdir(parents=True)
            p.write_text(f"---\nname: {name}\ndescription: test\n---\nInstructions\n")
        for name in bootstrap.CELLMAN_AGENTS:
            for suffix in (".md", ".toml"):
                p = self.source / "CeLLMan" / "agents" / (name + suffix)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('name = ' + json.dumps(name.replace("-", "_")) + '\n'
                             'description = "test"\ndeveloper_instructions = "test"\n')
        server = self.source / "CeLLMan" / "mcp" / "cellman_kg_mcp.py"
        server.parent.mkdir()
        server.write_text("# test\n")

    def wire(self, host="codex", project=None, copy=False):
        base = self.home / ".claude" if host == "claude" else self.home
        with patch.object(bootstrap, "say"), patch.object(bootstrap, "run") as run:
            run.return_value.returncode = 0
            return bootstrap.wire(host, base, self.source, self.venv, copy, self.log, project)

    def test_full_access_codex_wins_over_installed_claude(self):
        with patch.dict(os.environ, {"CODEX_THREAD_ID": "test"}), \
                patch.object(bootstrap, "claude_cli", return_value="claude"):
            self.assertEqual(bootstrap.detect_host()[0], "codex")

    def test_claude_session_keeps_priority(self):
        with patch.dict(os.environ, {"CLAUDECODE": "1", "CODEX_THREAD_ID": "inherited"}):
            self.assertEqual(bootstrap.detect_host()[0], "claude")

    def test_default_codex_installs_complete_bundle(self):
        self.wire()
        result = bootstrap.check_wiring("codex", self.home)
        self.assertEqual(len(result["agent_md"]), 2)
        self.assertTrue((self.home / ".agents/skills/run-ssaft/SKILL.md").is_file())
        cfg = tomllib.loads((self.home / ".codex/config.toml").read_text())
        self.assertIn("cellman-kg", cfg["mcp_servers"])
        self.assertNotIn("sandbox_workspace_write", cfg)

    def test_redirected_home_is_used_for_mcp_too(self):
        custom = self.root / 'custom "quoted" home'
        with patch.dict(os.environ, {"CODEX_HOME": str(custom)}):
            self.wire()
            result = bootstrap.check_wiring("codex", custom)
            self.assertEqual(result["skills_dir"], str(custom / "skills"))
            cfg = tomllib.loads((custom / "config.toml").read_text())
            self.assertEqual(cfg["mcp_servers"]["cellman-kg"]["env"]["CELLMAN_PYTHON"],
                             str(self.venv / "bin/python"))
        self.assertFalse((self.home / ".codex/config.toml").exists())

    def test_project_scope_does_not_follow_redirected_home(self):
        project, custom = self.root / "project", self.root / "custom"
        with patch.dict(os.environ, {"CODEX_HOME": str(custom)}):
            self.wire(project=project)
            bootstrap.check_wiring("codex", project, project=project)
        self.assertTrue((project / ".agents/skills/run-ssaft/SKILL.md").is_file())
        self.assertTrue((project / ".codex/config.toml").is_file())
        self.assertFalse(custom.exists())
        self.assertFalse((self.home / ".codex").exists())

    def test_rewire_updates_owned_mcp_paths_and_preserves_other_settings(self):
        self.wire()
        cfg = self.home / ".codex/config.toml"
        cfg.write_text(cfg.read_text() + 'startup_timeout_sec = 60\n[other]\nvalue = "keep"\n')
        replacement = self.root / 'new "quoted" source'
        bootstrap.register_mcp("codex", replacement, self.venv, self.log)
        # A missing MCP script deliberately leaves registration alone.
        (replacement / "mcp").mkdir(parents=True)
        (replacement / "mcp/cellman_kg_mcp.py").write_text("# test\n")
        bootstrap.register_mcp("codex", replacement, self.venv, self.log)
        parsed = tomllib.loads(cfg.read_text())
        self.assertEqual(parsed["mcp_servers"]["cellman-kg"]["args"],
                         [str(replacement / "mcp/cellman_kg_mcp.py")])
        self.assertEqual(parsed["mcp_servers"]["cellman-kg"]["startup_timeout_sec"], 60)
        self.assertEqual(parsed["other"]["value"], "keep")

    def test_existing_network_policy_preserved_but_child_has_network(self):
        cfg = self.home / ".codex/config.toml"
        cfg.parent.mkdir()
        original = '[sandbox_workspace_write]\nnetwork_access = false\n'
        cfg.write_text(original)
        self.wire()
        self.assertTrue(cfg.read_text().startswith(original))
        before = cfg.read_bytes()
        self.wire()
        self.assertEqual(cfg.read_bytes(), before)
        cmd = hr.codex_command("codex", self.root, "annotate")
        self.assertIn("sandbox_workspace_write.network_access=true", cmd)
        self.assertIn("workspace-write", cmd)

    def test_missing_annotation_skill_and_agent_fail_check(self):
        self.wire()
        for path in (self.home / ".agents/skills/annotate-mode",
                     self.home / ".codex/agents/annotate-lead.toml"):
            path.unlink()
            with self.assertRaises(bootstrap.Fail):
                bootstrap.check_wiring("codex", self.home)
            self.wire()

    def test_broken_symlink_fails_check(self):
        self.wire()
        (self.source / "CeLLMan/agents/annotate-expert.toml").unlink()
        with self.assertRaises(bootstrap.Fail):
            bootstrap.check_wiring("codex", self.home)

    def test_copy_install_is_valid(self):
        self.wire(copy=True)
        bootstrap.check_wiring("codex", self.home)
        self.assertFalse((self.home / ".agents/skills/run-ssaft").is_symlink())

    def test_claude_wiring_unchanged_and_no_codex_config_created(self):
        result = self.wire("claude")
        self.assertEqual(result["skills_dir"], str(self.home / ".claude/skills"))
        self.assertTrue(all(p.endswith(".md") for p in result["agent_md"].values()))
        bootstrap.check_wiring("claude", self.home / ".claude")
        self.assertFalse((self.home / ".codex").exists())

    def test_host_selection_respects_explicit_run_choice(self):
        prefix = self.root / "prefix"
        prefix.mkdir()
        (prefix / "install.json").write_text(json.dumps({"host": "claude"}))
        cfg = {"annotate": {"host": "codex"}}
        self.assertEqual(launch.resolve_host(None, cfg, prefix)[0], "codex")
        self.assertEqual(launch.resolve_host("claude", cfg, prefix)[0], "claude")

    def test_codex_and_claude_prompts_keep_scientific_inputs(self):
        cfg = {"annotate": {"replicates": 3}, "species": "mouse", "organ": "kidney",
               "python": str(self.venv / "bin/python"), "platform": "xenium",
               "dimension": 3, "run_dir": str(self.root / "run")}
        helper = self.source / "CeLLMan/scripts/helper.py"
        claude = launch.build_prompt(cfg, self.root, "claude", helper, ["sample"])
        codex = launch.build_prompt(cfg, self.root, "codex", helper, ["sample"])
        self.assertTrue(claude.startswith("/annotate-mode "))
        self.assertTrue(codex.startswith("$annotate-mode "))
        self.assertIn("run_in_background: false", claude)
        self.assertNotIn("run_in_background: false", codex)
        self.assertEqual(claude.split("## Where CeLLMan is")[0][1:],
                         codex.split("## Where CeLLMan is")[0][1:])
        direct = launch.build_prompt(cfg, self.root, "codex", helper, ["sample"], True)
        self.assertNotIn("relay.py ask", direct)
        self.assertNotIn("run_in_background: false", direct)

    def test_probe_uses_run_settings_and_preserves_api_error(self):
        failure = subprocess.CompletedProcess([], 1, "ERROR: model requires a newer CLI\n",
                                              "warning " * 1000)
        with patch.object(launch.subprocess, "run", return_value=failure) as run:
            ok, reason = launch.headless_works("codex", "codex", self.root, "test-model")
        self.assertFalse(ok)
        self.assertIn("requires a newer CLI", reason)
        cmd = run.call_args.args[0]
        self.assertIn("test-model", cmd)
        self.assertIn(str(self.root), cmd)
        self.assertIn("sandbox_workspace_write.network_access=true", cmd)

    def test_both_event_formats_and_long_records(self):
        p = self.root / "caller.jsonl"
        for event in ({"type": "result", "result": "DONE " + "x" * 1000},
                      {"type": "item.completed", "item": {"type": "agent_message", "text": "DONE " + "x" * 1000}}):
            p.write_text(json.dumps(event) + "\n")
            self.assertTrue(status.caller_result(p).startswith("DONE"))
        p.write_text(json.dumps({"type": "turn.failed", "error": {"message": "model unavailable"}}))
        self.assertEqual(status.caller_result(p), "model unavailable")

    def test_choice_prompt_enabled_once_and_user_opt_out_respected(self):
        cfg = self.root / "config.toml"
        self.assertTrue(bootstrap.enable_choice_prompt(cfg).startswith("enabled"))
        self.assertTrue(tomllib.loads(cfg.read_text())["features"]
                        [bootstrap.CHOICE_FEATURE])
        # Idempotent: a second install must not append a duplicate key, which is a TOML error.
        self.assertEqual(bootstrap.enable_choice_prompt(cfg), "already set")
        tomllib.loads(cfg.read_text())

        # A user who turned it off keeps it off, and unrelated settings survive.
        cfg.write_text('model = "gpt-5"\n\n[features]\n'
                       + bootstrap.CHOICE_FEATURE + ' = false\nother = true\n')
        self.assertEqual(bootstrap.enable_choice_prompt(cfg), "already set")
        parsed = tomllib.loads(cfg.read_text())
        self.assertFalse(parsed["features"][bootstrap.CHOICE_FEATURE])
        self.assertTrue(parsed["features"]["other"])
        self.assertEqual(parsed["model"], "gpt-5")


if __name__ == "__main__":
    unittest.main()
