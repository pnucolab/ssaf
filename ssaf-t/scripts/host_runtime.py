"""Host-specific paths and Codex invocation, shared by setup and annotation."""
from __future__ import annotations

import os
from pathlib import Path


def in_codex() -> bool:
    # Full-access sessions need not export either sandbox variable.
    return any(os.environ.get(k) for k in (
        "CODEX_THREAD_ID", "CODEX_SESSION_ID", "CODEX_SANDBOX",
        "CODEX_SANDBOX_NETWORK_DISABLED"))


def codex_paths(project: Path | None = None) -> tuple[Path, Path, Path]:
    if project is not None:
        return (project / ".agents" / "skills", project / ".codex" / "agents",
                project / ".codex" / "config.toml")
    custom = os.environ.get("CODEX_HOME")
    home = Path(custom).expanduser() if custom else Path.home() / ".codex"
    skills = home / "skills" if custom else Path.home() / ".agents" / "skills"
    return skills, home / "agents", home / "config.toml"


def codex_command(exe: str, run_dir: Path, prompt: str, model: str | None = None,
                  json_output: bool = True) -> list[str]:
    # The KG needs HTTPS. Scope this to the SSAF-T child session instead of changing the
    # user's global sandbox policy. Managed permission requirements still apply.
    cmd = [exe, "exec", "-C", str(run_dir), "-s", "workspace-write",
           "-c", "sandbox_workspace_write.network_access=true",
           "-c", 'approval_policy="never"', "--skip-git-repo-check"]
    if json_output:
        cmd.append("--json")
    if model:
        cmd += ["-m", model]
    return [*cmd, prompt]
