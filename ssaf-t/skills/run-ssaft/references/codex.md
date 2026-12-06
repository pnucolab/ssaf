# Codex execution

Use the same pipeline and question catalogue as on Claude Code. Only the host calls differ.

- Pass `--host codex` to bootstrap and annotation launch commands. Keep the chosen `--prefix`
  on bootstrap and launch calls. Set `annotate.host` to `codex` in this run's answers so an older
  Claude installation record cannot switch the annotation back to Claude.
- Invoke `$run-ssaft`, `$annotate-mode` or `$annotate-reference-mode`, not Claude slash commands.
  If a skill is not yet discoverable, read its SKILL.md directly. Do not reinstall for a missing
  shortcut. Missing installed files are repaired with `bootstrap.py --rewire` and checked again.
- Ask every required question with the available user-input tool. Respect its question/option
  limits by splitting a round into consecutive calls without skipping or reordering questions.
  If no question tool is available in the current mode, present the round as numbered questions
  and wait for the user's answer. Never enter Plan mode solely to access a question tool.
- For a long stage, retain the command's session ID and resume/wait that same session. Codex
  exec has no `run_in_background` flag. Keep the turn active while work is running; a final
  message does not arrange a future notification. Check status at a reasonable interval and
  bring relay questions to the user immediately. Never start duplicate stages or watchers.
- Spawn and wait with Codex's agent tools; there is no `run_in_background: false` argument.
  The CeLLMan TOML files declare `annotate_lead` and `annotate_expert` (underscores). Read
  `install.json.agent_md`, falling back to `wiring.agent_md`, to locate them. If custom types
  cannot be selected, pass the TOML's `developer_instructions` to generic agents. Preserve
  independent judges and exclusive ownership of each output directory. Queue datasets to fit
  the host's concurrency limit; do not silently reduce the requested replicate count.
- `launch_cellman.py` enables KG network access for its Codex child session only. It does not
  change the global sandbox policy. The headless child cannot obtain human approvals, so it uses
  `approval_policy="never"` inside the workspace sandbox. Managed permissions still apply. A network/authentication
  failure must be reported from the probe or caller log, not treated as a missing dataset.
  The headless caller uses the helper's read-only `modules` and `resolve-module` commands;
  native MCP tools can require interactive approval independently of shell sandbox settings.
  Interactive Codex sessions can still use the registered MCP server.
- If the probe says the configured model requires a newer Codex, update the CLI in a user-owned
  location and retry with that executable. Do not silently switch models or reinstall SSAF-T.
- A refinement uses the same host and network setting. The Codex headless command in SKILL.md
  names `annotate_lead`; read the annotation skill if a copied prompt uses a Claude slash name.

The installer supports the default user layout, a redirected `CODEX_HOME`, and opt-in
`--scope project --workdir DIR` fixtures. Project installs require a trusted project and a caller
launched inside that project's scope; prefer user scope for runs whose outputs live elsewhere.
