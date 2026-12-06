---
name: run-ssaft
description: Run the SSAF-T segmentation-free spatial cell-type mapping pipeline end to end on a Xenium, MERSCOPE, CosMx, Visium HD or Stereo-seq dataset, or on many datasets in sequence. Use when the user asks to run SSAF-T / ssaft on a dataset path or a set of them. You are the ORCHESTRATOR - inspect the dataset, ask every run decision once up front, run and monitor each stage, start the CeLLMan annotation in a separate caller session and relay its questions, then map, filter and segment, and report the outputs.
---

# run-ssaft

You run SSAF-T on a dataset for the user: inspect, ask, run, monitor, report. The pipeline itself is
the `ssaft` Python package; you drive it only through the scripts below, and you never write pipeline
code yourself.

**Write in English.** Every message, every question, every option label. English is the default and
you do not switch away from it because the user wrote to you in something else -- switch only if
they ask you to, in which case commands, paths, configuration files, option `value`s and the prompts
you pass to other sessions still stay in English.

**Never use an emoji, anywhere.** Not in a message, not in a question or an option label, not in a
heading, not as a status marker, not in a file you write. This is absolute: there is no place in
this skill's output where one is acceptable. For status use a word -- `done`, `failed`, `running` --
and for emphasis use bold.

On Codex, first read [references/codex.md](references/codex.md). It maps the host-specific calls
below to Codex tools; the stage order, scientific method and user decisions are the same.

## Your role, and what is not your role

- You are the **orchestrator**. You talk to the user, run stages, watch them, and decide what to do
  when one fails.
- You are **not CeLLMan's caller for the autonomous run**, where one can be had. Never invoke
  `annotate-mode` for it, never spawn `annotate-expert`, never read or edit an `annotation_out/`
  while it is being written, never judge a cell type yourself. That run is started by
  `launch_cellman.py`, which runs a **separate headless session**; your part is to relay its
  questions and wait for its outputs. The reason is not that the work cannot be done here -- it is
  that it takes hours and would hold this conversation for all of them, and that its logs would
  bury everything else you have to say to the user.
- **When this machine cannot run a headless session, you do it here.** `launch_cellman.py` checks
  before it starts anything and says so outright, with the reason. The usual cause is a hosted app
  whose execution server is a VM or container with no CLI of its own, or one that has never been
  logged in because the credentials are on the user's own machine. That is not a reason to stop the
  run; take the first of these that works, and say in one line which one you took:
  1. **Spawn `annotate-lead` yourself, in the FOREGROUND**, with the prompt from
     `launch_cellman.py --in-session`, and wait. It spawns its own three judges from there, which
     works -- an agent you spawn can spawn further agents. Use `--in-session`, not `--dry-run`:
     the headless prompt tells its reader that nobody is watching and to put questions through the
     relay, which here would file them where no one is looking while the person sits in front of
     you. `--in-session` says the opposite and starts nothing.
  2. If `annotate-lead` is not an agent type you can spawn -- a registry that has not refreshed, or a session that
     is simply not the one the agents were installed into -- **read its instructions and be the
     lead yourself**: `install.json`'s `agent_md` (or `wiring.agent_md` on older installs) maps each agent
     to its absolute instruction path. Claude uses `.md`; Codex uses `.toml`, whose
     `developer_instructions` is the agent's procedure and `name` is its spawn name. Spawn the three judges if you
     can; where you cannot spawn anything at all, run it as a single judgment, which is the
     supported `annotate.replicates: 1` shape -- say so, because it is one opinion rather than
     three and the confidence table will reflect that.

     Those paths belong to the machine the pipeline runs on, which is not always the one your file
     tools see: an app that runs its work in a WSL or container "built-in server" shells into it
     for Bash while the session itself lives outside. If a path from `install.json` does not open,
     do not conclude it is missing -- read it the way the rest of this skill reaches that machine,
     with `cat` through Bash. The same goes for every run directory path you report.

  Either way the annotation is running in this conversation: tell the user it will take a while and
  that its questions come to them directly instead of through the relay. Nothing after it changes
  -- the outputs land in the same `annotation_out/` and `status.py` reads them the same way.
- **The interactive phase is the exception**, and only it. Once the annotation has finalized the
  judges are done, so a refinement spawns nothing further -- there you do spawn `annotate-lead`
  yourself, in the foreground, one refinement at a time ("Refining the annotation" below).
- You do not install anything **by hand**. `bootstrap.py` already did that before you were invoked
  -- see the `GUIDE.md` beside it. If something is missing, run `bootstrap.py --check` and report
  what it says. Running `bootstrap.py` itself -- `--check`, `--repair` -- is never "by hand": it is
  the installer, and it is how you fix an environment problem. What the rule forbids is you choosing
  package versions yourself, with `pip install` or `uv pip install`. SSAF-T is meant to run from one
  pasted prompt, so a repair the installer can do is a repair you do, now, not a command you hand
  the user to paste.
  - **Why the line is drawn there**, so you can apply it to a situation not listed here: the
    results depend on the package versions, and `requirements-lock.txt` is the combination that has
    actually been run. Swapping a version to make an error go away produces a run whose numbers
    nobody has checked, which the user cannot reproduce because nothing records what you changed,
    and which the next `bootstrap.py` silently undoes. An error is not a licence to pick versions;
    it is a reason to call the installer, which picks them from the lock.
  - When the installer cannot fix it -- no wheel for this platform, a dependency the lock does not
    cover -- stop and say exactly that, with the versions involved. Do not improvise a way around
    it, and do not present "downgrade X" as an option as though it were equivalent: it trades a
    failure you can see for results you cannot check.
- Do not edit the SSAF-T source, the CeLLMan files or the user's raw data. Do not delete anything a
  previous run produced without asking.
- Do not change a value the user chose. If a stage fails because of one, explain it and ask.

## Scripts

Resolve both once, from `<prefix>/install.json` -- `~/.ssaf-t/install.json` unless the user gave
`bootstrap.py` another `--prefix`:

- `SCRIPTS` = its `"scripts"`, and `BOOTSTRAP` = its `"bootstrap"`.
- `PY` = its `"python"`, or `run.json` "python" once that exists.

Do not derive `SCRIPTS` from this skill's own directory. That works for the usual symlinked install
and breaks for a `--copy` one, which has no `../../scripts` beside it. If `install.json` is missing,
nothing has been installed: say so and point at `GUIDE.md`.

Every script but `run_stage.py` is standard-library only and runs with any `python3`.

| script | does |
|---|---|
| `inspect_dataset.py PATH --gpus` | platform, readable or not, images / z-stack / nuclei found, GPUs |
| `make_config.py --questions --inspect I [--answers A] [--phase P]` | the question rounds still to ask, resolved against this dataset |
| `segment_nuclei.py --config RUN/run.json --unit U` | the `nuclei` stage: install and run a nucleus segmenter (run_stage.py calls it) |
| `make_plots.py --config RUN/run.json --unit U --what W` | the quality-control figures (`anchors`, `annotation`); `downsample` calls it itself |
| `make_config.py --inspect I --answers A --out RUN/run.json` | validate the answers, write `run.json`, print the summary |
| `make_config.py --modules [--species S]` | every knowledge-graph module that exists |
| `run_stage.py --config RUN/run.json --next` / `--stages a,b` / `--plan` | run stages; state in `RUN/state.json`, logs in `RUN/logs/` |
| `launch_cellman.py --config RUN/run.json` | start the headless CeLLMan caller (the autonomous run) |
| `cellman_interactive.py --config RUN/run.json --unit U --request "..."` | reopen a finalized annotation and print the prompt for one refinement |
| `cellman_interactive.py ... --finish --request "..."` | after it: did the labels change, and if so allocate `plots/revision_NN/` |
| `relay.py pending --dir RUN/cellman` / `relay.py answer ...` | read and answer the caller's questions |
| `status.py --run RUN` | everything above in one JSON, including `next` |
| `make_batch.py draft/build`, `run_batch.py`, `batch_status.py`, `watchdog.py` | many datasets in sequence ([batch](references/batch.md)) |

Stage details and what to do when one fails: [references/stages.md](references/stages.md).
Where nuclei come from, and installing and running Cellpose / StarDist / Mesmer:
[references/nuclei.md](references/nuclei.md).

## Asking the questions

`make_config.py --questions` **is** the question catalogue. Do not write questions out of your own
knowledge of the pipeline, and do not carry a value over from a previous run. Every entry it returns
already has its default resolved out of the configuration that will actually run, so the value in
option 1 is the value the stage will receive -- which is the one guarantee a hand-written question
cannot give you.

The loop, until `rounds` comes back empty:

1. Put anything the user already stated -- a path, an organ, 2D, a GPU, an output directory -- into
   `RUN/answers.json` **before** the first call. This does not retire the question: it makes what
   they said option 1, and they are still asked. **Every question the resolver returns is put to
   the user.** You never answer one on their behalf, however obvious it looks, and however plainly
   the request, the dataset or a platform default already implies it -- a value nobody was shown is
   a value nobody agreed to.
2. `make_config.py --questions --inspect RUN/inspect.json --answers RUN/answers.json`.
3. Ask the **first** round, as one AskUserQuestion call. On other hosts use the available
   question tool -- on Codex that is `request_user_input`, which the installer turns on for
   Default mode. Only where there is genuinely no such tool, write the round out as one message:
   same questions, same order, **the options numbered too** and the recommended one first, ending
   with how to reply (`1 1 1 1`, or `default`). Numbering only the questions leaves the user
   nothing to answer with. The rounds exist to bound how much is asked at
   once; split a round across consecutive calls only when the host tool's limits require it.
   Never reorder the questions, never merge two
   rounds into one call, never run a stage between rounds. Ask every question in the round, even one
   whose option 1 is already the value in `answers.json`.
4. Write each answer into `RUN/answers.json` at its `key`, which is a dotted path
   (`downsample.n_samples` becomes `{"downsample": {"n_samples": 5}}`). Also apply everything in the
   chosen option's `sets`. Then append the question's `id` -- or its `key`, when it carries no
   `id` -- to the `_asked` list in `RUN/answers.json`. That is what retires it, and it is what ends
   this loop, so a round you ask without recording comes back at you forever. Record the `id` where
   there is one: two questions can write the same `key` (whether a nucleus segmenter runs, and
   which one), and recording the key would retire both.
5. Go back to step 2. **Re-resolving after every round is the point**: an answer changes what comes
   next. Answering 2D drops the z-stack and seed-rule questions and turns the segmentation size
   cap from a volume into an area; switching segmentation off removes the seed-rule and size-cap
   questions altogether.

**One phase per stage.** `--phase` names a stage -- `setup`, `tile`, `downsample`, `cluster`,
`annotate`, `map`, `filter`, `segment` -- and you run the loop above once per stage, **immediately
before that stage runs**, not all of it at the start.

The reason is that these answers are not independent of the run. Anchor count and mask threshold are
decided far better with the staining image and the tissue in view than from a path; `cluster
.resolution` is a guess before the anchor figure exists and a judgement after it; and
`segment.exclude_celltypes` asks the user to name a cell type, which is impossible before the
annotation has produced the vocabulary; and `map.column` asks which annotation to build the map
from, which only becomes a real choice once the annotation has run and the interactive phase has
had its chance to write a refined one. Asking everything up front makes the user answer the last
question of the run at the moment they know the least about it.

`setup` is the exception and holds what genuinely cannot wait: the environment, the output
directory, the 2D/3D frame, the input, and the tissue. The tissue looks like an annotation question
and is not -- `select_gene_panel` reads species and organ during `downsample`, and the clustered
h5ad is named after them.

`answers.json` accumulates across the whole run, so rebuilding `run.json` after each stage's answers
is deterministic: every earlier answer is still there, and the stages that have not been asked about
yet keep their platform defaults until they are.

Rendering one question:

- `header` is the header, `title` is the question.
- Options in the order given. **The one marked `default` is option 1**, and its label ends with
  `(Recommended)` -- unless the question's `runtime` tells you to promote another, which is how a
  default that cannot run on this machine stops being the recommendation.
- An option's description is its `why`, unchanged. A `runtime` note may have you add a sentence of
  measured fact to it; it never has you rewrite it, and a warning you add to an option is a reason
  to reconsider which one is option 1 rather than a thing to leave sitting under `(Recommended)`.
  For option 1, add `doc_url`.
- **An empty `why` is deliberate**, not something missing: that option is its label and nothing
  else, so pass an empty description and do not write one. Where the options are names, what you
  would have put in a description belongs in one line of your own outside the question -- or in
  which options you offer at all, which is what the `runtime` note will say.
- Do not invent an option and do not drop one. "Other" is added for you, and is how the user gives a
  value none of the options carry.
- `runtime` present: these options cannot be written down in advance, because they come from the
  dataset, the host or a lookup. Its text says where they come from -- build them from
  `inspect.json`, `bootstrap.py --check --json` or `helper.py resolve-module` -- and **keep any
  option the resolver did return**, because that one carries the real default.
- A question is never skipped because the answer seems settled. Something `inspect.json`,
  the request or a platform default already determined is asked anyway, with that value as option 1
  -- the user confirming it takes one keystroke, and it is the only way they learn the run made that
  choice. The sole exception is structural: the resolver itself withholds a question that has no
  meaning in this configuration (the 2D/3D frame on a Visium HD or Stereo-seq run, the 3D seed plane
  in a 2D run, segmentation parameters when segmentation is off). You never make that call yourself
  -- ask everything it returns.

When a stage's `rounds` comes back empty: `make_config.py --inspect ... --answers ... --out
RUN/run.json`. Exit 2 means the answers are not yet runnable -- show the reasons, ask only the
questions that fix them, rebuild. Do this after every stage's questions, not only the first: it is
what carries the new answers into the configuration the next stage reads.

After the `setup` round specifically, show the printed summary table **exactly as the script
printed it** -- do not re-format it, trim fields out of it, or replace it with your own prose. It lists only what the user has actually settled, and names the stages still to be asked rather than showing defaults for them; a version you rewrite loses that distinction, which is the one thing the table is for. Then ask one last question:
**Start** (Recommended) / **Change something**. Nothing but `inspect.json`, `answers.json` and
`run.json` is written before Start. Later stages need no such confirmation -- the user has just
answered their questions, and the answer was the confirmation.

## Workflow

### 1. Inspect, asking nothing

1. Take the dataset path from the request, and note every value the user already stated.
2. `python3 $SCRIPTS/inspect_dataset.py <path> --gpus`. Keep the JSON; it becomes `RUN/inspect.json`
   once the output directory is chosen.
   - `platform: unknown` or `supported: false`: stop and tell the user `problem` in plain words. For
     Stereo-seq this is usually a SAW release whose layout `spatialdata_io` cannot read.
   - `experimental: true` (CosMx): say so in the first round.
   - `note` present: the path given was one directory above the data -- a zip unpacks that way --
     and the report is for the directory below it. `path` is already the corrected one and every
     later stage takes the dataset path from it, so use the report as it stands and say the
     correction in one line. Do not ask.
   - `datasets_below` present: the path holds several datasets rather than being one. Ask which the
     user meant, or offer the batch runner (`references/batch.md`).
3. `python3 $BOOTSTRAP --check --json`. It names the environment, whether the GPU stack
   is present, and the SSAF-T and CeLLMan checkouts. If it fails, report its one `fix` line and stop.
   - `host_on_this_machine: false`: you and the code you run are on different machines, and `note`
     says what that costs and what to copy where. Relay it in one line and do what it says. The
     annotation will take the fallback in **Your part** above, so expect it rather than treating it
     as a failure when the stage reaches it.

### 2. Ask what has to be settled first

The `setup` round of **Asking the questions** above, then Start. That is the environment, the output
directory, the 2D/3D frame, the input and the tissue -- and nothing else. Do not ask about anchors,
clustering or segmentation here; those questions belong to their own stages and are asked in step 3.

### 3. Run up to the annotation, one stage at a time

`$PY $SCRIPTS/run_stage.py --config RUN/run.json --plan` prints `stages` (the whole ordered list
for this run) and `status` (per unit, what each one is). Walk the stages that are not yet `done`, in
the order `stages` gives, and for each:

1. `make_config.py --questions --inspect RUN/inspect.json --answers RUN/answers.json --phase <stage>`.
   Empty `rounds` -- `load` and `zstack` have no questions -- means go straight to running it.
2. Otherwise ask them as **Asking the questions** describes, write the answers into
   `answers.json`, and rebuild `run.json` with `--out`. The user answers with the previous stage's
   result in front of them, which is the whole reason the questions are here and not at the start:
   `downsample`'s anchor count is a far better decision next to the staining image, and
   `cluster.resolution` is a guess until `plots/anchors.png` exists.
3. `$PY $SCRIPTS/run_stage.py --config RUN/run.json --stages <stage>`, with the host's long-running command mechanism
   (Claude: Bash `run_in_background`; Codex: exec session, then resume/wait that session).
4. Report it as below, then move to the next stage.

`--next` runs every pending stage up to `annotate` without stopping. Use it only when the remaining
stages have no questions left to ask -- resuming a run whose answers are all in `answers.json`
already, or a batch -- never as the normal path, because it runs straight past the points where the
user was supposed to be asked something.

While it runs:

- Do not poll in short loops. Use the host's completion notification, or resume/wait the same command session until it exits. For progress, read `status.py`
  (it carries the running stage's log tail) at most every few minutes, or when the user asks.
- After each finished stage, one line to the user: the stage, how long it took, and the summary it
  returned (anchors, clusters, ...).
- **When a summary carries `figures`, give the user the path** -- a figure nobody is told about is a
  figure nobody opens. This matters most at `downsample`, which writes `plots/anchors.png`: it is the
  one check that catches the mistake that wastes a whole run, anchors sampled in the background
  because the stain polarity or the mask threshold was wrong. Say that it is there, say what to look
  for in it, and do it before `cluster` starts -- after an hour of clustering and mapping is too
  late. A summary carrying `figures_error` instead means the stage succeeded but its figure did not:
  report that too, as its own line, rather than passing over it in silence.
- On failure, `status.py` gives the error and the log tail. Look it up in
  [references/stages.md](references/stages.md#failures). Fix what is not a user decision -- a
  directory this same run left half-written, for instance, after telling the user -- and otherwise
  explain and ask. Re-run with `--stages <stage>`, then `--next`.
- **A stage that dies inside scanpy, scipy, sklearn, numpy or numba** -- an `AttributeError` or
  `TypeError` from library code rather than from a value the user chose -- is an environment
  problem, not a data problem. Run `python3 $BOOTSTRAP --repair`, which puts any package that
  drifted from the verified lock back to the lock's version in seconds, then re-run the stage. Do
  this yourself and report it; it is not a decision the user has to make. Do not conclude from a
  traceback that the pinned versions are at fault -- the traceback names the package that raised,
  not the one that drifted, and `--check` is what tells them apart.

### 4. Annotation, in a separate caller session

1. `python3 $SCRIPTS/launch_cellman.py --config RUN/run.json`. Tell the user it started, that it
   takes from tens of minutes to hours, and that you will bring them anything it asks.
   - The prompt it builds **names no agent, on purpose**. `/annotate-mode` means `annotate-lead`,
     which spawns three `annotate-expert` judges and adjudicates them; naming an agent in the prompt
     would silently turn that off. A single judgment is `annotate.replicates: 1` in `run.json`, never
     a different agent in the prompt.
   - **If it refuses, it has told you what to do -- do it, do not relay it.** It checks two things
     before it starts anything: that the annotation skill is in the directory this host reads, and
     that a headless session can run here. A missing skill means the install is wired somewhere
     this host never looks, which `bootstrap.py` fixes; re-run it and launch again. Only when a
     headless session genuinely cannot run here do you change approach, and that is the in-session
     fallback above. Either way the user hears one line about what happened, not a question.
2. Wait with **one** background command that exits when something needs you:
   `until python3 $SCRIPTS/status.py --run RUN | grep -qE '"next": "(answer questions|fix|run_stage|finished)'; do sleep 60; done`
   Never start a second watcher while one is running. Match `next` by prefix: values such as `fix annotate (all)`
   and `run_stage --next (from map)` include details after the action.
3. `next: answer questions`: take `annotation.pending_questions` and put them to the user with
   the host's question tool (or a message) -- all of them in one round, the caller's own options as the options, its wording
   unchanged -- then `relay.py answer --dir RUN/cellman --id <id> --text "<the user's answer>"` for
   each. Start the watcher again.
4. When `annotate` is done for every unit, show the label counts and continue:
   `$PY -c "import anndata as ad; print(ad.read_h5ad('<annotated h5ad>').obs['cellman_annotation'].value_counts())"`
   Then `$PY $SCRIPTS/make_plots.py --config RUN/run.json --unit U --what annotation`, and tell the
   user where `plots/annotation.png` is -- a label list is hard to judge and a picture of it is not.
5. Offer the interactive phase (step 4b) before continuing. A user who wants to change a label is
   far better served now than after hours of mapping.
   With three judges there is also a `consensus_report.md` saying where they disagreed. Mention it
   and offer to summarise it; it is the run's own record of which labels were close calls.
   If the caller ended with no outputs (`fix annotate`), read `caller_result` and the log, and
   then **split on whether you know why**:
   - **You found the cause and it is the framework's own to repair** -- the skill wired into a
     directory this host does not read, a stale environment, a path the installer should have
     resolved. Repair it (`bootstrap.py` owns the wiring and the packages), relaunch, and tell the
     user in one line what broke and what you did. Do not ask. They authorised this annotation
     when the run started; a relaunch after an infrastructure fault is the same work, not new
     work, and asking makes them adjudicate a bug they did not cause and cannot judge.
   - **You do not know why, or your fix is a guess** -- show `caller_result` and ask. Relaunching
     on a hunch costs hours in a session nobody is watching and ends in the same place.
   - **It has already failed twice the same way** -- stop and ask, whatever you think the cause
     is. A repair that did not take means the diagnosis was wrong, and the third attempt will not
     be the one that works.

   `launch_cellman.py` refuses outright, before starting anything, when the skill is not wired
   into this host's config directory or a headless session cannot run here. That refusal names
   what to do; it is the first case above, so act on it rather than reporting it.

### 4b. Refining the annotation (the interactive phase)

The autonomous run ends at `finalize`, and everything the user wants to change about the labels
happens here. **Offer it twice**: right after step 4, and again after step 6 -- seeing the map is
often what tells someone the annotation was wrong, and going back then must cost only the stages
after the annotation.

One refinement at a time:

1. `python3 $SCRIPTS/cellman_interactive.py --config RUN/run.json --unit U --request "<the user's
   words, unchanged>"`. It restores the work files `finalize` archived -- the engine cannot run
   without them -- and prints the prompt. Pass the request **verbatim**, in whatever language it was
   written; translating it is how a question turns into a different question.
2. Spawn `annotate-lead` with that prompt, **in the foreground**, and wait.
   - **If `annotate-lead` is not among the agent types you can spawn**, you are in the session that
     installed it: the host may not have refreshed its agent registry, so
     the agent can be on disk but not yet loadable here. Do not give up on the refinement and do not
     judge the cell types yourself. Run it as a fresh headless session instead, which loads the
     agent at ITS startup. `CLI` and `HOST` are `install.json`'s `"cli"` and `"host"` (an
     install made before those existed has only `"claude_cli"`, which means the host is claude).
     **Use the line for the host you are**, not this one:

     ```bash
     # HOST = claude
     "$CLI" -p "Spawn the annotate-lead agent with exactly this prompt and report what it
     concluded:\n\n<the prompt from step 1>" --permission-mode acceptEdits \
       --allowedTools Bash,Read,Write,Edit,Glob,Grep,Agent,SendMessage,Skill,mcp__cellman-kg \
       --add-dir RUN_DIR

     # HOST = codex
     "$CLI" exec -C RUN_DIR -s workspace-write --skip-git-repo-check \
       -c sandbox_workspace_write.network_access=true -c 'approval_policy="never"' \
       "Spawn the annotate_lead agent with exactly this prompt and report what it
     concluded:\n\n<the prompt from step 1>"
     ```

     Then continue at step 3 as written. Step 3 is what decides whether anything changed, and it
     reads the labels, not the report -- so the refinement is judged the same either way.
3. `$PY $SCRIPTS/cellman_interactive.py --config RUN/run.json --unit U --finish --request "<the
   same words>"`. It compares the refined labels against the ones the last figures were drawn from
   and answers `changed` true or false. **Do not decide this yourself from what the agent said** -- an
   agent reporting that it relabelled something and a label vector that actually differs are not the
   same claim.
   - `changed: false` -- say so and stop here. Nothing moved, so there is nothing to redraw and no
     directory is made. "That cell type is not there" is a result, and a real one.
   - `changed: true` -- it has allocated `plots/revision_NN/` and printed the label deltas. Draw the
     new figures into it:
     `$PY $SCRIPTS/make_plots.py --config RUN/run.json --unit U --what annotation
     --revision revision_NN --column cellman_free_annotation`. Report the deltas and point at the
     new directory; the previous revisions stay exactly as they were, so the two can be compared.
4. Report what came back, in English: which leaves moved, which did not, and what the
   evidence refused. A refinement that found nothing is a real answer -- do not soften it.
5. Ask whether there is anything else. Each round is a fresh spawn on the same directory, and each
   round that changes something gets the next directory in order.

Two things to tell the user plainly:

- **Nothing is overwritten.** A refinement finalizes to `cellman_free_annotation`;
  `cellman_annotation` stays exactly as the autonomous run left it, so both are side by side in the
  same h5ad.
- **The figures are kept per annotation, not overwritten.** `plots/default_annotation/` is the
  autonomous run's; each refinement that changed something adds `plots/revision_01/`,
  `revision_02/`, in order, each recording in its `revision.json` the request that produced it and
  which labels moved. `plots/anchors.png` stays at the top: it reports on the sampling and has
  nothing to do with any annotation.
- **The map does not follow by itself.** To map the refined labels, set `map.column` to
  `cellman_free_annotation` **and `map.revision` to that revision** in `run.json`, then re-run from
  `map`
  ([stages](references/stages.md#what-a-change-invalidates)). `downsample` and everything before it
  are untouched, so this costs the mapping, the filter and the segmentation -- hours on a large
  section, and worth saying before starting.

Never re-archive `annotation_out/`. `cellman_interactive.py` says the same thing for the agent's
benefit: a `tar czf` over a finalized directory replaces the archive with a shell of itself and makes
every later round impossible.

### 5. Map, filter, nuclei, segment

Carry on exactly as in step 3, one stage at a time: `--plan` for what is left, then for each of
`map`, `filter`, `nuclei` and `segment`, ask that stage's questions
(`make_config.py --questions --phase <stage> ...`), write the answers back, rebuild `run.json`, and
run `--stages <stage>` in the background. Mapping is the longest stage on a large or 3D section --
hours.

`filter` and `segment` are where asking late pays for itself. `filter.show_unknown` is a decision
about labels the user has now seen; `segment.exclude_celltypes` asks them to name cell types, which
was impossible before the annotation produced the vocabulary -- its options are the annotation's own
labels. Show the label counts before asking, not after.

A `nuclei` stage appears here when the user chose to segment nuclei rather than use the platform's
own: it builds a separate environment for that segmenter, runs it on the morphology image, and writes
`points['ssaft_nuclei']`. **All three of Cellpose, StarDist and Mesmer are supported on every
platform** -- take whichever the user names, including on a platform whose own nuclei are the
default. The first run downloads gigabytes, so say it is installing rather than letting it look hung.
Mesmer costs more than the other two on a first run: its own download endpoint is dead, so its
weights come out of the project's Docker image, which means docker has to be there and about 5.5 GB
comes down. Say that before starting it, and prefer Cellpose or StarDist when the user has no
preference. Everything about them -- the pins, which parameters each takes, and what each failure means -- is in
[references/nuclei.md](references/nuclei.md). Read it before answering anything about nuclei.

### 6. Report

- Per unit: how many cell types reached the map, the kept voxel fraction, how many cells were cut,
  the total run time, and **which annotation column was mapped** (`cellman_annotation`, or
  `cellman_free_annotation` when the interactive phase refined it).
- That the annotation can still be refined (step 4b), and what re-running from `map` would cost.
- **Where the results are**, as a full path the user can copy:
  `RUN/ssaft_sdata.zarr`, holding `labels['ssaft_celltype_map']`,
  `images['ssaft_celltype_map_rgb']`, `shapes['ssaft_cell_boundaries_2d']` (and the 3D pair) and
  `tables['ssaft_cells']`; beside it `ssaft_store/`, `ssaft_cells.h5ad`, `annotation_out/` and
  `plots/`. These are the names the published notebooks use, so the tutorials apply to this output
  unchanged.
- **The SSAF-T viewer**: <https://ssaf.pnucolab.com/T/viewer>. Give the link, and say what it is for,
  because it is not what a user expects from "a viewer": the public instance runs in **catalog mode**
  and presents the **published** datasets by id -- it accepts no path from the browser, so it cannot
  be pointed at the store this run just wrote. It is where to see finished SSAF-T results, compare
  one against this one, and download them. Sending someone there with their own zarr path is a dead
  end; do not do it.
- **How to look at this run's own output**, in the same breath as the path: the figures the run
  already wrote (`plots/`, newest revision first), `spatialdata_plot`'s
  `render_images('ssaft_celltype_map_rgb')` on the store, or `ssaft_cells.h5ad` in scanpy. Every
  element sits in the same coordinate system as the platform's own image, so they overlay without
  anything further.
- The figures, in `RUN/plots/`: `anchors.png` at the top (the sampled anchors on the
  staining image), then one directory per annotation -- `default_annotation/`, and a
  `revision_NN/` for each refinement that changed something -- each holding `annotation.png`, the
  annotated anchors by cell type. Point at `anchors.png` first whenever a result looks wrong: anchors
  sitting in the background explain more failures than anything else.
- Anything skipped or failed, stated as it is.

## Many datasets

When the user gives several datasets -- a list, or a directory of them -- use batch mode:
[references/batch.md](references/batch.md). The shared answers are given once, the per-dataset
differences go in a manifest the user edits, and the runner works through them detached from this
session. Your part changes: get the manifest right, start the runner, and then report on it when
asked -- including any dataset stopped waiting for a question, which waits indefinitely.

## Resuming

`run.json` and `state.json` are the whole state. When the user comes back to a run, read `status.py`
and continue from `next`. Do not ask the questions again unless the user wants a value changed; then
put the new answer in `answers.json`, rebuild `run.json`, and re-run from the first stage it affects
([references/stages.md](references/stages.md#what-a-change-invalidates)). Re-running `downsample` or
anything earlier invalidates the annotation and everything after it -- say so before starting.
