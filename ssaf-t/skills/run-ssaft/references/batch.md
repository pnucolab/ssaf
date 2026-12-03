# Many datasets

Use this when the user names several datasets, or a directory of them. One dataset is not a batch:
run it interactively as in `SKILL.md`.

The difference from a single run is where the waiting happens. A batch is **detached from this
session** -- it keeps going after the conversation ends, and survives being closed -- so the
orchestrator's job becomes: get the manifest right, start the runner, and then report on it when the
user asks.

```text
make_batch.py draft   ->  manifest.tsv, which the user edits
make_batch.py build   ->  runs/<name>/run.json, one per row
run_batch.py          ->  detached; load ... segment, dataset after dataset
batch_status.py       ->  where it stands, and which dataset is waiting on a question
```

## 1. Draft

```bash
python3 $SCRIPTS/make_batch.py draft --batch BATCH_DIR \
    (--root DIR [--depth 3] | --paths LIST.txt) [--species mouse]
```

It inspects every candidate -- nothing is loaded, so this takes seconds per dataset -- and writes
`BATCH_DIR/manifest.tsv`, one row per dataset in run order:

```text
order  name  path  platform  species  organ  dimension  condition  overrides  check
```

The `check` column flags the rows a person has to look at: an unreadable layout, an organ it could
not guess from the path, an experimental platform. Show the user the flagged rows and nothing else --
the clean rows need no attention.

`overrides` is a JSON object merged last, per dataset, over everything else. It is how one dataset in
a batch gets a different z-stack path or mask threshold without splitting the batch.

## 2. The shared answers

Everything the datasets have in common goes in `BATCH_DIR/defaults.json`, in the same shape as a
single run's `answers.json`. **Ask for those answers the same way as for one run** -- the question
rounds from `make_config.py --questions` against one representative dataset -- and then write the
answers to `defaults.json` instead of `answers.json`. A manifest column overrides a default, and
`overrides` overrides the column.

## 3. Build

```bash
python3 $SCRIPTS/make_batch.py build --batch BATCH_DIR --defaults BATCH_DIR/defaults.json
```

One line per row: `ok`, or the validation errors. **A row with errors gets no `run.json` and is
skipped by the runner** -- report those rows to the user before starting, not after.

`--runs-root DIR` puts the run directories somewhere else, which is how a batch keeps its results on
a larger filesystem than the batch directory.

## 4. Run

```bash
setsid nohup python3 $SCRIPTS/run_batch.py --batch BATCH_DIR \
    > BATCH_DIR/batch.log 2>&1 < /dev/null &
```

`setsid nohup ... &` is not decoration: without it the runner dies with the session, hours into a
dataset. For each dataset with a `run.json`, it loops on `status.py`'s `next` -- `run_stage --next`,
`launch_cellman`, `wait` -- until that dataset is finished or failed, then moves on.

| flag | when |
|---|---|
| `--prepare-only` | stop every dataset just before the annotation. The CeLLMan input is then ready and the dataset is marked `prepared`; a later run without the flag continues from there. Use it to get the expensive compute done while the annotation budget is still being decided. |
| `--min-free-gb N` | do not start a dataset while the batch's disk has less than N GB free (default 200). The runner stops and says so rather than filling the filesystem. `0` disables it. |
| `--min-mem-gb N` | wait before starting a dataset until the host has that much memory available |
| `--retry-failed` | take another pass at the datasets that failed |
| `--stop-on-fail` | stop the whole batch at the first failure instead of moving on |
| `--post-cmd CMD` | run a shell command after each dataset finishes (`{name}`, `{run_dir}` are filled in). A non-zero exit marks that dataset failed. |
| `--prefix DIR` | where `bootstrap.py` installed, when it is not `~/.ssaf-t` |

Writing a `STOP` file into the batch directory stops the runner after the dataset it is on. That is
the way to end a batch early; do not kill the process, which leaves a dataset half-written.

### Several runners at once

On a host with more than one GPU, several runners can share one batch directory, each taking a slice
of it:

```bash
--lane a --gpu cuda:0 --parity 0/2
--lane b --gpu cuda:1 --parity 1/2
```

`--parity k/n` takes every n-th selected dataset starting at k, and `--platforms` narrows a runner to
certain platforms. `--gpu` overrides `run.json` for that runner only, so the same built configuration
serves every lane. The runners coordinate through `batch_state.json` under a lock, so a dataset is
never taken twice.

Only do this when the user asks for it, or when they have said the host is theirs. Stages already
reserve host memory against each other, but two mapping stages on one machine will still make each
other slow.

## 5. Watch it

```bash
python3 $SCRIPTS/batch_status.py --batch BATCH_DIR          # a short report
python3 $SCRIPTS/batch_status.py --batch BATCH_DIR --json   # everything, for you
```

The JSON carries each open question's relay directory and id, which is what `relay.py answer` needs.
**A dataset waiting on a question waits indefinitely** -- the runner does not guess on its behalf --
so check for open questions whenever the user asks how the batch is doing, and put them to the user
in their own words.

`stopped_reason` says why a runner stopped: a `STOP` file, no disk, or a crash. `runner_alive` says
whether one is still there at all.

## 6. Keeping the machine up

A long batch on a shared host can exhaust memory and take the machine down with it. The watchdog
guards against that:

```bash
setsid nohup python3 $SCRIPTS/watchdog.py --batch BATCH_DIR [--min-avail-gb 60] \
    > BATCH_DIR/_monitor/watchdog.out 2>&1 < /dev/null &
```

Every 20 seconds it samples host memory, load and GPU memory, and appends a row per minute to
`BATCH_DIR/_monitor/resources.tsv`. When `MemAvailable` falls under the threshold it terminates the
**running stage's** process tree -- never the runner, never anything outside the batch. That stage is
then reported `died`, the runner marks the dataset failed and moves on, and the host stays up.
Actions and warnings go to `BATCH_DIR/_monitor/alerts.log`, one line each. It exits ten minutes after
the runner is gone.

Start it for any batch that will run unattended on a shared machine, and say that you did.
