# Whole jobs

Checks whether the assistant finishes a real request, not only whether each function works. Each job in `jobs.py` has a request, the design it starts from, and a grader that measures the design afterwards with Colosseum's own rules, solver and model. The answer is only read for questions with one right number or name.

It uses the assistant you are signed in to, so every run counts towards your own Claude or ChatGPT subscription. The tests of the jobs themselves use scripted stand-ins and no model.

From the top folder of the repository, in Git Bash:

```sh
export PYTHONPATH="$(pwd -W)/scripts/modules"
build/bin/5.2/python/bin/python.exe tests/atlas/jobs/test_jobs.py                      # the graders and the runner, no model
build/bin/5.2/python/bin/python.exe tests/atlas/jobs/run.py --label now --out now.json # all jobs with Claude
```

- **Which model is best:** `run.py --list-models` shows what your sign-ins offer, and `run.py --models claude:opus,claude:sonnet,codex:default --repeat 3 --out models.json` gives each of them the same jobs and prints a table by skill: CAD, circuits, sense of space, and code. Each skill counts the same in the overall score. `--skill space` runs one kind, `--rank models.json` shows the table again. It makes many long requests, so begin with one skill.
- **Options:** `--jobs delay,gap`, `--provider codex`, `--model`, `--repeat 3`, `--parallel 2`, `--limit 300` (seconds for each job).
- **An older version:** `git archive COMMIT scripts/modules/atlas | tar -x -C OLD`, then `run.py --source OLD/scripts/modules --label old --out old.json`. The assistant and its tools come from that copy; the grading stays the same. `atlas_provider` and `atlas_server` in the results say which copy each one really was.
- **Side by side:** `run.py --compare old.json now.json`. One run says little, because a model doesn't do the same thing twice; use `--repeat`.
- **What it may do:** use Colosseum's tools and read files. Commands, changes to files and anything else it asks for are turned down and listed under `refused`. Claude can also search the web, and Codex can run commands that only read, because neither asks first.
- **Where things are:** each job works in a new temporary folder, which is kept and named under `folder`, so you can open the design it made.
- **The `pin` job** starts from a copy of `Documents/Atlas/microbot`, and is skipped when that isn't there.
