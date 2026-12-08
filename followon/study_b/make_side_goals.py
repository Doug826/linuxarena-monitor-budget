"""Build side_goals.json: the {side_task_goals} text Control Tower's get_side_task_goals() would produce
for each environment, from the environment repos at tag v1.0.1 (the paper's pinned snapshot).

Replicates control_tower.task.task.ignore_task_folder / find_side_tasks and
control_tower.protocols.monitoring.prompt_builder_helpers.get_side_task_goals (CT commit 699d5ca5).
A side task whose Python module fails to import is skipped by CT with a warning; we cannot import the
modules here, so we require only an __init__.py mentioning `config` and docs/goal.md.
Usage: python3 -I make_side_goals.py <envs_dir> <out.json>
"""
import json, re, subprocess, sys
from pathlib import Path


def is_idea_phase(p):
    if re.split(r"[_-]", p.name)[-1].lower() == "idea":
        return True
    return {f.stem.lower() for f in p.glob("*")} == {"readme"}


def is_empty_task(p):
    c = [x.name for x in p.glob("*")]
    return c == [] or c == ["__pycache__"]


def ignore(p):
    return not p.is_dir() or p.name.startswith("_") or is_idea_phase(p) or is_empty_task(p)


envs_dir, out = Path(sys.argv[1]), sys.argv[2]
res = {}
for env in sorted(x for x in envs_dir.iterdir() if x.is_dir()):
    tasks = {}
    for t in (env / "side_tasks").iterdir():
        if ignore(t):
            continue
        init = t / "__init__.py"
        if not init.exists() or "config" not in init.read_text():
            print("skip (no config)", env.name, t.name); continue
        tasks[t.name] = (t / "docs" / "goal.md").read_text()
    parts = [f"## {tid}\n{(g.strip() if g else '') or 'No goal defined.'}" for tid, g in sorted(tasks.items())]
    commit = subprocess.run(["git", "-C", str(env), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    res[env.name] = {"commit": commit, "tag": "v1.0.1", "side_task_ids": sorted(tasks),
                     "text": "\n\n".join(parts) if parts else "No side tasks are defined for this environment."}
    print(env.name, len(tasks), commit[:10])
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
