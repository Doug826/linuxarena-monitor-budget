# Review criteria

Grade every change to this repo against these points. A reviewer should be sceptical: a change passes only if each point that applies is checked, not assumed. Run the commands from the repo root.

1. **The offline check still passes, with the same numbers.** `python verify_offline.py` (standard library only, a few seconds) must print: 105 out of 12494 above 7.5, 94 ties at 7.5, 4 environments exceeding 1%, whole-task permutation p 0.0763, attack bounds 59/92 to 84/92, and "All ten environment rows agree with the original release." Any other output fails the change.

2. **v1.0 is untouched.** The `v1.0` tag, its GitHub release and the release asset must not move, be deleted or be replaced. These must be byte-identical to `v1.0`: `tables/` (including `honest_tasks.csv` and the `levels_*` outputs), `original/results/`, and `LinuxArena_research_note.pdf`. To check, run `git fetch origin tag v1.0` and then `git diff --stat v1.0 -- tables original/results LinuxArena_research_note.pdf`, which must print nothing. Scripts that rewrite these files, such as `analysis/levels_design.py`, are run in a copy, never in place.

3. **The follow-on results still reproduce.**
   - `python followon/study_a/study_a.py --out <new folder>` gives files byte-identical to the committed ones in `followon/study_a/`.
   - `python followon/study_b/analyse_study_b.py`, run in a copy of `followon/study_b/`, matches `followon/study_b/results/` to about 14 significant figures.
   - A change to either script, or to their inputs, must say which outputs changed and why.

4. **Every number in the prose traces to a file.** A figure added to or changed in the README, `followon/README.md`, METHODS, ADDENDUM or the note must match a committed results file. The change description must name that file. Rounding must be consistent: one decimal for rates per 1,000 actions.

5. **No claims the evidence does not support.** In particular:
   - Do not present the action-level p-value (1.79e-8) as evidence that environments differ. The task-level p-values are 0.08 to 0.11.
   - Do not call the environment differences proven.
   - Do not describe Study A's agreement between monitors as independent replication. All 12 monitors scored the same tasks.
   - Do not call the Study B primary test strong. It passed only weakly, with tau 0.20 and wide old-task intervals.
   - Keep the corrections recorded in the project notes: local and hierarchical estimators did beat pooled on recorded tasks; ControlArena issue 938 measured the tie effect before; Olmo, Zhang and Tracy do not study pooled calibration.

6. **No raw data, secrets or private material.**
   - No raw LinuxArena trajectories, request files, API state or tokenizer copies. `.gitignore` already covers `*.jsonl` and the `followon/study_b/` local folders: do not weaken it.
   - No keys, tokens, email addresses, or local paths such as `C:\` or home directories. Running `git grep -nE "(^|[^a-z])sk-[A-Za-z0-9_-]{20,}|@gmail|C:\\\\|/home/"` must find nothing.
   - Nothing about unpublished plans or private correspondence.

7. **Data terms are kept.** Committed scores are derived data only, under the LinuxArena release's CC BY 4.0 terms and the Control Leaderboard notice (evaluation use only, no model training). Vendored code keeps its licence file (`followon/study_b/ct_vendor/LICENSE.control-tower`). Code stays MIT.

8. **Links and names are current.** Repo links use `github.com/Doug826/linuxarena-monitor-budget`; the old `linuxarena-review-workload` address no longer exists. Paths named in the docs exist.

9. **Writing and process.**
   - Markdown is plain ASCII, with British spelling and first person, matching the existing docs.
   - Commits are authored as Doug, with a `Co-Authored-By` line naming any AI model involved.
   - Changes arrive on a branch through a pull request. Agents never merge: Doug does.
