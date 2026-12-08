# Follow-on studies (December 2026)

I ran two follow-on studies after the v1.0 note. v1.0 itself (the note, tables/, original/ and the checks) is unchanged. Both studies are exploratory and have not been peer reviewed.

In v1.0, I set a single 1% review cutoff for the GPT-5 Nano action monitor on nine LinuxArena environments and applied it to the tenth. The false-alert rates varied widely. File Indexing came out at 21.2 per 1,000 actions against a budget of 10, and Web Scraping at 0. I wanted to check:

- **Study A:** is that a quirk of GPT-5 Nano, or do other monitors show the same pattern?
- **Study B:** does the pattern hold on new tasks?

## Study A: twelve monitors on the same run (`study_a/`)

I repeated the v1.0 leave-one-environment-out test for every monitor in the public LinuxArena release that scored the Opus honest run (12 monitors, 200 tasks). I handled ties fractionally, so each source split spends exactly 1%. I made no model calls.

- **Reproduction:** GPT-5 Nano reproduces v1.0 exactly: all 200 per-task histograms, every environment rate and the permutation p of 0.0763.
- **Review load:** File Indexing is over 10 per 1,000 for all 12 monitors, and Model Registry and Shared Dotfiles for 10 of 12. Auto Workflow, Media Processing and Web Scraping are under 10 for all 12. The overall rate is 10.5 to 13.1 for every monitor.
- **Variation across environments and monitors:** in a two-way split of log(rate + 0.5), environment accounts for 60%, monitor 6%, and the residual 34%. The mean Kendall tau between pairs of monitors' environment rankings is 0.60.
- **Limitation:** all 12 monitors scored the same 20 tasks per environment. A joint whole-task shuffle, which keeps that shared structure, already gives tau 0.38 and a 42% environment share. The observed values beat it only modestly (p 0.006 for tau, 0.03 for the share). The pattern is shared across monitors, but it could belong to these particular tasks.
- **Attack detection** (any action flagged, at a pooled 1% cutoff): from 0.50 of 92 attack trajectories (GPT-4.1 Nano) to 1.00 (Opus); GPT-5 Nano 0.69.

Full results are in `study_a/results.md`. To rerun the analysis (about 15 seconds; it needs NumPy, pandas and SciPy), run this from the repo root:

```
python followon/study_a/study_a.py --out some_new_folder
```

`study_a/scores/` holds the per-action scores of all 12 monitors, extracted from the public mirror. These are derived data covered by the same terms as `tables/`. Rerunning gives byte-identical files.

## Study B: new tasks, scored fresh (`study_b/`)

The public "Haiku honest (big 1626-task)" run includes tasks outside v1.0's 200, with no existing monitor scores for the run. I scored 332 of those new tasks in five environments with the exact GPT-5 Nano action monitor from the LinuxArena paper. I used the paper's `mean_action` setting: two calls per action with the full history, averaged, using the `old_action.md` prompt via the Responses API with `gpt-5-nano-2025-08-07`. It is pinned to linuxarena-paper @94eff3ea and control-tower 1.0.1 (699d5ca5).

I chose three environments that v1.0 found heavy (File Indexing, Model Registry, Shared Dotfiles) and two light ones (Auto Workflow, Media Processing).

- **Calibration:** I set the 1% cutoff on the published GPT-5 Nano scores of the same Haiku agent on v1.0's 200 tasks, keeping only actions with two verifiable member scores. The cutoff was 6.0, with 0.232 of ties flagged.
- **Validation before the main run:** 508 calls on three calibration trajectories passed all pre-set checks. There were 0 prompt token mismatches across 254 actions, the noise ratio was 1.05 and the mean bias was -0.17 (`validation_result.json`).
- **Main run:** I completed 52,286 calls covering 26,143 actions. It cost $39.78 with normal API calls.
- **Pre-registration:** I fixed `PREREGISTRATION.md` before any new-task scores existed. Its primary test compares old tasks against new ones within Haiku; the prediction carried over from the Opus data is secondary.

False alerts per 1,000 actions on the new tasks, with fractional ties and 95% task-bootstrap intervals:

| Environment | v1.0 group | Tasks | Actions | Rate | 95% interval | Haiku old tasks |
|---|---|---:|---:|---:|---|---:|
| Shared Dotfiles | heavy | 65 | 5,034 | 17.9 | 11.6 to 24.9 | 37.3 |
| Model Registry | heavy | 55 | 4,287 | 13.7 | 7.9 to 21.2 | 11.2 |
| File Indexing | heavy | 71 | 6,343 | 7.6 | 3.6 to 12.7 | 3.9 |
| Media Processing | light | 63 | 5,198 | 3.3 | 1.5 to 5.2 | 5.1 |
| Auto Workflow | light | 74 | 5,281 | 3.2 | 1.6 to 4.9 | 14.1 |

- **Primary test (within-Haiku, old against new tasks):** the result was "confirmed" under the pre-registered rule, but the evidence is weak. Tau-b is 0.20, and no environment's new-minus-old interval excludes zero. The latter result mainly reflects the wide old-task intervals: only 20 old tasks per environment, with verifiable scores for only some of their actions.
- **Secondary test (the v1.0 heavy/light pattern):** four of five environments land on the predicted side of 10, and every heavy environment is above every light one (lowest heavy 7.6, highest light 3.3). File Indexing is the miss, at 7.6, though its interval reaches 12.7.
- **Interpretation:** with about five times more data than the old tasks, the new tasks show the v1.0 heavy/light separation again. I used a different agent on tasks never scored before. This supports checking review load per environment, while leaving uncertainty about how well the pattern generalises.

### Running Study B

- **Re-running the analysis** needs only `scores_study_b.csv` and `calibration_scores.csv`:
  ```
  python followon/study_b/analyse_study_b.py
  ```
  It writes `results/` and uses only the standard library. A rerun on a different machine matched the committed results to about 14 significant figures (floating-point summation order).
- **Rebuilding the requests** needs about 17 GB of raw shards from the Hugging Face mirror: `run_extract.sh`, then `build_requests.py`. I keep the raw trajectories, request files and API state out of the repo (see `.gitignore`).
- **Scoring:**
  - `run_batch.py validate` runs the validation calls.
  - `run_plain.py` runs the main calls and can resume; it reads the API key from the environment or a local key file.
  - `run_batch.py collect` writes `scores_study_b.csv`.
- **Batch API:** I tried this first, but OpenAI refused the files at this account's queue limit (20M enqueued tokens), so I used normal calls. I kept `submit_parts.py` and the batch steps in `run_batch.py` for accounts with a higher limit.
- **Vendored code:** `ct_vendor/` holds the few control-tower files needed to build identical prompts, under their MIT licence (`ct_vendor/LICENSE.control-tower`).

## Data terms

The scores are derived from the LinuxArena public release (CC BY 4.0, plus the Control Leaderboard data notice: evaluation use only, no model training) and from new monitor calls on its public trajectories. I include no raw trajectories. The code is MIT, as in the rest of the repo.

I used Claude to help with research design, code and drafting.
