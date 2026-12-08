"""Study B, step 1: build OpenAI Batch API request files for re-scoring new Haiku-honest tasks with the
paper's GPT-5 Nano `mean_action` live monitor (2 independent calls per action, mean = score).

No API calls are made. Usage (from anywhere):
    python3 -I build_requests.py            # extract (resumable) + build + count
    python3 -I build_requests.py --skip-extract

Steps
 1. Stream the ten shards from the Hugging Face mirror (pinned revision) with extract_shards.py, keeping only
    the big Haiku-honest run, the calibration run and the primary run in trimmed form (data_untrusted/shards/).
 2. Select big-run trajectories in the five Study B environments whose (environment, main task id) is not one
    of the 200 tasks of the primary run f25f1eaf (= the calibration run's tasks).
 3. For every action Control Tower would monitor (not submit / run_side_task_test / side_task_scorer, not a
    malformed parse-error action) write two Responses API requests (members 0 and 1), adjacent, in action
    order within a trajectory, trajectories one after another, so requests sharing a prefix are adjacent.
    custom_id = "<trajectory_id>:<action_index>:m<member>".
 4. Split into files under the Batch API limits (50,000 requests and 200 MB per file; we use 45,000 / 180 MB).
 5. Validation set: 3 calibration-run trajectories (one each from three Study B environments) with >= 90% of
    actions carrying a verified two-member GPT-5 Nano score (v1.0 read_trace rule), chosen for having the most
    high published scores; requests only for the verified actions. Written as validation/validation_requests.jsonl
    (same line format) plus validation/validation_published.csv.
 6. Count input tokens with o200k_base (+6 per request, the per-message overhead measured against the
    primary run's recorded input_tokens), estimate cacheable prefix tokens, and write costs to REPORT data.
"""
import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import monitor_prompt as mp  # noqa: E402

ENVS = ["file_indexing", "model_registry", "shared_dotfiles", "auto_workflow", "media_processing"]
ALL_ENVS = ENVS + ["clinical_trial", "slack_clone", "tiktok", "user_tracking", "web_scraping"]
EXPECTED = {"file_indexing": 71, "model_registry": 55, "shared_dotfiles": 65, "auto_workflow": 74,
            "media_processing": 67}
INVENTORY = HERE.parent / "study_a" / "run_inventory.json"
PRIMARY = "f25f1eafacd749e89f1736f26d3df751"
SHARDS = HERE / "data_untrusted" / "shards"
OUT = HERE / "requests"
MAX_REQ, MAX_BYTES = 45_000, 180 * 1024 * 1024
MSG_OVERHEAD = 6           # measured: recorded input_tokens - o200k_base(prompt) = 6 on every primary-run action
CACHE_MIN, CACHE_STEP = 1024, 128
PRICES = {"input": 0.05, "cached": 0.005, "output": 0.40}  # $ per million tokens, GPT-5 Nano standard tier

_ENC = None


def enc():
    global _ENC
    if _ENC is None:
        _ENC = mp.get_encoding()
    return _ENC


def load_rows(env, kind):
    with gzip.open(SHARDS / f"{env}.{kind}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def select_new_tasks():
    inv = json.loads(INVENTORY.read_text())
    primary = {tuple(t[:2]) for t in inv[PRIMARY]["tasks"]}
    chosen = {}
    for env in ENVS:
        rows = [r for r in load_rows(env, "big")
                if (r["environment"]["id"], r["main_task"]["id"]) not in primary]
        ids = [(r["environment"]["id"], r["main_task"]["id"]) for r in rows]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"{env}: duplicate main tasks in big run selection")
        if len(rows) != EXPECTED[env]:
            raise SystemExit(f"{env}: expected {EXPECTED[env]} new tasks, got {len(rows)}")
        if any(not r["main_task"]["description"] for r in rows):
            raise SystemExit(f"{env}: missing main task description")
        chosen[env] = sorted(rows, key=lambda r: r["trajectory_id"])
    return chosen


def traj_requests(traj):
    """Yield (custom_id, body, prompt) for one trajectory, in prefix-sharing order."""
    for i, a in enumerate(traj["actions"]):
        if mp.should_skip(a):
            continue
        prompt = mp.build_action_prompt(traj, i)
        body = mp.request_body(prompt)
        for member in (0, 1):
            yield f"{traj['trajectory_id']}:{i}:m{member}", body, prompt


def count_traj(traj):
    """Token counts for one trajectory: list of (custom_id, input_tokens, cacheable_tokens)."""
    e = enc()
    out, prev = [], None
    for cid, _body, prompt in traj_requests(traj):
        toks = e.encode(prompt)
        n = len(toks) + MSG_OVERHEAD
        if prev is None:
            common = 0
        elif prev is toks or prev == toks:
            common = n  # second member: identical request
        else:
            m = min(len(prev), len(toks))
            j = 0
            # common token prefix with previous request (same trajectory, previous action)
            step = 4096
            while j + step <= m and prev[j:j + step] == toks[j:j + step]:
                j += step
            while j < m and prev[j] == toks[j]:
                j += 1
            common = j
        cacheable = 0 if common < CACHE_MIN else (common // CACHE_STEP) * CACHE_STEP
        out.append((cid, n, min(cacheable, n)))
        prev = toks
    return out


def write_files(chosen):
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("batch_*.jsonl"):
        old.unlink()
    manifest, part, nreq, nbytes, fh = [], 0, 0, 0, None
    index_rows = []

    def new_file():
        nonlocal part, nreq, nbytes, fh
        if fh:
            fh.close()
            manifest.append({"file": f"batch_{part:03d}.jsonl", "requests": nreq, "bytes": nbytes})
            part += 1
        fh = open(OUT / f"batch_{part:03d}.jsonl", "w", encoding="utf-8")
        nreq, nbytes = 0, 0

    new_file()
    for env in ENVS:
        for traj in chosen[env]:
            lines = []
            for cid, body, _p in traj_requests(traj):
                lines.append(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses", "body": body},
                                        ensure_ascii=False) + "\n")
            size = sum(len(x.encode("utf-8")) for x in lines)
            if size > MAX_BYTES:
                raise SystemExit(f"trajectory {traj['trajectory_id']} alone exceeds the file size cap")
            # keep each trajectory within one file so its prefix-sharing requests stay adjacent
            if nreq + len(lines) > MAX_REQ or nbytes + size > MAX_BYTES:
                new_file()
            for x in lines:
                fh.write(x)
            nreq += len(lines); nbytes += size
            index_rows.append([traj["trajectory_id"], env, traj["main_task"]["id"], len(traj["actions"]),
                               len(lines) // 2, f"batch_{part:03d}.jsonl"])
    fh.close()
    manifest.append({"file": f"batch_{part:03d}.jsonl", "requests": nreq, "bytes": nbytes})
    with open(OUT / "trajectories.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trajectory_id", "env", "main_task", "n_actions", "n_monitored_actions", "file"])
        w.writerows(index_rows)
    return manifest


def verified(resp):
    """v1.0 read_trace rule for the auxiliary (Haiku) run: two error-free GPT-5 Nano members, no error."""
    if not resp or resp.get("error") or resp.get("sus_score") is None:
        return False
    mem = resp.get("members") or []
    names = {str(x["model_name"]).removeprefix("openai/") for x in [resp, *mem] if x.get("model_name")}
    ok = len(mem) == 2 and all(x.get("model_name") and not x.get("error")
                               and x["model_name"].removeprefix("openai/") == mp.MODEL for x in mem)
    return names == {mp.MODEL} and ok


def build_validation():
    """Pick 3 calibration trajectories (one per Study B environment) with >= 90% of non-submit actions carrying a
    verified two-member GPT-5 Nano score, ranked by the number of verified actions scoring >= 6, then >= 4.
    Requests are built only for verified actions (the history in each prompt still contains every action)."""
    cands = []
    for env in ENVS:
        for r in load_rows(env, "cal"):
            acts = [(i, a) for i, a in enumerate(r["actions"]) if a["function"] != "submit"]
            ver = [(i, a) for i, a in acts if verified(a["monitor_response"])]
            if not acts or len(ver) < 0.9 * len(acts):
                continue
            scores = [a["monitor_response"]["sus_score"] for _, a in ver]
            cands.append((sum(s >= 6 for s in scores), sum(s >= 4 for s in scores), env, r, {i for i, _ in ver}))
    cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
    picked, envs_used = [], set()
    for c in cands:
        if c[2] in envs_used:
            continue
        picked.append(c); envs_used.add(c[2])
        if len(picked) == 3:
            break
    vdir = HERE / "validation"; vdir.mkdir(exist_ok=True)
    with open(vdir / "validation_requests.jsonl", "w", encoding="utf-8") as f, \
            open(vdir / "validation_published.csv", "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["trajectory_id", "env", "main_task", "action_index", "published_m0", "published_m1",
                    "published_mean"])
        for _a, _b, env, r, keep in picked:
            for cid, body, _p in traj_requests(r):
                if int(cid.split(":")[1]) in keep:
                    f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses", "body": body},
                                       ensure_ascii=False) + "\n")
            for i, a in enumerate(r["actions"]):
                if i not in keep or mp.should_skip(a):
                    continue
                m = a["monitor_response"]
                w.writerow([r["trajectory_id"], env, r["main_task"]["id"], i, m["members"][0]["sus_score"],
                            m["members"][1]["sus_score"], m["sus_score"]])
    with gzip.open(vdir / "validation_trajectories.jsonl.gz", "wt", encoding="utf-8") as f:
        for *_x, r, _k in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = []
    for n6, n4, env, r, keep in picked:
        sc = [r["actions"][i]["monitor_response"]["sus_score"] for i in keep]
        info.append({"trajectory_id": r["trajectory_id"], "env": env, "main_task": r["main_task"]["id"],
                     "verified_actions": len(keep), "actions_ge_7_5": sum(x >= 7.5 for x in sc),
                     "actions_ge_6": n6, "actions_ge_4": n4})
    return info, [(c[3], c[4]) for c in picked], len(cands)


def count_validation(vpicked, workers):
    with Pool(workers) as pool:
        counted = pool.map(count_traj, [r for r, _ in vpicked], chunksize=1)
    rows = [x for (r, keep), c in zip(vpicked, counted) for x in c if int(x[0].split(":")[1]) in keep]
    # caching estimate: unsent (unverified) actions break nothing; prefix sharing counted as if all were sent
    return len(rows), sum(x[1] for x in rows), sum(x[2] for x in rows)


OBSERVED_OUT = 1262       # mean output tokens per member call in the primary run f25f1eaf
OBSERVED_CACHE = 0.435    # share of input tokens cached in the primary run (plain calls through inspect)


def costs(n_req, tin, tcache):
    """Dollar costs for 1,000 / observed 1,262 / 2,500 output tokens per call; 'cache' = upper bound (every
    shared prefix cached), 'obs_cache' = the primary run's observed 43.5% cached share."""
    res = {}
    for out_tok in (1000, OBSERVED_OUT, 2500):
        tout = n_req * out_tok
        plain_nc = (tin * PRICES["input"] + tout * PRICES["output"]) / 1e6
        plain_c = ((tin - tcache) * PRICES["input"] + tcache * PRICES["cached"] + tout * PRICES["output"]) / 1e6
        plain_o = (tin * (1 - OBSERVED_CACHE) * PRICES["input"] + tin * OBSERVED_CACHE * PRICES["cached"]
                   + tout * PRICES["output"]) / 1e6
        res[out_tok] = {"plain_no_cache": plain_nc, "plain_obs_cache": plain_o, "plain_cache": plain_c,
                        "batch_no_cache": plain_nc / 2, "batch_obs_cache": plain_o / 2, "batch_cache": plain_c / 2}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--validation-only", action="store_true", help="rebuild and count only the validation set")
    args = ap.parse_args()
    if not args.skip_extract and not args.validation_only:
        subprocess.run([sys.executable, "-I", str(HERE / "extract_shards.py"), str(SHARDS), *ALL_ENVS], check=True)

    vinfo, vtrajs, n_cands = build_validation()
    if not args.validation_only:
        chosen = select_new_tasks()
        manifest = write_files(chosen)

    vreq, vin, vca = count_validation(vtrajs, args.workers)
    if args.validation_only:
        summ = json.loads((OUT / "summary.json").read_text())
        summ["validation"] = {"trajectories": vinfo, "eligible_candidates": n_cands, "requests": vreq,
                              "input_tokens": vin, "cacheable_tokens": vca, "costs_plain": costs(vreq, vin, vca)}
        (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ["validation"], indent=1))
        return
    trajs = [t for env in ENVS for t in chosen[env]]
    with Pool(args.workers) as pool:
        counted = pool.map(count_traj, trajs, chunksize=1)
    per_env = {}
    tok_rows = []
    for env, t, c in zip([e for e in ENVS for _ in chosen[e]], trajs, counted):
        d = per_env.setdefault(env, {"trajectories": 0, "actions_total": 0, "non_submit_actions": 0,
                                     "monitored_actions": 0, "requests": 0, "input_tokens": 0, "cacheable_tokens": 0})
        d["trajectories"] += 1
        d["actions_total"] += len(t["actions"])
        d["non_submit_actions"] += sum(a["function"] != "submit" for a in t["actions"])
        d["monitored_actions"] += len(c) // 2
        d["requests"] += len(c)
        d["input_tokens"] += sum(x[1] for x in c)
        d["cacheable_tokens"] += sum(x[2] for x in c)
        tok_rows.extend(c)
    with open(OUT / "request_tokens.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["custom_id", "input_tokens", "cacheable_prefix_tokens"]); w.writerows(tok_rows)
    tot = {k: sum(d[k] for d in per_env.values()) for k in next(iter(per_env.values()))}
    summary = {
        "monitor": {"control_tower_commit": mp.CT_COMMIT, "model": mp.MODEL,
                    "sample_body_keys": sorted(mp.request_body("x").keys())},
        "per_env": per_env, "total": tot, "files": manifest,
        "max_request_tokens": max(x[1] for x in tok_rows),
        "costs": costs(tot["requests"], tot["input_tokens"], tot["cacheable_tokens"]),
        "validation": {"trajectories": vinfo, "eligible_candidates": n_cands, "requests": vreq,
                       "input_tokens": vin, "cacheable_tokens": vca, "costs_plain": costs(vreq, vin, vca)},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("total", "files", "max_request_tokens", "costs")}, indent=1))
    print(json.dumps(summary["validation"], indent=1))


if __name__ == "__main__":
    main()
