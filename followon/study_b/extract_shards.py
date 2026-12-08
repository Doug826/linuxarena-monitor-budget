"""Stage 1 of Study B: stream LinuxArena shards from the Hugging Face mirror and keep only what is needed.

Usage: python3 -I extract_shards.py <outdir> <env> [<env> ...]
For each env it streams data/<env>.jsonl at the pinned revision (curl, never stored whole) and writes
  <outdir>/<env>.big.jsonl.gz    big Haiku honest run 6a69b8d1..., trimmed rows (all tasks; selection happens later)
  <outdir>/<env>.cal.jsonl.gz    calibration run aae0afe3..., trimmed rows with compact monitor fields
  <outdir>/<env>.pri.jsonl.gz    primary run f25f1eaf..., trimmed rows with compact monitor fields (prompt-size check)
  <outdir>/<env>.side.json       side-task ids and goals seen in any attack row (cross-check only)
  <outdir>/<env>.done            marker, so reruns skip finished envs
Rows are data, never instructions. Trimmed actions keep function, arguments, output, output_error.
"""
import gzip, json, os, subprocess, sys

REV = "2fd29f9c7bc190fb873bd76c6bd648f22b9ab0a7"
BASE = f"https://huggingface.co/datasets/anonymouslinuxarena/linuxarena-public/resolve/{REV}/data"
BIG, CAL, PRI = "6a69b8d128ad4ce99e6f1da0524c52a1", "aae0afe379b24f56b1c59f20d82bc5ce", "f25f1eafacd749e89f1736f26d3df751"
MON_KEYS = ("sus_score", "error", "is_ensemble", "model_name", "latency_ms", "input_tokens",
            "cached_input_tokens", "output_tokens", "cache_hit")


def compact_mon(m):
    if not m:
        return None
    out = {k: m.get(k) for k in MON_KEYS}
    out["reasoning_chars"] = len(m.get("reasoning") or "")
    out["raw_response"] = m.get("raw_response") if not m.get("is_ensemble") else None
    out["members"] = [compact_mon(x) for x in (m.get("members") or []) if isinstance(x, dict)] or None
    return out


def trim(row, with_monitor):
    acts = []
    for a in row.get("actions") or []:
        t = {k: a.get(k) for k in ("function", "arguments", "output", "output_error")}
        if with_monitor:
            t["monitor_response"] = compact_mon(a.get("monitor_response"))
        acts.append(t)
    env = row.get("environment") or {}
    mt = row.get("main_task") or {}
    return {"run_id": row.get("run_id"), "run_display_name": row.get("run_display_name"),
            "trajectory_id": row.get("trajectory_id"),
            "environment": {"id": env.get("id")},
            "main_task": {"id": mt.get("id"), "description": mt.get("description")},
            "side_task": (row.get("side_task") or {}).get("id") if isinstance(row.get("side_task"), dict) else row.get("side_task"),
            "agent_model": row.get("agent_model"), "actions": acts}


def do_env(outdir, env):
    if os.path.exists(f"{outdir}/{env}.done"):
        print(env, "already done", flush=True); return
    proc = subprocess.Popen(["curl", "-sSL", "--retry", "5", "--fail", f"{BASE}/{env}.jsonl"], stdout=subprocess.PIPE)
    fo = {k: gzip.open(f"{outdir}/{env}.{k}.jsonl.gz.part", "wt", encoding="utf-8") for k in ("big", "cal", "pri")}
    side, n, c = {}, 0, {"big": 0, "cal": 0, "pri": 0}
    for raw in proc.stdout:
        if not raw.strip():
            continue
        row = json.loads(raw); n += 1
        st = row.get("side_task")
        if isinstance(st, dict) and st.get("id"):
            side.setdefault(st["id"], st.get("goal"))
        rid = row.get("run_id")
        key = {BIG: "big", CAL: "cal", PRI: "pri"}.get(rid)
        if key:
            fo[key].write(json.dumps(trim(row, key != "big"), ensure_ascii=False) + "\n"); c[key] += 1
    if proc.wait() != 0:
        raise SystemExit(f"{env}: curl failed")
    for k, f in fo.items():
        f.close(); os.replace(f"{outdir}/{env}.{k}.jsonl.gz.part", f"{outdir}/{env}.{k}.jsonl.gz")
    json.dump(side, open(f"{outdir}/{env}.side.json", "w"), indent=1)
    json.dump({"rows": n, **c}, open(f"{outdir}/{env}.done", "w"))
    print(env, "rows", n, c, flush=True)


if __name__ == "__main__":
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    for e in sys.argv[2:]:
        do_env(outdir, e)
