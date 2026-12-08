"""Study B, main run with normal (non-batch) API calls.

Used because the account's Batch queue cap (20M enqueued tokens for gpt-5-nano) is smaller than one request
file. Same request bodies, same monitor semantics as the validation run (run_batch.finish_member with plain
calls), results written to state/results.jsonl, so `run_batch.py collect` builds scores_study_b.csv as before.

Start it (Windows PowerShell, from this folder):
    python run_plain.py
The key is read from ..\\..\\openai_key.txt (or OPENAI_API_KEY if set); it is never printed or saved elsewhere.
Safe to stop with Ctrl+C or by closing the window: run the same command again and it carries on.

It paces itself under the account's 2M tokens-per-minute limit, prints progress and spend every minute, and
stops by itself before spend reaches --max-spend (default $47), so the credit never runs dry mid-call.
"""
import argparse
import collections
import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_batch as rb  # noqa: E402

PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.05e-6, 0.005e-6, 0.40e-6
EXTRA_TOKENS = 2500  # allowance for output/reasoning tokens counted by the TPM limiter


def cost_of(usages):
    c = 0.0
    for u in usages or []:
        if not u:
            continue
        cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
        c += (u["input_tokens"] - cached) * PRICE_IN + cached * PRICE_CACHED + u["output_tokens"] * PRICE_OUT
    return c


class Pacer:
    """Keep tokens started in any rolling 60 s window under a limit."""

    def __init__(self, tpm):
        self.tpm, self.q, self.lock, self.used = tpm, collections.deque(), threading.Lock(), 0

    def take(self, n):
        while True:
            with self.lock:
                now = time.time()
                while self.q and now - self.q[0][0] > 60:
                    self.used -= self.q.popleft()[1]
                if self.used + n <= self.tpm or not self.q:
                    self.q.append((now, n)); self.used += n
                    return
                wait_s = 60 - (now - self.q[0][0]) + 0.05
            time.sleep(max(0.05, wait_s))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-spend", type=float, default=47.0, help="stop before total spend (USD) reaches this")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--tpm", type=int, default=1_750_000, help="tokens-per-minute budget for the pacer")
    ap.add_argument("--key-file", default=str(HERE.parent.parent / "openai_key.txt"))
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        kf = Path(args.key_file)
        if not kf.exists():
            raise SystemExit(f"No OPENAI_API_KEY set and no key file at {kf}")
        os.environ["OPENAI_API_KEY"] = kf.read_text(encoding="utf-8").strip()

    v = rb.load_json(rb.STATE / "validation.json", {})
    if not v.get("passed"):
        raise SystemExit("Validation has not passed (state/validation.json).")

    done = rb.load_results()
    spent = sum(cost_of(d.get("usage")) for d in done.values())
    est = {}
    with open(rb.REQ_DIR / "request_tokens.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            est[r["custom_id"]] = int(r["input_tokens"])
    total = len(est)
    rb.log(f"plain run: {total} calls in all, {len(done)} already done, ${spent:.2f} spent so far "
           f"(cap ${args.max_spend:.2f})")

    def todo_iter():
        for fpath in sorted(rb.REQ_DIR.glob("batch_*.jsonl")):
            with open(fpath, encoding="utf-8") as fh:
                for line in fh:
                    d = json.loads(line)
                    if d["custom_id"] not in done:
                        yield d

    pacer = Pacer(args.tpm)
    lock = threading.Lock()
    state = {"spent": spent, "n": len(done), "fails": 0, "stop": None}
    t0, n0 = time.time(), len(done)

    def one(d):
        body = d["body"]
        e = est.get(d["custom_id"], 30000) + EXTRA_TOKENS

        def paced(b):
            pacer.take(e)
            return rb.plain_call(b)

        return rb.finish_member(d["custom_id"], body, *paced(body), paced)

    last = time.time()
    it = todo_iter()
    with ThreadPoolExecutor(args.concurrency) as ex:
        running = set()
        while True:
            while state["stop"] is None and len(running) < args.concurrency * 2:
                d = next(it, None)
                if d is None:
                    break
                running.add(ex.submit(one, d))
            if not running:
                break
            fin, running = wait(running, timeout=30, return_when=FIRST_COMPLETED)
            running = set(running)
            for fu in fin:
                try:
                    res = fu.result()
                except Exception as e:  # network / rate-limit errors after retries: leave it for the next pass
                    state["fails"] += 1
                    rb.log(f"call failed, will be retried on the next run: {rb.mask(e)[:300]}")
                    if "insufficient_quota" in str(e) or "billing" in str(e).lower():
                        state["stop"] = "OpenAI says the credit has run out: top up, then run again."
                    continue
                with lock:
                    rb.append_result(res)
                    state["spent"] += cost_of(res.get("usage"))
                    state["n"] += 1
                if state["spent"] >= args.max_spend - 0.25 and state["stop"] is None:
                    state["stop"] = (f"Spend reached ${state['spent']:.2f}, close to the ${args.max_spend:.2f} cap. "
                                     f"Top up if needed and run again with --max-spend set higher.")
            if time.time() - last >= 60:
                last = time.time()
                rate = (state["n"] - n0) / max(1e-9, (last - t0) / 3600)
                left = total - state["n"]
                eta = left / rate if rate > 0 else float("inf")
                avg = state["spent"] / max(1, state["n"])
                rb.log(f"{state['n']}/{total} done ({100 * state['n'] / total:.1f}%), ${state['spent']:.2f} spent, "
                       f"projected total ${state['spent'] + avg * left:.2f}, about {eta:.1f} h to go, "
                       f"{state['fails']} failed calls so far")
    if state["stop"]:
        rb.log("STOPPED: " + state["stop"])
    elif state["n"] >= total:
        rb.log(f"ALL DONE: {state['n']}/{total} calls, ${state['spent']:.2f} spent. Tell Claude it has finished.")
    else:
        rb.log(f"Finished this pass with {total - state['n']} calls still to do "
               f"({state['fails']} failed).")
        return "again"


if __name__ == "__main__":
    for attempt in range(6):  # failed calls get up to five more passes, two minutes apart
        if main() != "again":
            break
        if attempt < 5:
            rb.log("Trying the failed calls again in two minutes.")
            time.sleep(120)
    else:
        rb.log("Some calls still failed after several passes. Run the same command again later, or tell Claude.")
