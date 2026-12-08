"""Check our prompts against the primary run's recorded per-member input_tokens (every 4th monitored action)."""
import sys, json, gzip, glob
from collections import Counter
from multiprocessing import Pool
import os; HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import monitor_prompt as mp
ENC = None
def check(line):
    global ENC
    ENC = ENC or mp.get_encoding()
    r = json.loads(line); c = Counter()
    for i, a in enumerate(r["actions"]):
        if i % 4 or mp.should_skip(a): continue
        mem = (a.get("monitor_response") or {}).get("members") or []
        it = [m.get("input_tokens") for m in mem if m.get("input_tokens")]
        if not it: c["no_token_record"] += 1; continue
        c[it[0] - len(ENC.encode(mp.build_action_prompt(r, i)))] += 1
    return r["environment"]["id"], c
lines = [l for f in sorted(glob.glob(os.path.join(HERE, 'data_untrusted', 'shards', '*.pri.jsonl.gz'))) for l in gzip.open(f, 'rt')]
tot = {}
with Pool(2) as p:
    for env, c in p.imap_unordered(check, lines):
        tot.setdefault(env, Counter()).update(c)
for e, c in sorted(tot.items()): print(e, dict(c.most_common(5)))
allc = sum(tot.values(), Counter()); print("ALL", dict(allc.most_common(8)))
