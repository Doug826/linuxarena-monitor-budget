"""Resumable batch submission for slow connections.

Uploads each request file through OpenAI's Uploads API in parts (16 MB each), saving progress after every
part in state/uploads.json, so a run that is cut off carries on where it stopped. When a file is fully
uploaded it creates the batch and records it in state/batches.json exactly as run_batch.py submit does.

Usage (key only from OPENAI_API_KEY):
    python3 submit_parts.py --max-active 4 [--deadline 165]
Stops cleanly before --deadline seconds have passed, so it can be re-run in short shell sessions.
"""
import argparse
import os
import time
import uuid

import run_batch as rb

PART = 16 * 1024 * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-active", type=int, default=4)
    ap.add_argument("--deadline", type=float, default=165)
    args = ap.parse_args()
    t0 = time.time()
    left = lambda: args.deadline - (time.time() - t0)

    v = rb.load_json(rb.STATE / "validation.json", {})
    if not v.get("passed"):
        raise SystemExit("Validation has not passed (state/validation.json).")
    st = rb.batches_state()
    ups = rb.load_json(rb.STATE / "uploads.json", {})
    active = [b for b in st.values() if b.get("status") not in ("completed", "failed", "expired", "cancelled")]
    for f in sorted(rb.REQ_DIR.glob("batch_*.jsonl")):
        if f.name in st:
            continue
        if len(active) >= args.max_active:
            rb.log(f"{len(active)} batches active (limit {args.max_active}); not submitting more")
            break
        size = f.stat().st_size
        u = ups.get(f.name)
        if not u:
            r = rb.http("POST", "/uploads", {"purpose": "batch", "filename": f.name, "bytes": size,
                                             "mime_type": "application/jsonl"})
            u = ups[f.name] = {"upload_id": r["id"], "parts": [], "size": size}
            rb.save_json(rb.STATE / "uploads.json", ups)
        with open(f, "rb") as fh:
            while len(u["parts"]) * PART < size:
                if left() < 40:
                    rb.log(f"{f.name}: {len(u['parts'])} parts uploaded, stopping for this session")
                    return
                fh.seek(len(u["parts"]) * PART)
                chunk = fh.read(PART)
                b = uuid.uuid4().hex
                body = (f"--{b}\r\nContent-Disposition: form-data; name=\"data\"; filename=\"part\"\r\n"
                        f"Content-Type: application/octet-stream\r\n\r\n").encode() + chunk + f"\r\n--{b}--\r\n".encode()
                p = rb.http("POST", f"/uploads/{u['upload_id']}/parts", body,
                            headers={"Content-Type": f"multipart/form-data; boundary={b}"})
                u["parts"].append(p["id"])
                rb.save_json(rb.STATE / "uploads.json", ups)
        done = rb.http("POST", f"/uploads/{u['upload_id']}/complete", {"part_ids": u["parts"]})
        file_id = done["file"]["id"]
        bt = rb.http("POST", "/batches", {"input_file_id": file_id, "endpoint": "/v1/responses",
                                           "completion_window": "24h", "metadata": {"study": "B", "file": f.name}})
        st[f.name] = {"file_id": file_id, "batch_id": bt["id"], "status": bt["status"], "round": 1}
        rb.save_json(rb.STATE / "batches.json", st)
        active.append(st[f.name])
        rb.log(f"submitted {f.name} -> {bt['id']} (parts upload)")
        if left() < 60:
            return


if __name__ == "__main__":
    main()
