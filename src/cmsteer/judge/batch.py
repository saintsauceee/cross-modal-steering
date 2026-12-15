"""The concept-rate judge through Gemini's Batch API (half the standard price; how the paper's verdicts were made).

The requests are the ones `concept_rate` sends one at a time (`pairs` + `request_parts`), as Batch request lines; images
go through the Files API first (files expire after 48 h, so uploading and submitting belong together). Each step can
be run again: uploads, submitted chunks and collected verdicts are recorded under <run>/judge/batch/.

    upload(run)    images of every pair still to judge, plus the exemplar grid  -> judge/batch/files_manifest.json
    submit(run)    request chunks as Batch jobs                                  -> judge/batch/jobs.json
    status(run)    per-job state and request counts (free)
    collect(run)   finished jobs -> judge/verdicts_{text,image}.jsonl (source "batch") and concept-rate_scores.csv
    submit(run, retry=True)   resubmits pairs that finished jobs returned without a verdict

Needs GEMINI_API_KEY; every step for a run must use the same key (Batch jobs and uploaded files belong to its project).
Batch jobs finish within 24 h (usually much sooner) and are billed on completion.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from cmsteer.judge.concept_rate import MODEL, SCHEMA, label, pairs, request_parts, write_scores

GENCFG = {"responseMimeType": "application/json", "responseSchema": SCHEMA,
          "thinkingConfig": {"includeThoughts": True, "thinkingLevel": "LOW"}}
PRICE_BATCH = {"input": 0.375, "output": 1.875}       # $ / 1M tokens, gemini-3.7-flash Batch (output incl. thinking)
CHUNK = 5000
MIN_FILE_LIFE_H = 30                                  # resubmit only while every uploaded file lives this much longer


def _dir(run) -> Path:
    d = Path(run) / "judge" / "batch"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _client():
    from google import genai
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _judged(run, medium) -> set:
    p = Path(run) / "judge" / f"verdicts_{medium}.jsonl"
    return {json.loads(line)["eid"] for line in open(p)} if p.exists() else set()


def _todo(run, medium) -> list[dict]:
    done = _judged(run, medium)
    return [r for r in pairs(run, medium) if r["eid"] not in done]


def _files(run, rec) -> list[str]:
    return [p[1] for p in request_parts(rec, run) if not isinstance(p, str)]


def _manifest(run) -> dict:
    p = _dir(run) / "files_manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def upload(run, workers: int = 4, limit: int | None = None, log=print) -> None:
    """Upload every image the remaining image pairs need (and the exemplar grid) unless it is already uploaded and
    lives at least MIN_FILE_LIFE_H more hours. Few workers: the Files API has request quotas."""
    client, man, lock = _client(), _manifest(run), threading.Lock()
    done = _judged(run, "image")
    todo_pairs = [r for r in pairs(run, "image")[:limit] if r["eid"] not in done]       # the pairs submit would send
    paths = sorted({p for r in todo_pairs for p in _files(run, r)})
    now = datetime.now(timezone.utc).timestamp()
    todo = [p for p in paths if not (p in man and man[p]["expires"] - now > MIN_FILE_LIFE_H * 3600)]
    log(f"[upload] {len(paths)} files, {len(paths) - len(todo)} already uploaded, {len(todo)} to upload")
    out = _dir(run) / "files_manifest.json"

    def up(p):
        err = None
        for k in range(6):
            try:
                f = client.files.upload(file=p, config={"mime_type": "image/png"})
                with lock:
                    man[p] = {"name": f.name, "uri": f.uri, "expires": f.expiration_time.timestamp()}
                return True
            except Exception as e:                       # quota and transient errors
                err = e
                time.sleep(3 * (k + 1))
        log(f"[upload] FAILED {p}: {err}")
        return False

    ok = 0
    with ThreadPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(up, todo), 1):
            ok += bool(r)
            if k % 500 == 0 or k == len(todo):
                with lock:
                    out.write_text(json.dumps(man))
                log(f"[upload] {k}/{len(todo)}")
    out.write_text(json.dumps(man))
    if ok < len(todo):
        raise RuntimeError(f"{len(todo) - ok} uploads failed; run upload again")


def _line(run, rec, uris) -> str:
    parts = [{"text": p} if isinstance(p, str) else {"fileData": {"fileUri": uris[p[1]], "mimeType": "image/png"}}
             for p in request_parts(rec, run)]
    return json.dumps({"key": rec["eid"], "request": {"contents": [{"role": "user", "parts": parts}],
                                                      "generationConfig": GENCFG}}, ensure_ascii=False)


def submit(run, media=("text", "image"), chunk: int = CHUNK, max_jobs: int | None = None, limit: int | None = None,
           retry: bool = False, log=print) -> None:
    """Write the remaining pairs as Batch request files of `chunk` lines and submit one job per file. Chunks already
    submitted are skipped (chunks are cut from the full pair list, so they are the same on every run). With retry,
    pairs whose job has been collected but came back without a verdict are resubmitted instead."""
    client, D = _client(), _dir(run)
    jobs_path = D / "jobs.json"
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else []
    have = {j["group"] for j in jobs}
    man = _manifest(run)
    uris = {k: v["uri"] for k, v in man.items()}
    groups = []
    for medium in media:
        allp = pairs(run, medium)
        done = _judged(run, medium)
        if retry:
            collected = {k for j in jobs if j.get("collected") and j["group"].startswith(medium)
                         for k in j.get("keys", [])}
            todo = [r for r in allp if r["eid"] in collected and r["eid"] not in done][:limit]
            rnd = 1 + sum(1 for j in jobs if j["group"].startswith(f"{medium}_r"))
            groups += [(f"{medium}_r{rnd}_{k // chunk:02d}", todo[k:k + chunk]) for k in range(0, len(todo), chunk)]
        else:
            allp = allp[:limit]
            groups += [(f"{medium}_{k // chunk:02d}", [r for r in allp[k:k + chunk] if r["eid"] not in done])
                       for k in range(0, len(allp), chunk)]
    if any(g.startswith("image") and lst for g, lst in groups if g not in have):
        need = {p for g, lst in groups if g.startswith("image") and g not in have for r in lst for p in _files(run, r)}
        lack = sorted(need - set(uris))
        if lack:
            raise RuntimeError(f"{len(lack)} images not uploaded (e.g. {lack[0]}); run upload first")
        left = min(man[p]["expires"] for p in need) - datetime.now(timezone.utc).timestamp()
        if left < MIN_FILE_LIFE_H * 3600:
            raise RuntimeError(f"uploaded images expire in {left / 3600:.1f} h; run upload again")
    made = 0
    for g, lst in groups:
        if g in have or not lst:
            continue
        if max_jobs is not None and made >= max_jobs:
            break
        path = D / f"requests_{g}.jsonl"
        with open(path, "w") as f:
            for r in lst:
                f.write(_line(run, r, uris) + "\n")
        name = f"{Path(run).name}-{g}"
        up = client.files.upload(file=str(path), config={"mime_type": "application/jsonl", "display_name": name})
        job = client.batches.create(model=MODEL, src=up.name, config={"display_name": f"judge-{name}"})
        jobs.append({"group": g, "job": job.name, "input_file": up.name, "n": len(lst), "keys": [r["eid"] for r in lst],
                     "created": time.time()})
        jobs_path.write_text(json.dumps(jobs, indent=1))
        made += 1
        log(f"[submit] {g}: {job.name}, {len(lst)} requests, {path.stat().st_size / 1e6:.1f} MB")
    if not made:
        log("[submit] nothing to submit")


def status(run, log=print) -> dict:
    """State and Gemini's own request counts per job (finished jobs report successes and failures)."""
    key, tot = os.environ["GEMINI_API_KEY"], Counter()
    jobs = json.loads((_dir(run) / "jobs.json").read_text())
    for j in jobs:
        if j.get("collected"):                       # done; also avoids asking another key's project about it
            log(f"{j['group']}: collected")
            continue
        o = None
        for k in range(4):
            try:
                req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/{j['job']}",
                                             headers={"x-goog-api-key": key})
                o = json.load(urllib.request.urlopen(req, timeout=60))
                break
            except Exception:
                time.sleep(2 * (k + 1))
        if o is None:
            log(f"{j['group']}: status unavailable")
            continue
        md = o.get("metadata", o)
        bs = md.get("batchStats", {})
        ok, bad, pend = (int(bs.get(x, 0)) for x in ("successfulRequestCount", "failedRequestCount",
                                                     "pendingRequestCount"))
        tot.update(ok=ok, failed=bad, pending=pend)
        log(f"{j['group']}: {md.get('state', '?')} ({j['n']} requests, {(time.time() - j['created']) / 3600:.1f} h) "
            f"ok {ok} failed {bad} pending {pend}")
    log(f"TOTAL ok {tot['ok']:,} failed {tot['failed']:,} pending {tot['pending']:,}")
    return dict(tot)


def _parse(resp):
    parts = resp["candidates"][0]["content"]["parts"]
    thoughts = "\n".join(p["text"] for p in parts if p.get("thought") and "text" in p).strip()
    answer = "".join(p["text"] for p in parts if not p.get("thought") and "text" in p)
    u = resp.get("usageMetadata", {})
    return json.loads(answer)["verdict"], thoughts, {
        "prompt": u.get("promptTokenCount", 0), "output": u.get("candidatesTokenCount", 0),
        "thoughts": u.get("thoughtsTokenCount", 0), "total": u.get("totalTokenCount", 0)}


def collect(run, log=print) -> dict:
    """Download finished jobs and append their verdicts (records as the released verdicts_*.jsonl: the pair, verdict,
    label, reasoning, token usage, source "batch"); pairs already judged are kept. Then rewrite the scores."""
    client, D = _client(), _dir(run)
    jobs_path = D / "jobs.json"
    jobs = json.loads(jobs_path.read_text())
    recs = {m: {r["eid"]: r for r in pairs(run, m)} for m in ("text", "image")}
    (D / "raw").mkdir(exist_ok=True)
    errors, use = Counter(), Counter()
    for j in jobs:
        raw = D / "raw" / f"{j['group']}.jsonl"
        if not raw.exists():
            job = client.batches.get(name=j["job"])
            if "SUCCEEDED" not in str(job.state):
                log(f"{j['group']}: {job.state}, not collected")
                continue
            raw.write_bytes(client.files.download(file=job.dest.file_name))
        medium = "text" if j["group"].startswith("text") else "image"
        judged = _judged(run, medium)
        with open(Path(run) / "judge" / f"verdicts_{medium}.jsonl", "a") as f:
            for line in open(raw):
                if not line.strip():
                    continue
                o = json.loads(line)
                if "response" not in o:
                    errors[f"request error {o.get('error', {}).get('code')}"] += 1
                    continue
                try:
                    v, why, u = _parse(o["response"])
                except Exception as e:                 # empty or malformed answers
                    errors[type(e).__name__] += 1
                    continue
                if o["key"] in judged:
                    continue
                r = recs[medium][o["key"]]
                f.write(json.dumps(dict(r, verdict=v, label=label(r["asked_pole"], r["steer_pole"], r["steered_is_a"], v),
                                        reasoning=why, usage=u, source="batch"), ensure_ascii=False) + "\n")
                judged.add(o["key"])
                use.update(u)
        j["collected"] = True
        jobs_path.write_text(json.dumps(jobs, indent=1))
    cost = use["prompt"] / 1e6 * PRICE_BATCH["input"] + (use["output"] + use["thoughts"]) / 1e6 * PRICE_BATCH["output"]
    left = {m: len(recs[m]) - len(_judged(run, m)) for m in recs}
    summary = {"collected_cost_usd": round(cost, 2), "errors": dict(errors), "pairs_left": left}
    write_scores(run)
    log(json.dumps(summary))
    return summary
