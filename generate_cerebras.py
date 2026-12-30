#!/usr/bin/env python3
"""
High-throughput Cerebras qwen-3.8-27b batch worker for Renance university courses.

- Independent per-key rolling 60s TPM buckets (default: 145,000 TPM per account/key).
- Global flat unit queue across ALL queued courses so every worker stays busy
  (zero idle threads waiting on section barriers or 1-unit gap-fills).
- Fast JSON retry with tolerant backslash escaping for math/engineering courses.
- Automatically uploads each course to R2 and upserts learn.course_packs the
  moment all of that course's pending units finish.
- All credentials are read strictly from environment variables / GitHub Secrets.
"""
import collections
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
import psycopg2

CER_KEYS = []
for k in (os.environ.get("CEREBRAS_API_KEYS") or "").split(","):
    k = k.strip()
    if k and k not in CER_KEYS:
        CER_KEYS.append(k)
if not CER_KEYS:
    raise SystemExit("No CEREBRAS_API_KEYS environment variable set.")

MODEL = os.environ.get("CEREBRAS_MODEL", "qwen-3.8-27b")
# Per-key TPM cap (default 145,000 because keys are on separate accounts)
PER_KEY_TPM = int(os.environ.get("PER_KEY_TPM", "145000") or "145000")
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", str(max(4, 4 * len(CER_KEYS)))))
COURSE_LIMIT = int(os.environ.get("COURSE_LIMIT", "0") or "0")
MIN_CRS_NUM = int(os.environ.get("MIN_CRS_NUM", "15911") or "15911")
GAP_FILL = os.environ.get("GAP_FILL", "true").strip().lower() not in ("0", "false", "no")

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
R2_BUCKET = os.environ.get("R2_BUCKET", "renance")
DB_URL = os.environ["SUPABASE_DATABASE_URL"]


class RollingTPMLimiter:
    """Thread-safe rolling 60-second token-bucket pacer for a single API key."""

    def __init__(self, limit_per_min: int):
        self.limit = limit_per_min
        self.events: collections.deque[tuple[float, int]] = collections.deque()
        self.lock = threading.Lock()

    def _prune(self, now: float):
        cutoff = now - 60.0
        while self.events and self.events[0][0] < cutoff:
            self.events.popleft()

    def try_acquire(self, est_tokens: int) -> float:
        """Returns 0.0 if acquired, else seconds to wait."""
        with self.lock:
            now = time.monotonic()
            self._prune(now)
            used = sum(t for _, t in self.events)
            if used + est_tokens <= self.limit or not self.events:
                self.events.append((now, est_tokens))
                return 0.0
            return max(0.25, (self.events[0][0] + 60.0) - now + 0.1)

    def adjust(self, actual_tokens: int, est_tokens: int):
        diff = actual_tokens - est_tokens
        if diff > 0:
            with self.lock:
                self.events.append((time.monotonic(), diff))


LIMITERS = [RollingTPMLimiter(PER_KEY_TPM) for _ in CER_KEYS]
_rr_idx = 0
_rr_lock = threading.Lock()


def acquire_best_key(est_tokens: int) -> tuple[int, str]:
    """Pick the first key with TPM headroom; otherwise sleep briefly for the soonest one."""
    global _rr_idx
    while True:
        with _rr_lock:
            start = _rr_idx
            _rr_idx += 1
        min_wait = 10.0
        for offset in range(len(CER_KEYS)):
            idx = (start + offset) % len(CER_KEYS)
            wait = LIMITERS[idx].try_acquire(est_tokens)
            if wait == 0.0:
                return idx, CER_KEYS[idx]
            if wait < min_wait:
                min_wait = wait
        time.sleep(min(min_wait, 2.5))


def get_s3():
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def db_conn():
    return psycopg2.connect(DB_URL)


def parse_json_tolerant(raw_txt: str) -> dict:
    txt = (raw_txt or "").strip()
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        raise ValueError("No JSON object found in response")
    blob = m.group(0)
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        # Fix common unescaped LaTeX backslashes inside JSON strings
        fixed = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", blob)
        return json.loads(fixed)


def call_cerebras(prompt: str, max_tokens: int = 4200, est_tokens: int = 3200) -> dict:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.35,
        "disable_reasoning": True,
    }).encode("utf-8")

    last_err = None
    for attempt in range(5):
        key_idx, key = acquire_best_key(est_tokens)
        req = urllib.request.Request(
            "https://api.cerebras.ai/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=75) as r:
                d = json.loads(r.read().decode("utf-8"))
            usage = d.get("usage") or {}
            actual = int(usage.get("total_tokens") or est_tokens)
            LIMITERS[key_idx].adjust(actual, est_tokens)
            txt = d["choices"][0]["message"].get("content") or ""
            return parse_json_tolerant(txt)
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(8.0, 1.5 + attempt * 1.5)
                time.sleep(wait)
                continue
            time.sleep(0.8 + attempt * 0.5)
        except Exception as e:
            last_err = str(e)
            time.sleep(0.5 + attempt * 0.4)
    raise RuntimeError(f"Cerebras failed after retries: {last_err}")


def balance_mcqs(mcqs: list) -> list:
    letters = ["A", "B", "C", "D"]
    targets = [letters[i % 4] for i in range(len(mcqs))]
    random.shuffle(targets)
    out = []
    for i, q in enumerate(mcqs):
        if not isinstance(q, dict):
            continue
        opts = q.get("options") or {}
        ans = str(q.get("answer") or "").strip().upper()
        tgt = targets[i]
        if isinstance(opts, dict) and ans in opts and tgt in opts and ans != tgt:
            new_opts = dict(opts)
            new_opts[tgt], new_opts[ans] = new_opts[ans], new_opts[tgt]
            q = dict(q)
            q["options"] = new_opts
            q["answer"] = tgt
        out.append(q)
    return out


def generate_unit(cid: str, code: str, title: str, sec_title: str, u: tuple) -> tuple[str, str, dict]:
    uid, _sec_num, _seq, utitle = u
    notes_prompt = (
        f"Write a complete university lecture note for:\n"
        f"Course: {code} ({title})\n"
        f"Section: {sec_title}\n"
        f"Unit: {uid} - {utitle}\n\n"
        "Rules:\n"
        '- Never use the word "Part" anywhere in headings or body.\n'
        "- Return strict valid JSON ONLY (escape all quotes/backslashes).\n"
        '  "summary": 3-4 clear sentences summarizing the whole unit.\n'
        '  "notes": array of exactly 5 objects, each {"heading": "...", "body": "..."} '
        "with clear textbook prose (~140-180 words each, bold key terms with **...**, concrete examples).\n"
        '  "key_points": array of exactly 5 concise takeaway strings.'
    )
    notes_data = call_cerebras(notes_prompt, max_tokens=3600, est_tokens=2600)

    quiz_prompt = (
        f"Write university exam practice questions for:\n"
        f"Course: {code} ({title})\n"
        f"Unit: {uid} - {utitle}\n\n"
        "Rules:\n"
        '- Never use the word "Part".\n'
        "- Return strict valid JSON ONLY (escape all quotes/backslashes):\n"
        "{\n"
        '  "quiz": [ 15 MCQ objects, each {"type": "mcq", "stem": "...", '
        '"options": {"A": "...", "B": "...", "C": "...", "D": "..."}, '
        '"answer": "A|B|C|D", "explanation": "..."} ],\n'
        '  "theory": [ 5 theory objects, each {"type": "theory", "stem": "...", '
        '"answer": "Model answer: ...", "explanation": "Marking guide: ..."} ]\n'
        "}"
    )
    quiz_data = call_cerebras(quiz_prompt, max_tokens=4500, est_tokens=3400)
    mcqs = balance_mcqs(quiz_data.get("quiz") or [])
    theory = quiz_data.get("theory") or []
    return cid, uid, {
        "topic_id": uid,
        "title": utitle,
        "summary": str(notes_data.get("summary") or "").strip(),
        "notes": notes_data.get("notes") or [],
        "key_points": notes_data.get("key_points") or [],
        "source": "study_pack",
        "quiz": mcqs,
        "theory_questions": theory,
        "theory": theory,
    }


def compute_stats(lessons: dict) -> tuple[int, int, int, int]:
    words = sum(
        len(str(rec.get("summary", "")).split())
        + sum(len(str(n.get("body", "")).split()) for n in (rec.get("notes") or []) if isinstance(n, dict))
        for rec in lessons.values()
        if isinstance(rec, dict)
    )
    mcqs = sum(len(rec.get("quiz") or []) for rec in lessons.values() if isinstance(rec, dict))
    theory = sum(len(rec.get("theory_questions") or []) for rec in lessons.values() if isinstance(rec, dict))
    return len(lessons), words, mcqs, theory


def save_course(s3, meta: dict):
    ordered = {k: meta["lessons"][k] for k in sorted(meta["lessons"].keys())}
    pack = {
        "v": 1,
        "course_id": meta["cid"],
        "title": meta["title"],
        "code": meta["code"],
        "lessons": ordered,
    }
    body = json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    s3.put_object(Bucket=R2_BUCKET, Key=meta["r2_key"], Body=body, ContentType="application/json")
    u_n, w_n, m_n, th_n = compute_stats(ordered)
    conn = db_conn()
    try:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO learn.course_packs (course_id, code, title, r2_key, status, units, words, mcqs, theory, note, generated_at, updated_at)
            VALUES (%s, %s, %s, %s, 'ready', %s, %s, %s, %s, 'cerebras qwen-3.8-27b', NOW(), NOW())
            ON CONFLICT (course_id) DO UPDATE SET
                code = EXCLUDED.code,
                title = EXCLUDED.title,
                r2_key = EXCLUDED.r2_key,
                status = 'ready',
                units = EXCLUDED.units,
                words = EXCLUDED.words,
                mcqs = EXCLUDED.mcqs,
                theory = EXCLUDED.theory,
                note = EXCLUDED.note,
                updated_at = NOW()
        """, (meta["cid"], meta["code"], meta["title"], meta["r2_key"], u_n, w_n, m_n, th_n))
        conn.commit()
    finally:
        conn.close()
    return u_n, w_n, m_n, th_n


def main():
    print(
        f"Starting fast Cerebras worker: model={MODEL}, keys={len(CER_KEYS)}, "
        f"PER_KEY_TPM={PER_KEY_TPM} (total={PER_KEY_TPM * len(CER_KEYS)}), "
        f"MAX_WORKERS={MAX_WORKERS}, COURSE_LIMIT={COURSE_LIMIT}, GAP_FILL={GAP_FILL}",
        flush=True,
    )
    s3 = get_s3()
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT c.course_id, c.code, c.title,
               COALESCE(cp.units, 0) AS pack_units,
               COALESCE(cp.r2_key, '') AS r2_key,
               (SELECT count(*)::int FROM learn.units u WHERE u.course_id = c.course_id) AS db_units
        FROM learn.courses c
        LEFT JOIN learn.course_packs cp ON cp.course_id = c.course_id
        WHERE c.course_id ~ '^CRS-[0-9]+$'
          AND CAST(SUBSTRING(c.course_id FROM 5) AS INTEGER) >= %s
        ORDER BY CAST(SUBSTRING(c.course_id FROM 5) AS INTEGER) ASC
    """, (MIN_CRS_NUM,))
    rows = cur.fetchall()
    conn.close()

    queued = []
    for cid, code, title, pack_units, r2_key, db_units in rows:
        if db_units == 0 or pack_units >= db_units:
            continue
        if pack_units > 0 and not GAP_FILL:
            continue
        queued.append((cid, code, title, pack_units, r2_key, db_units))

    if COURSE_LIMIT > 0:
        queued = queued[:COURSE_LIMIT]
    if not queued:
        print("Nothing to do!", flush=True)
        return

    course_meta: dict[str, dict] = {}
    all_tasks = []

    conn = db_conn()
    cur = conn.cursor()
    for cid, code, title, pack_units, existing_r2_key, db_units in queued:
        cur.execute("SELECT section, title FROM learn.course_sections WHERE course_id = %s ORDER BY section", (cid,))
        sec_map = {s: t for s, t in cur.fetchall()}
        cur.execute("SELECT unit_id, section, seq, title FROM learn.units WHERE course_id = %s ORDER BY section, seq", (cid,))
        units = cur.fetchall()

        r2_key = existing_r2_key or f"courses/{title}.json"
        lessons = {}
        if pack_units > 0:
            try:
                raw = s3.get_object(Bucket=R2_BUCKET, Key=r2_key)["Body"].read()
                lessons = json.loads(raw).get("lessons") or {}
            except Exception:
                lessons = {}

        pending = [u for u in units if u[0] not in lessons or not (lessons[u[0]].get("notes") and lessons[u[0]].get("quiz"))]
        if not pending:
            continue
        course_meta[cid] = {
            "cid": cid,
            "code": code,
            "title": title,
            "r2_key": r2_key,
            "db_units": len(units),
            "remaining": len(pending),
            "failed": 0,
            "lessons": lessons,
        }
        for u in pending:
            all_tasks.append((cid, code, title, sec_map.get(u[1], ""), u))
    conn.close()

    print(f"Queued {len(all_tasks)} units across {len(course_meta)} courses into ONE flat parallel pool...", flush=True)
    t_all = time.perf_counter()
    done_units = 0
    done_courses = 0
    total_courses = len(course_meta)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(generate_unit, *t): t for t in all_tasks}
        for f in as_completed(futs):
            cid, code, title, _st, u = futs[f]
            meta = course_meta[cid]
            try:
                _cid, uid, rec = f.result()
                meta["lessons"][uid] = rec
            except Exception as e:
                meta["failed"] += 1
                print(f"  WARN {code} {u[0]}: {e}", flush=True)

            done_units += 1
            meta["remaining"] -= 1
            if done_units % 25 == 0:
                elapsed = time.perf_counter() - t_all
                rate = done_units / (elapsed / 60.0) if elapsed > 0 else 0
                print(f"  ... {done_units}/{len(all_tasks)} units done ({rate:.1f} units/min, {elapsed/60:.1f}m elapsed)", flush=True)

            if meta["remaining"] == 0:
                u_n, w_n, m_n, th_n = save_course(s3, meta)
                done_courses += 1
                print(
                    f"[{done_courses}/{total_courses}] SAVED {meta['code']} ({meta['title']}) -> "
                    f"{u_n}/{meta['db_units']} units | {w_n} words | {m_n} MCQs | {th_n} theory (failed={meta['failed']})",
                    flush=True,
                )

    print(f"ALL DONE: {done_courses}/{total_courses} courses ({done_units} units) in {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
