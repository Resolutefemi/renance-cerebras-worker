#!/usr/bin/env python3
"""
Cerebras qwen-3.8-27b paced batch worker for Renance university courses.

- Strictly respects the tokens-per-minute (TPM) window using a rolling 60s
  token-bucket pacer (default: 120,000 TPM per run, 80% of Cerebras's 150k cap).
- Processes courses section-by-section so each burst stays small and clean.
- Supports gap-filling missing units in existing partial packs AND generating
  brand-new courses from learn.courses (CRS-15911+ by default, or any course).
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
TPM_LIMIT = int(os.environ.get("TPM_LIMIT", "120000") or "120000")
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "4") or "4")
COURSE_LIMIT = int(os.environ.get("COURSE_LIMIT", "50") or "50")
MIN_CRS_NUM = int(os.environ.get("MIN_CRS_NUM", "15911") or "15911")
GAP_FILL = os.environ.get("GAP_FILL", "true").strip().lower() not in ("0", "false", "no")

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
R2_BUCKET = os.environ.get("R2_BUCKET", "renance")
DB_URL = os.environ["SUPABASE_DATABASE_URL"]

_rr_idx = 0
_rr_lock = threading.Lock()


def next_key() -> str:
    global _rr_idx
    with _rr_lock:
        k = CER_KEYS[_rr_idx % len(CER_KEYS)]
        _rr_idx += 1
        return k


class RollingTPMLimiter:
    """Thread-safe rolling 60-second token-bucket pacer."""

    def __init__(self, limit_per_min: int):
        self.limit = limit_per_min
        self.events: collections.deque[tuple[float, int]] = collections.deque()
        self.lock = threading.Lock()

    def _prune(self, now: float):
        cutoff = now - 60.0
        while self.events and self.events[0][0] < cutoff:
            self.events.popleft()

    def acquire(self, est_tokens: int):
        while True:
            with self.lock:
                now = time.monotonic()
                self._prune(now)
                used = sum(t for _, t in self.events)
                if used + est_tokens <= self.limit or not self.events:
                    self.events.append((now, est_tokens))
                    return
                wait = max(0.5, (self.events[0][0] + 60.0) - now + 0.2)
            time.sleep(min(wait, 10.0))

    def adjust(self, actual_tokens: int, est_tokens: int):
        diff = actual_tokens - est_tokens
        if diff > 0:
            with self.lock:
                self.events.append((time.monotonic(), diff))


TPM = RollingTPMLimiter(TPM_LIMIT)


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


def call_cerebras(prompt: str, max_tokens: int = 4200, est_tokens: int = 3500) -> dict:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.35,
        "disable_reasoning": True,
    }).encode("utf-8")

    last_err = None
    for attempt in range(8):
        TPM.acquire(est_tokens)
        key = next_key()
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
            with urllib.request.urlopen(req, timeout=90) as r:
                d = json.loads(r.read().decode("utf-8"))
            usage = d.get("usage") or {}
            actual = int(usage.get("total_tokens") or est_tokens)
            TPM.adjust(actual, est_tokens)
            txt = (d["choices"][0]["message"].get("content") or "").strip()
            m = re.search(r"\{[\s\S]*\}", txt)
            if not m:
                raise ValueError("No JSON object found in response")
            return json.loads(m.group(0))
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(25.0, 4.0 + attempt * 3.0)
                time.sleep(wait)
                continue
            time.sleep(1.5 + attempt)
        except Exception as e:
            last_err = str(e)
            time.sleep(1.2 + attempt)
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


def generate_unit(code: str, title: str, sec_title: str, u: tuple) -> tuple[str, dict]:
    uid, _sec_num, _seq, utitle = u
    notes_prompt = (
        f"Write a complete university lecture note for:\n"
        f"Course: {code} ({title})\n"
        f"Section: {sec_title}\n"
        f"Unit: {uid} - {utitle}\n\n"
        "Rules:\n"
        '- Never use the word "Part" anywhere in headings or body.\n'
        "- Escape all quotes and backslashes properly for strict JSON.\n"
        "- Return strict JSON ONLY with keys:\n"
        '  "summary": 3-4 clear sentences summarizing the whole unit.\n'
        '  "notes": array of exactly 5 objects, each {"heading": "...", "body": "..."} '
        "with clear textbook prose (~140-180 words each, bold key terms with **...**, concrete examples).\n"
        '  "key_points": array of exactly 5 concise takeaway strings.'
    )
    notes_data = call_cerebras(notes_prompt, max_tokens=3600, est_tokens=2800)

    quiz_prompt = (
        f"Write university exam practice questions for:\n"
        f"Course: {code} ({title})\n"
        f"Unit: {uid} - {utitle}\n\n"
        "Rules:\n"
        '- Never use the word "Part".\n'
        "- Escape all quotes and backslashes properly for strict JSON.\n"
        "- Return strict JSON ONLY:\n"
        "{\n"
        '  "quiz": [ 15 MCQ objects, each {"type": "mcq", "stem": "...", '
        '"options": {"A": "...", "B": "...", "C": "...", "D": "..."}, '
        '"answer": "A|B|C|D", "explanation": "..."} ],\n'
        '  "theory": [ 5 theory objects, each {"type": "theory", "stem": "...", '
        '"answer": "Model answer: ...", "explanation": "Marking guide: ..."} ]\n'
        "}"
    )
    quiz_data = call_cerebras(quiz_prompt, max_tokens=4500, est_tokens=3500)
    mcqs = balance_mcqs(quiz_data.get("quiz") or [])
    theory = quiz_data.get("theory") or []
    return uid, {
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


def upsert_course_pack(cid, code, title, r2_key, units, words, mcqs, theory):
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
        """, (cid, code, title, r2_key, units, words, mcqs, theory))
        conn.commit()
    finally:
        conn.close()


def main():
    print(
        f"Starting Cerebras worker: model={MODEL}, keys={len(CER_KEYS)}, "
        f"TPM_LIMIT={TPM_LIMIT}, MAX_WORKERS={MAX_WORKERS}, COURSE_LIMIT={COURSE_LIMIT}, GAP_FILL={GAP_FILL}",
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

    targets = []
    for cid, code, title, pack_units, r2_key, db_units in rows:
        if db_units == 0:
            continue
        if pack_units >= db_units:
            continue
        if pack_units > 0 and not GAP_FILL:
            continue
        targets.append((cid, code, title, pack_units, r2_key, db_units))

    if COURSE_LIMIT > 0:
        targets = targets[:COURSE_LIMIT]
    print(f"Courses queued (new + gap-fill): {len(targets)}", flush=True)
    if not targets:
        print("Nothing to do!", flush=True)
        return

    t_all = time.perf_counter()
    for idx, (cid, code, title, pack_units, existing_r2_key, db_units) in enumerate(targets, 1):
        t0 = time.perf_counter()
        conn = db_conn()
        cur = conn.cursor()
        cur.execute("SELECT section, title FROM learn.course_sections WHERE course_id = %s ORDER BY section", (cid,))
        sec_map = {s: t for s, t in cur.fetchall()}
        cur.execute("SELECT unit_id, section, seq, title FROM learn.units WHERE course_id = %s ORDER BY section, seq", (cid,))
        units = cur.fetchall()
        conn.close()

        r2_key = existing_r2_key or f"courses/{title}.json"
        lessons = {}
        if pack_units > 0:
            try:
                raw = s3.get_object(Bucket=R2_BUCKET, Key=r2_key)["Body"].read()
                lessons = (json.loads(raw).get("lessons") or {})
            except Exception:
                lessons = {}

        pending = [u for u in units if u[0] not in lessons or not (lessons[u[0]].get("notes") and lessons[u[0]].get("quiz"))]
        if not pending:
            continue

        # Group pending units by section to respect minute windows smoothly
        by_sec: dict[int, list] = {}
        for u in pending:
            by_sec.setdefault(u[1], []).append(u)

        failed = []
        for sec_num in sorted(by_sec.keys()):
            sec_units = by_sec[sec_num]
            sec_title = sec_map.get(sec_num, "")
            with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(sec_units))) as ex:
                futs = {ex.submit(generate_unit, code, title, sec_title, u): u for u in sec_units}
                for f in as_completed(futs):
                    u = futs[f]
                    try:
                        k, rec = f.result()
                        lessons[k] = rec
                    except Exception as e:
                        failed.append((sec_title, u, str(e)))

        # Final retry pass for any failed unit
        if failed:
            retries = [(st, u) for st, u, _ in failed]
            failed = []
            time.sleep(3.0)
            for st, u in retries:
                try:
                    k, rec = generate_unit(code, title, st, u)
                    lessons[k] = rec
                except Exception as e:
                    failed.append((u[0], str(e)))

        ordered = {k: lessons[k] for k in sorted(lessons.keys())}
        pack = {
            "v": 1,
            "course_id": cid,
            "title": title,
            "code": code,
            "lessons": ordered,
        }
        body = json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        s3.put_object(Bucket=R2_BUCKET, Key=r2_key, Body=body, ContentType="application/json")
        u_n, w_n, m_n, th_n = compute_stats(ordered)
        upsert_course_pack(cid, code, title, r2_key, u_n, w_n, m_n, th_n)
        print(
            f"[{idx}/{len(targets)}] {code} ({title}) -> {u_n}/{len(units)} units | "
            f"{w_n} words | {m_n} MCQs | {th_n} theory | {time.perf_counter()-t0:.1f}s (failed={len(failed)})",
            flush=True,
        )

    print(f"DONE in {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
