#!/usr/bin/env python3
"""Fetch GitHub Security Advisories as extra cyber training text (v3.1).
Small REST pages; append to data/raw/tokenizer/cyber/ghsa_v31.jsonl."""
import json, time, urllib.request
from pathlib import Path

OUT = Path("data/raw/tokenizer/cyber/ghsa_v31.jsonl")
OUT.parent.mkdir(parents=True, exist_ok=True)
n = 0
with open(OUT, "w", encoding="utf-8") as out:
    for page in range(1, 41):   # 40 pages x 100 = max 4000 advisories
        url = f"https://api.github.com/advisories?per_page=100&page={page}&type=reviewed"
        req = urllib.request.Request(url, headers={
            "User-Agent": "continuum-v31/1.0",
            "Accept": "application/vnd.github+json",
        })
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status == 403:
                    print("rate limited — stopping", flush=True)
                    break
                items = json.loads(r.read())
        except Exception as ex:
            print(f"page {page}: {ex}", flush=True)
            break
        if not items:
            break
        for a in items:
            ghsa = a.get("ghsa_id", "")
            summ = (a.get("summary") or "").strip()
            desc = (a.get("description") or "").strip()
            cves = ", ".join(v.get("vulnerability", {}).get("package", {}).get("name", "")
                             for v in (a.get("vulnerabilities") or [])[:3])
            sev = a.get("severity") or ""
            if len(desc) >= 100:
                text = f"{ghsa} ({sev}) {summ}\n{desc}"
                if cves:
                    text += f"\nAffected packages: {cves}"
                out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                out.flush()
                n += 1
        print(f"page {page}: cumulative {n}", flush=True)
        time.sleep(1.0)
print(f"GHSA total: {n} docs -> {OUT}")
