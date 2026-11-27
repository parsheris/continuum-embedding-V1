#!/usr/bin/env python3
"""Fetch EXTRA cyber training text for tokenizer v3.1 (one-shot retrain).

Contamination rules:
  - exclude every CVE id in data/raw/tokenizer/cyber/*.txt (existing training)
  - exclude every CVE id in data/raw/benchmark_external/cyber/*.jsonl (eval)
  - NVD windows disjoint from benchmark window (2026-08-01..2026-10-20)
  - no blog feeds (benchmark uses them)
  - no mobile/ICS ATT&CK (benchmark uses them; enterprise already trained)
Sources: older NVD windows + CAPEC + CWE (all never trained).
Output: data/raw/tokenizer/cyber/cyber_extra_v31.jsonl (RAW paragraph breaks).
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path("data/raw/tokenizer/cyber/cyber_extra_v31.jsonl")
MIN_CHARS = 120


def fetch_url(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "continuum-v31/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def excluded_cve_ids() -> set[str]:
    pat = re.compile(r"CVE-\d{4}-\d{4,7}")
    ids = set()
    for fp in Path("data/raw/tokenizer/cyber").glob("*.txt"):
        with open(fp, encoding="utf-8", errors="ignore") as f:
            for line in f:
                ids.update(pat.findall(line))
    n0 = len(ids)
    for fp in Path("data/raw/benchmark_external").rglob("*.jsonl"):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                ids.update(pat.findall(json.loads(line)["text"]))
    print(f"excluded CVE ids: training={n0}, +benchmark -> {len(ids)}")
    return ids


def strip_html(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    s = s.replace("&quot;", '"').replace("&#39;", "'").replace("&nbsp;", " ")
    return re.sub(r"[ \t]+", " ", s).strip()


def main() -> None:
    excluded = excluded_cve_ids()
    docs: list[str] = []
    OUT.parent.mkdir(parents=True, exist_ok=True)
    seen_head: set[str] = set()
    n_written = 0
    outf = open(OUT, "w", encoding="utf-8")

    def emit(d: str) -> None:
        nonlocal n_written
        d = d.replace("\r\n", "\n").replace("\r", "\n")
        if len(d) < MIN_CHARS:
            return
        h = d[:80]
        if h in seen_head:
            return
        seen_head.add(h)
        outf.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
        outf.flush()
        n_written += 1

    # 2) CAPEC (attack patterns with structured prose + examples)
    try:
        blob = fetch_url("https://capec.mitre.org/data/xml/capec_latest.xml")
        root = ET.fromstring(blob)
        got = 0
        for att in root.iter("{http://capec.mitre.org/capec-namespace*}Attack_Pattern"):
            pass  # namespace varies; use localname matching instead
        # localname-agnostic:
        for att in root.iter():
            if not att.tag.endswith("Attack_Pattern"):
                continue
            name = (att.attrib.get("Name") or "").strip()
            desc = ""
            for child in att.iter():   # Description may be nested
                if child.tag.split("}")[-1] == "Description" and not desc:
                    desc = strip_html(child.text or "")
            if name and len(desc) >= 100:
                emit(f"CAPEC {name}\n{desc}")
                got += 1
        print(f"  capec: {got}")
    except Exception as ex:
        print(f"  [skip] capec: {ex}")

    # 3) CWE (weakness descriptions)
    try:
        blob = fetch_url("https://cwe.mitre.org/data/xml/cwec_latest.xml.zip")
        import io, zipfile
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            xml_name = next(n for n in zf.namelist() if n.endswith(".xml"))
            root = ET.fromstring(zf.read(xml_name))
        got = 0
        for w in root.iter():
            if not w.tag.endswith("Weakness"):
                continue
            wid = w.get("ID", "")
            name = w.get("Name", "")
            desc = ""
            for child in w:
                if child.tag.split("}")[-1] == "Description":
                    desc = strip_html(child.text or "")
            if wid and len(desc) >= 100:
                emit(f"CWE-{wid}: {name}\n{desc}")
                got += 1
        print(f"  cwe: {got}")
    except Exception as ex:
        print(f"  [skip] cwe: {ex}")

    # 1) NVD windows (<=120 days each), across sparse-coverage years, until target
    base = "https://services.nvd.nist.gov/rest/json/cves/2.0"
    windows = [
        ("2021-01-01T00:00:00.000", "2021-04-29T23:59:59.999"),
        ("2022-06-01T00:00:00.000", "2022-09-28T23:59:59.999"),
        ("2023-11-01T00:00:00.000", "2024-02-28T23:59:59.999"),
        ("2024-07-01T00:00:00.000", "2024-10-28T23:59:59.999"),
        ("2025-06-01T00:00:00.000", "2025-09-28T23:59:59.999"),
        ("2026-01-01T00:00:00.000", "2026-04-29T23:59:59.999"),
    ]
    TARGET = int(10_000)   # fresh CVE docs target (bounded, fast)
    nvd_got = 0
    import datetime as _dt  # noqa
    for win_i, (start_d, end_d) in enumerate(windows):
        if nvd_got >= TARGET:
            break
        start = 0
        while nvd_got < TARGET:
            params = (f"?pubStartDate={start_d}&pubEndDate={end_d}"
                      f"&resultsPerPage=500&startIndex={start}")
            raw = None
            for attempt in range(3):
                try:
                    raw = fetch_url(base + params)
                    break
                except Exception as ex:
                    print(f"  nvd retry {attempt+1} [{start_d[:7]} s={start}]: {ex}")
                    time.sleep(3.0)
            if raw is None:
                break
            data = json.loads(raw)
            total = data.get("totalResults", 0)
            vulns = data.get("vulnerabilities", [])
            if not vulns:
                break
            for item in vulns:
                cve = item.get("cve", {})
                cid = cve.get("id", "")
                if cid in excluded:
                    continue
                eng = next((d["value"] for d in cve.get("descriptions", [])
                            if d.get("lang") == "en"), "")
                if eng and len(eng) >= 80:
                    sev = json.dumps(cve.get("metrics", {}))[:400]
                    emit(f"{cid}\n{eng}\nSeverity data: {sev}")
                    nvd_got += 1
                if nvd_got >= TARGET:
                    break
            start += 500
            time.sleep(0.75)
            if start >= total:
                break
        print(f"  nvd window {start_d[:7]}..{end_d[:7]}: {nvd_got:,} fresh | file has {n_written:,}", flush=True)
    print(f"  nvd total fresh: {nvd_got:,}")

    outf.close()
    n = sum(1 for _ in open(OUT, encoding="utf-8"))
    mb = OUT.stat().st_size / 1e6
    print(f"\nwrote {n} docs / {mb:.1f} MB -> {OUT}")
    print("NOTE: benchmark-window CVEs excluded; verify spot-check below")

    # spot-check contamination
    bench_ids = set()
    for fp in Path("data/raw/benchmark_external").rglob("*.jsonl"):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                bench_ids.update(re.findall(r"CVE-\d{4}-\d{4,7}", json.loads(line)["text"]))
    hit = 0
    with open(OUT, encoding="utf-8") as f:
        for line in f:
            if any(c in json.loads(line)["text"] for c in bench_ids):
                hit += 1
    print(f"contamination spot-check: {hit} of {n} docs reference benchmark CVE ids (must be 0)")


if __name__ == "__main__":
    main()
