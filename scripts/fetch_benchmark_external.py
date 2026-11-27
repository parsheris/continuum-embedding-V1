#!/usr/bin/env python3
"""Fetch EXTERNAL never-trained benchmark sets for the tokenizer lock test.

None of these sources entered tokenizer training. Output: JSONL (raw whitespace)
under data/raw/benchmark_external/{code,cyber,systems}/.

Lock rule (peer review): v3 at/above ModernBERT within 1-2% on external code+cyber,
clearly ahead on systems, beats CodeLlama everywhere.
"""

from __future__ import annotations

import json
import random
import re
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

OUT = Path("data/raw/benchmark_external")
MIN_CHARS = 200


def write_jsonl(path: Path, docs: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            d = d.replace("\r\n", "\n").replace("\r", "\n")
            if len(d) < MIN_CHARS:
                continue
            f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
            n += 1
    print(f"  wrote {n:4d} docs -> {path}")
    return n


def fetch_url(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "continuum-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ---------------- CODE: CodeSearchNet + CoIR ----------------
def fetch_code():
    print("== CODE ==")
    docs: list[str] = []
    try:
        from datasets import load_dataset
        for lang in ["python", "go", "java", "javascript", "php", "ruby"]:
            n = 0
            try:
                ds = load_dataset("code-search-net/code_search_net", lang, split="train", streaming=True)
                for row in ds:
                    func = row.get("whole_func_string") or row.get("func_code_string") or ""
                    doc = row.get("func_documentation_string") or ""
                    text = (doc.strip() + "\n\n" if doc else "") + func
                    if len(text) >= MIN_CHARS:
                        docs.append(text)
                        n += 1
                    if n >= 150:
                        break
                print(f"  code_search_net/{lang}: {n}")
            except Exception as ex:
                print(f"  [skip] code_search_net/{lang}: {ex}")
    except Exception as ex:
        print(f"  [skip] datasets lib: {ex}")
    # CoIR — retrieval benchmark corpora (code side); optional
    for repo in ["kagnlp/coir", "spider-101/CoIR", "jhu-cogsci/coir"]:
        try:
            from datasets import load_dataset
            ds = load_dataset(repo, split="test", streaming=True)
            n = 0
            for row in ds:
                # rows typically have corpus code passages
                for k in ("corpus", "passage", "text", "code", "document"):
                    v = row.get(k)
                    if isinstance(v, str) and len(v) >= MIN_CHARS:
                        docs.append(v)
                        n += 1
                        break
                if n >= 200:
                    break
            print(f"  {repo}/test: {n}")
            break
        except Exception as ex:
            print(f"  [skip] {repo}: {ex}")
    random.Random(7).shuffle(docs)
    return write_jsonl(OUT / "code" / "external_code.jsonl", docs)


# ---------------- CYBER: newer NVD + mobile/ics ATT&CK + blogs ----------------
def corpus_cve_ids() -> set[str]:
    ids = set()
    pat = re.compile(r"CVE-\d{4}-\d{4,7}")
    for fp in Path("data/raw/tokenizer/cyber").glob("*.txt"):
        with open(fp, encoding="utf-8", errors="ignore") as f:
            for line in f:
                ids.update(pat.findall(line))
    print(f"  corpus CVE ids to exclude: {len(ids)}")
    return ids


def fetch_cyber():
    print("== CYBER ==")
    docs: list[str] = []
    exclude = corpus_cve_ids()

    # 1) newer NVD window (never trained: published after corpus cutoff ~2026-10-20)
    #    use window 2026-10-01..2026-10-20 — wait, corpus was fetched 2026-10-20 and
    #    likely included recent CVEs; instead use a FORWARD window if available, or
    #    a disjoint recent window + ID exclusion. Use 2026-08-01..2026-10-20 + exclude.
    base = "https://services.nvd.nist.gov/rest/json/cves/2.0"
    got = 0
    try:
        start = 0
        while got < 400 and start < 2000:
            params = (f"?pubStartDate=2026-08-01T00:00:00.000&pubEndDate=2026-10-20T23:59:59.999"
                      f"&resultsPerPage=200&startIndex={start}")
            raw = None
            for attempt in range(3):
                try:
                    raw = fetch_url(base + params, timeout=120)
                    break
                except Exception as retry_ex:
                    print(f"  nvd retry {attempt+1}: {retry_ex}")
                    time.sleep(2.0)
            if raw is None:
                break
            data = json.loads(raw)
            for item in data.get("vulnerabilities", []):
                cve = item.get("cve", {})
                cid = cve.get("id", "")
                if cid in exclude:
                    continue
                descs = cve.get("descriptions", [])
                eng = next((d["value"] for d in descs if d.get("lang") == "en"), "")
                metrics = json.dumps(cve.get("metrics", {}))
                if eng and len(eng) >= 80:
                    docs.append(f"{cid}: {eng}\nCVSS metrics: {metrics[:1500]}")
                    got += 1
                if got >= 400:
                    break
            start += 200
            time.sleep(0.7)
            if start >= data.get("totalResults", 0):
                break
        print(f"  nvd newer window (excl. corpus): {got}")
    except Exception as ex:
        print(f"  [skip] nvd: {ex}")

    # 2) MITRE mobile-attack + ics-attack (enterprise was trained; these were NOT)
    for name, url in [
        ("mobile", "https://raw.githubusercontent.com/mitre/cti/master/mobile-attack/mobile-attack.json"),
        ("ics", "https://raw.githubusercontent.com/mitre/cti/master/ics-attack/ics-attack.json"),
    ]:
        try:
            raw = fetch_url(url, timeout=120)
            bundle = json.loads(raw)
            got = 0
            for obj in bundle.get("objects", []):
                if obj.get("type") not in ("attack-pattern", "x-mitre-tactic"):
                    continue
                desc = obj.get("description", "") or ""
                name_ = obj.get("name", "")
                if len(desc) >= 150:
                    docs.append(f"[{name}] {name_}: {desc}")
                    got += 1
            print(f"  mitre {name}-attack: {got}")
        except Exception as ex:
            print(f"  [skip] mitre {name}: {ex}")

    # 3) security blogs via RSS (Krebs + SecurityWeek) — never in Primus/RedSage
    import xml.etree.ElementTree as ET
    for feed_url in ["https://krebsonsecurity.com/feed/",
                     "https://www.securityweek.com/feed/",
                     "https://feeds.feedburner.com/TheHackerNews",
                     "https://www.bleepingcomputer.com/feed/",
                     "https://darkreading.com/rss.xml",
                     "https://www.csoonline.com/feed/"]:
        try:
            raw = fetch_url(feed_url, timeout=60)
            root = ET.fromstring(raw)
            got = 0
            for item in root.iter("item"):
                title = item.findtext("title") or ""
                # strip HTML from description
                desc = item.findtext("description") or ""
                desc = re.sub(r"<[^>]+>", " ", desc)
                desc = re.sub(r"\s+", " ", desc).strip()
                if len(desc) >= 200:
                    docs.append(f"{title}\n{desc}")
                    got += 1
                if got >= 250:
                    break
            print(f"  blog {feed_url.split('/')[2]}: {got}")
        except Exception as ex:
            print(f"  [skip] {feed_url}: {ex}")

    random.Random(11).shuffle(docs)
    return write_jsonl(OUT / "cyber" / "external_cyber.jsonl", docs)


# ---------------- SYSTEMS: man pages + kernel docs + unseen RFCs ----------------
def fetch_systems():
    print("== SYSTEMS ==")
    docs: list[str] = []

    # 1) man pages — kernel.org man-pages tarball (never trained)
    try:
        listing = fetch_url("https://mirrors.edge.kernel.org/pub/linux/docs/man-pages/", timeout=60).decode()
        tarballs = re.findall(r'man-pages-\d+\.\d+(?:\.\d+)?\.tar\.xz', listing)
        tarballs = sorted(set(tarballs), key=lambda s: [int(x) for x in re.findall(r'\d+', s)])
        latest = tarballs[-1]
        print(f"  man-pages tarball: {latest}")
        blob = fetch_url(f"https://mirrors.edge.kernel.org/pub/linux/docs/man-pages/{latest}", timeout=180)
        with tempfile.NamedTemporaryFile(suffix=".tar.xz") as tf:
            tf.write(blob); tf.flush()
            got = 0
            with tarfile.open(tf.name, "r:xz") as tar:
                members = [m for m in tar.getmembers()
                           if m.isfile() and m.name.endswith((".2", ".3", ".5", ".7", ".8", ".9"))
                           and m.size < 100_000]
                random.Random(3).shuffle(members)
                for m in members[:600]:
                    f = tar.extractfile(m)
                    if not f: continue
                    text = f.read().decode("utf-8", errors="ignore")
                    if len(text) >= MIN_CHARS:
                        docs.append(text)
                        got += 1
            print(f"  man pages: {got}")
    except Exception as ex:
        print(f"  [skip] man pages: {ex}")

    # 2) kernel docs — torvalds/linux Documentation/*.rst via git trees API + raw
    try:
        tree = json.loads(fetch_url(
            "https://api.github.com/repos/torvalds/linux/git/trees/master?recursive=1",
            timeout=180))
        paths = [t["path"] for t in tree.get("tree", [])
                 if t["path"].startswith("Documentation/")
                 and t["path"].endswith(".rst") and t.get("size", 0) < 80_000]
        print(f"  kernel doc .rst candidates: {len(paths)}")
        random.Random(5).shuffle(paths)
        got = 0
        for p in paths[:400]:
            try:
                text = fetch_url(f"https://raw.githubusercontent.com/torvalds/linux/master/{p}",
                                 timeout=30).decode("utf-8", errors="ignore")
                if len(text) >= MIN_CHARS:
                    docs.append(f"# {p}\n{text}")
                    got += 1
            except Exception:
                continue
        print(f"  kernel docs: {got}")
    except Exception as ex:
        print(f"  [skip] kernel docs: {ex}")

    # 3) RFCs NOT in training (corpus max id observed 9196; fetch >9196 + gap sample)
    try:
        rfcs_in = set()
        with open("data/raw/tokenizer/systems/systems_docs.jsonl", encoding="utf-8") as f:
            for line in f:
                m = re.search(r"Request for Comments:\s*(\d+)", json.loads(line)["text"])
                if m: rfcs_in.add(int(m.group(1)))
        candidates = [n for n in range(9197, 9900) if n not in rfcs_in]
        random.Random(13).shuffle(candidates)
        got = 0
        for n in candidates[:450]:
            try:
                text = fetch_url(f"https://www.rfc-editor.org/rfc/rfc{n}.txt", timeout=30).decode("utf-8", errors="ignore")
                if len(text) >= MIN_CHARS:
                    docs.append(text)
                    got += 1
            except Exception:
                continue
        print(f"  unseen RFCs (>9196): {got}")
    except Exception as ex:
        print(f"  [skip] rfc: {ex}")

    random.Random(17).shuffle(docs)
    return write_jsonl(OUT / "systems" / "external_systems.jsonl", docs)


if __name__ == "__main__":
    random.seed(0)
    n1 = fetch_code()
    n2 = fetch_cyber()
    n3 = fetch_systems()
    print(f"\nTOTAL external docs: code={n1} cyber={n2} systems={n3}")
