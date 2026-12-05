from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from continuum.data.secdata import classify_github, stage_secdata


class SecdataStageTest(unittest.TestCase):
    def test_classify_github(self):
        self.assertEqual(classify_github("exploit.py"), "security_code")
        self.assertEqual(classify_github("rules.yaml"), "security_code")
        self.assertEqual(classify_github("Dockerfile"), "security_code")
        self.assertEqual(classify_github("README.md"), "security_docs")
        self.assertEqual(classify_github("notes.txt"), "security_docs")

    def test_filters_dedups_scrubs_and_splits(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            chunks = root / "chunks"
            chunks.mkdir()
            docs = [
                {"source": "nvd", "text": "CVE-2024-1234 vulnerability details. " + "a" * 300},
                {
                    "source": "github_deep",
                    "repo": "org/repo",
                    "file": "README.md",
                    "text": "# Security guide\n" + "\n".join(f"documentation line {i}" for i in range(20)),
                },
                {
                    "source": "github_deep",
                    "repo": "org/repo",
                    "file": "README.md",
                    "text": "# Security guide\n" + "\n".join(f"documentation line {i}" for i in range(20)),
                },
                {
                    "source": "github_deep",
                    "repo": "org/repo",
                    "file": "exploit.py",
                    "text": "\n".join(f"print('safe {i}')" for i in range(30)),
                },
                {
                    "source": "github_deep",
                    "repo": "org/other",
                    "file": "config.py",
                    "text": "api_key = 'AKIA" + "A" * 16 + "'\n" + "\n".join(f"print({i})" for i in range(30)),
                },
                {
                    "source": "github_deep",
                    "repo": "org/short",
                    "file": "short.md",
                    "text": "too short",
                },
                {
                    "source": "github_deep",
                    "repo": "org/dup",
                    "file": "other.md",
                    "text": "# Security guide\n" + "\n".join(f"documentation line {i}" for i in range(20)),
                },
            ]
            with open(chunks / "raw_docs_chunk_0.jsonl", "w", encoding="utf-8") as f:
                for doc in docs:
                    f.write(json.dumps(doc) + "\n")

            out = root / "raw"
            manifest = stage_secdata(
                chunks,
                out,
                max_github_chars=1_000_000,
                github_sample_rate=1.0,
                holdout_path=None,
                log_every=0,
            )

            self.assertEqual(manifest["processed_docs"], len(docs))
            self.assertEqual(manifest["categories"]["cyber"]["docs"], 1)
            self.assertEqual(manifest["categories"]["security_docs"]["docs"], 1)
            self.assertEqual(manifest["categories"]["security_code"]["docs"], 2)

            cyber = (out / "cyber" / "secdata_structured.jsonl").read_text()
            docs_out = (out / "security_docs" / "secdata_github_docs.jsonl").read_text()
            code = (out / "security_code" / "secdata_github_code.jsonl").read_text()
            self.assertIn("CVE-2024-1234", cyber)
            self.assertIn("Security guide", docs_out)
            self.assertNotIn("too short", docs_out)
            self.assertIn("[REDACTED AWS KEY]", code)
            self.assertNotIn("AKIA", code)

    def test_github_cap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            chunks = root / "chunks"
            chunks.mkdir()
            docs = [
                {
                    "source": "github_deep",
                    "repo": "org/repo",
                    "file": f"file{i}.py",
                    "text": "\n".join(f"print({i * 100 + j})" for j in range(30)),
                }
                for i in range(5)
            ]
            with open(chunks / "raw_docs_chunk_0.jsonl", "w", encoding="utf-8") as f:
                for doc in docs:
                    f.write(json.dumps(doc) + "\n")

            manifest = stage_secdata(
                chunks,
                root / "raw",
                max_github_chars=100,
                github_sample_rate=1.0,
                holdout_path=None,
                log_every=0,
            )
            self.assertEqual(manifest["written_docs"], 0)
            self.assertFalse((root / "raw" / "security_code" / "secdata_github_code.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
