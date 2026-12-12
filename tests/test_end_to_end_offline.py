from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from grounded_kg import load_fixture_items
from grounded_kg.runner import main

FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "demo_abstracts.json"


class OfflineEndToEndTest(unittest.TestCase):
    def setUp(self):
        self.workspace = TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)
        self.vault = self.root / "vault"
        self.db_path = self.root / "state.sqlite"
        self.claims = self.root / "claims.json"
        self.run_args = [
            "--fixture", str(FIXTURE), "--vault-dir", str(self.vault),
            "--db-path", str(self.db_path), "--export-claims", str(self.claims),
        ]

    def invoke(self, *args):
        result = subprocess.run(
            [sys.executable, "-m", "grounded_kg.runner", *args],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return json.loads(result.stdout)

    def test_demo_audit_indexes_and_replay(self):
        queue_options = ("--fixture", str(FIXTURE), "--db-path", str(self.db_path))
        self.assertEqual(self.invoke("preview-queue", *queue_options)["queued"], 6)

        first = self.invoke("run", *self.run_args, "--judge", "fixture")
        self.assertEqual(first["sources_processed"], 6)
        self.assertEqual(first["concepts_created"], 2)
        self.assertEqual(first["concepts_merged"], 2)
        self.assertEqual(first["quarantined"], 1)
        self.assertEqual(first["needs_review"], 1)
        self.assertEqual(first["errors"], 0)

        notes = {path.name: path.read_bytes() for path in (self.vault / "Concepts").glob("*.md")}
        self.assertEqual(set(notes), {"sleep-and-motor-memory.md", "sleep-spindle-timing.md"})
        self.assertIn(b"10.1101/2022.11.29.518200v1", notes["sleep-spindle-timing.md"])
        self.assertIn(b"10.1101/2022.11.29.518200v2", notes["sleep-spindle-timing.md"])
        for body in notes.values():
            self.assertEqual(body.count(b"**Evidence:**"), 2)
            self.assertEqual(body.count(b"Limits:"), 2)
        for index in ("Knowledge.md", "Changes.md"):
            self.assertTrue((self.vault / index).is_file())
        for directory in ("Authors", "Topics"):
            self.assertTrue(list((self.vault / directory).glob("*.md")))
        self.assertIn("Sleep and motor memory", (self.vault / "Knowledge.md").read_text(encoding="utf-8"))

        claims_before = self.claims.read_bytes()
        findings = json.loads(claims_before)
        self.assertEqual(len(findings), 6)
        self.assertEqual(sum(finding["grounding_passed"] for finding in findings), 4)
        self.assertEqual(
            {finding["quarantine_reason"] for finding in findings if not finding["grounding_passed"]},
            {"ungrounded_quote", "missing_audit_verdict"},
        )

        with closing(sqlite3.connect(self.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM contributions").fetchone()[0], 4)
            self.assertEqual(conn.execute("SELECT count(*) FROM concepts_fts").fetchone()[0], 2)
            versions = conn.execute(
                "SELECT source_version FROM sources WHERE source_kind = 'biorxiv' ORDER BY source_version"
            ).fetchall()
            self.assertEqual(versions, [("1",), ("2",)])

        second = self.invoke("run", *self.run_args)
        self.assertEqual(second["sources_processed"], 0)
        self.assertEqual(second["sources_already_processed"], 6)
        self.assertEqual(second["concepts_created"], 0)
        self.assertEqual(second["concepts_merged"], 0)
        self.assertEqual(second["quarantined"], 0)
        self.assertEqual(second["needs_review"], 0)
        self.assertEqual(self.invoke("preview-queue", *queue_options)["queued"], 0)
        self.assertEqual(self.claims.read_bytes(), claims_before)
        self.assertEqual(
            {path.name: path.read_bytes() for path in (self.vault / "Concepts").glob("*.md")},
            notes,
        )
        with closing(sqlite3.connect(self.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM contributions").fetchone()[0], 4)
            runs = conn.execute(
                "SELECT concepts_created, concepts_merged, status FROM runs ORDER BY id"
            ).fetchall()
            self.assertEqual(runs, [(2, 2, "ok"), (0, 0, "ok")])

    def test_source_is_retried_after_backend_error(self):
        with (
            patch("grounded_kg.runner.HeuristicExtractiveJudge.judge", side_effect=TimeoutError("offline stub")),
            redirect_stdout(StringIO()) as stdout,
            redirect_stderr(StringIO()),
        ):
            self.assertEqual(main(["run", *self.run_args, "--max-items", "1", "--judge", "heuristic"]), 1)
        self.assertEqual(json.loads(stdout.getvalue())["errors"], 1)
        with closing(sqlite3.connect(self.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT status FROM sources").fetchone()[0], "error")
            self.assertEqual(conn.execute("SELECT count(*) FROM contributions").fetchone()[0], 0)
        retry = self.invoke("run", *self.run_args, "--max-items", "1")
        self.assertEqual((retry["sources_processed"], retry["concepts_created"], retry["errors"]), (1, 1, 0))
        with closing(sqlite3.connect(self.db_path)) as conn:
            self.assertEqual(conn.execute("SELECT status FROM sources").fetchone()[0], "ok")

    def test_fetch_produces_canonical_fixture(self):
        originals, _ = load_fixture_items(FIXTURE)
        fetched_path = self.root / "fetched.json"
        with (
            patch("grounded_kg.runner.PubMedAdapter.fetch", return_value=originals[:2]),
            patch("grounded_kg.runner.BioRxivAdapter.fetch", return_value=originals[2:4]),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(main([
                "fetch", "--query", "sleep", "--max-items", "3", "--out", str(fetched_path)
            ]), 0)
        items, decisions = load_fixture_items(fetched_path)
        self.assertEqual(items, [originals[0], originals[2], originals[1]])
        self.assertEqual(decisions, {})


if __name__ == "__main__":
    unittest.main()
