from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, mock

from grounded_kg import db, load_fixture_items, runner, vault
from grounded_kg.adapters import AdapterRequestError


DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo_abstracts.json"


class RunnerRegressions(TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.database = self.root / "state.sqlite"
        self.vault = self.root / "vault"
        self.fixture = self.root / "fixture.json"
        self.export = self.root / "findings.json"
        self.items, self.decisions = load_fixture_items(DEMO)
        self.item = self.items[0]
        self.decision, = self.decisions[self.item.source_uid]
        self.note = self.vault / "Concepts" / f"{self.decision['concept_id']}.md"

    def write_fixture(self, items, decisions=None):
        self.fixture.write_text(json.dumps({
            "items": [asdict(item) for item in items],
            "decisions": self.decisions if decisions is None else decisions,
        }), encoding="utf-8")

    def invoke(self, command, *options, expected_status=0):
        args = [command, "--db-path", str(self.database), *options]
        if command == "run":
            args += ["--vault-dir", str(self.vault), "--export-claims", str(self.export)]
        with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
            status = runner.main(args)
        self.assertEqual(status, expected_status, stderr.getvalue())
        return json.loads(stdout.getvalue()) if stdout.getvalue() else None, stderr.getvalue()

    def test_concurrent_source_claim_prevents_a_second_judgment(self):
        announced = Event()
        second_connected = Event()
        second_attempt = Event()
        allow_judge = Event()

        def first_judge(item, candidates):
            announced.set()
            self.assertTrue(allow_judge.wait(5))
            return [self.decision]

        competing_decision = dict(self.decision, concept_id="competing-concept")
        other_judge = mock.Mock(return_value=[competing_decision])

        def process(judge, *, competing=False):
            with closing(db.connect(self.database)) as conn:
                if competing:
                    second_connected.set()
                    self.assertTrue(announced.wait(5))
                    second_attempt.set()
                return runner._process_source(
                    self.vault, conn, self.item, SimpleNamespace(judge=judge), None, judge_name="fixture",
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            # Open the second connection before the first holds the write transaction.
            second = pool.submit(process, other_judge, competing=True)
            self.assertTrue(second_connected.wait(5))
            first = pool.submit(process, first_judge)
            try:
                self.assertTrue(second_attempt.wait(5))
            finally:
                allow_judge.set()
            results = [first.result(timeout=5), second.result(timeout=5)]
        self.assertEqual(sum((stats or {}).get("concepts_created", 0) for stats, _ in results), 1)
        self.assertEqual([error for _, error in results], ["", ""])
        other_judge.assert_not_called()
        self.assertEqual(list(self.note.parent.glob("*.md")), [self.note])
        with closing(db.connect(self.database)) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM contributions").fetchone()[0], 1)

    def test_in_progress_source_is_not_reclaimed(self):
        judge = mock.Mock()
        with closing(db.connect(self.database)) as conn:
            conn.execute(
                """INSERT INTO sources (source_uid, source_version, source_kind, title, status, processed_at)
                   VALUES (?, ?, ?, ?, 'in_progress', '2026-01-01')""",
                (self.item.source_uid, self.item.source_version, self.item.source_kind, self.item.title),
            )
            result = runner._process_source(self.vault, conn, self.item, judge, None, judge_name="fixture")
            self.assertEqual(result, (None, ""))
            self.assertEqual(conn.execute("SELECT status FROM sources").fetchone()[0], "in_progress")
        judge.judge.assert_not_called()

    def test_retry_resumes_audited_decisions_after_interruption_during_application(self):
        self.write_fixture([self.item])
        write_note = vault._write_note

        def interrupt(path, body, *, previous):
            write_note(path, body, previous=previous)
            raise KeyboardInterrupt()

        with mock.patch.object(vault, "_write_note", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.invoke("run", "--fixture", str(self.fixture))
        before_retry = self.note.read_bytes()
        with closing(db.connect(self.database)) as conn:
            status, decisions = conn.execute("SELECT status, decisions_json FROM sources").fetchone()
            self.assertEqual(status, "audited")
            self.assertEqual(json.loads(decisions)[0]["audit_status"], "verified")
            self.assertEqual(conn.execute("SELECT count(*) FROM contributions").fetchone()[0], 0)

        incoming = replace(self.item, url="https://example.org/changed-after-audit")
        self.write_fixture([incoming], {self.item.source_uid: []})
        with mock.patch.object(runner.DeterministicFixtureJudge, "judge") as judge:
            result, _ = self.invoke("run", "--fixture", str(self.fixture))
        judge.assert_not_called()
        self.assertEqual(result["concepts_created"], 1)
        self.assertEqual(self.note.read_bytes(), before_retry)
        finding, = json.loads(self.export.read_text())
        self.assertEqual(finding["source_url"], self.item.url)
        self.assertEqual(finding["vault_outcome"], "applied")

    def test_new_pmid_version_is_processed_and_keeps_separate_receipts_and_provenance(self):
        self.write_fixture([self.item])
        self.invoke("run", "--fixture", str(self.fixture))
        revised = replace(self.item, source_version="2", url="https://example.org/version-two")
        stale = replace(self.item, url="https://example.org/unaudited-replay")
        merge = dict(self.decision, action="merge_evidence", target_concept_id=self.decision["concept_id"])
        self.write_fixture([stale, revised, revised], {self.item.source_uid: [merge]})

        result, _ = self.invoke("run", "--fixture", str(self.fixture), "--max-items", "1")
        self.assertEqual(result["sources_processed"], 1)
        self.assertEqual(result["concepts_merged"], 1)
        self.assertEqual(result["sources_already_processed"], 1)
        with closing(db.connect(self.database)) as conn:
            versions = conn.execute("SELECT source_version FROM contributions ORDER BY source_version")
            self.assertEqual([row[0] for row in versions], ["1", "2"])
        findings = json.loads(self.export.read_text())
        self.assertEqual([(row["source_version"], row["source_url"]) for row in findings], [
            ("1", self.item.url), ("2", revised.url),
        ])
        self.assertEqual(self.note.read_text().count(self.decision["evidence_quote"]), 2)

    def test_failed_application_is_persisted_and_exported_for_review(self):
        self.note.parent.mkdir(parents=True)
        original = "# Existing concept\n"
        self.note.write_text(original, encoding="utf-8")
        self.write_fixture([self.item])
        result, _ = self.invoke("run", "--fixture", str(self.fixture))
        self.assertEqual(result["needs_review"], 1)
        self.assertEqual(self.note.read_text(), original)
        with closing(db.connect(self.database)) as conn:
            decision, = json.loads(conn.execute("SELECT decisions_json FROM sources").fetchone()[0])
            self.assertEqual(decision["audit_status"], "verified")
            self.assertEqual(decision["vault_outcome"], "needs_review")
            self.assertTrue(decision["vault_reason"])
        finding, = json.loads(self.export.read_text())
        self.assertEqual(finding["audit_status"], "needs_review")
        self.assertTrue(finding["grounding_passed"])
        self.assertEqual(finding["vault_reason"], decision["vault_reason"])

    def test_bounded_fixture_queue_skips_processed_versions_and_duplicates(self):
        self.write_fixture([self.item, self.item, self.items[1], self.items[1]])
        options = ("--fixture", str(self.fixture), "--max-items", "1")
        self.invoke("run", *options)
        queue, _ = self.invoke("preview-queue", *options)
        self.assertEqual([row["source_uid"] for row in queue["items"]], [self.items[1].source_uid])
        result, _ = self.invoke("run", *options)
        self.assertEqual(result["sources_processed"], 1)
        queue, _ = self.invoke("preview-queue", *options)
        self.assertEqual(queue["queued"], 0)

    def test_bounded_live_queue_fetches_past_the_processed_prefix(self):
        self.write_fixture([self.item])
        self.invoke("run", "--fixture", str(self.fixture))

        def fetch(query, *, max_items):
            return self.items[:max_items]

        with mock.patch.object(runner.PubMedAdapter, "fetch", side_effect=fetch) as adapter:
            queue, _ = self.invoke("preview-queue", "--live-query", "sleep", "--sources", "pubmed",
                                   "--max-items", "1")
        self.assertEqual([row["source_uid"] for row in queue["items"]], [self.items[1].source_uid])
        self.assertEqual([call.kwargs["max_items"] for call in adapter.call_args_list], [1, 2])

    def test_exhausted_adapter_request_has_a_controlled_cli_error(self):
        with mock.patch.object(runner.PubMedAdapter, "fetch", side_effect=AdapterRequestError("Request failed")):
            result, stderr = self.invoke("run", "--query", "sleep", "--sources", "pubmed", expected_status=1)
        self.assertIsNone(result)
        self.assertEqual(stderr, "grounded-kg: Request failed\n")

    def test_cli_failure_never_records_the_command_or_child_output(self):
        self.write_fixture([self.item])
        command = ["example-judge", "--sample-flag", "sample-argument"]
        for failure, diagnostic in (
            (subprocess.CalledProcessError(7, command, stderr="child diagnostic"), "status 7"),
            (subprocess.TimeoutExpired(command, 60, stderr="child diagnostic"), "after 60 seconds"),
            (FileNotFoundError(2, "child diagnostic", command[0]), "OS error 2"),
        ):
            with self.subTest(diagnostic=diagnostic), mock.patch(
                "grounded_kg.judge.subprocess.run", side_effect=failure,
            ):
                result, stderr = self.invoke("run", "--fixture", str(self.fixture), "--judge", "cli",
                                             "--judge-command", " ".join(command), expected_status=1)
                self.assertEqual(result["errors"], 1)
                with closing(db.connect(self.database)) as conn:
                    status, detail = conn.execute("SELECT status, error_detail FROM sources").fetchone()
                self.assertEqual(status, "error")
                for message in (stderr, detail):
                    self.assertIn(diagnostic, message)
                    for value in (*command, "child diagnostic"):
                        self.assertNotIn(value, message)


class SchemaMigrationRegression(TestCase):
    def test_legacy_sources_receipts_and_unlabelled_vectors_survive_migration(self):
        with TemporaryDirectory() as workspace:
            database = Path(workspace) / "legacy.sqlite"
            with closing(sqlite3.connect(database)) as legacy:
                legacy.executescript("""
                    CREATE TABLE sources (
                        source_uid TEXT PRIMARY KEY, source_kind TEXT NOT NULL,
                        source_version TEXT NOT NULL DEFAULT '1', license TEXT NOT NULL DEFAULT '',
                        title TEXT NOT NULL, journal_or_server TEXT NOT NULL DEFAULT '',
                        authors_json TEXT NOT NULL DEFAULT '[]', published_at TEXT NOT NULL DEFAULT '',
                        url TEXT NOT NULL DEFAULT '', status TEXT NOT NULL,
                        decisions_json TEXT NOT NULL DEFAULT '[]', error_detail TEXT NOT NULL DEFAULT '',
                        processed_at TEXT NOT NULL
                    );
                    CREATE TABLE contributions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, concept_id TEXT NOT NULL,
                        source_uid TEXT NOT NULL, claim_summary TEXT NOT NULL, evidence_quote TEXT NOT NULL,
                        limits_text TEXT NOT NULL, citation TEXT NOT NULL, decision_value REAL NOT NULL,
                        created_at TEXT NOT NULL, UNIQUE(concept_id, source_uid, claim_summary)
                    );
                    CREATE TABLE concepts (
                        concept_id TEXT PRIMARY KEY, title TEXT NOT NULL, core_idea TEXT NOT NULL,
                        body TEXT NOT NULL, body_hash TEXT NOT NULL, embedding_json TEXT NOT NULL DEFAULT '[]',
                        topics_json TEXT NOT NULL DEFAULT '[]', updated_at TEXT NOT NULL
                    );
                    INSERT INTO sources (source_uid, source_kind, source_version, title, status, processed_at)
                    VALUES ('pmid:1', 'pubmed', '2', 'Paper', 'ok', '2026-01-01');
                    INSERT INTO contributions
                    VALUES (3, 'concept', 'pmid:1', 'Claim', 'Quote', 'Limits', 'Citation', 8, '2026-01-01');
                    INSERT INTO concepts VALUES ('concept', 'Title', 'Idea', 'Body', 'hash', '[1, 0]', '[]', '2026-01-01');
                """)
            for _ in range(2):
                with closing(db.connect(database)) as conn:
                    self.assertEqual(db.load_processed_source_keys(conn), {("pmid:1", "2")})
                    self.assertEqual(tuple(conn.execute("SELECT id, source_version FROM contributions").fetchone()),
                                     (3, "2"))
                    self.assertEqual(tuple(conn.execute("SELECT embedding_json, embedding_identity FROM concepts")
                                               .fetchone()), ("[1, 0]", None))
