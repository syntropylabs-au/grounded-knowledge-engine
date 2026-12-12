import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from grounded_kg import vault
from grounded_kg.db import connect, load_processed_source_uids, upsert_concept


class VaultIdempotencyTests(TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.vault = self.root / "vault"
        self.db_path = self.root / "vault.sqlite"
        self.conn = connect(self.db_path)
        self.addCleanup(self.conn.close)
        self.item = SimpleNamespace(source_uid="pmid:12345", url="https://pubmed.ncbi.nlm.nih.gov/12345/")
        self.decision = {
            "action": "create_concept",
            "audit_status": "verified",
            "grounding_passed": True,
            "concept_id": "salt-tolerance",
            "title": "Salt tolerance",
            "core_idea": "Plants respond differently to salinity.",
            "topics": ["Plant physiology"],
            "claim_summary": "A variety tolerated higher salinity.",
            "evidence_quote": "The treated variety grew in more saline soil.",
            "limits": "The experiment examined a single variety.",
            "decision_value": 0.8,
        }
        self.note = self.vault / "Concepts" / "salt-tolerance.md"

    def apply(self, decision=None, **kwargs):
        return vault.apply_decisions_to_vault(
            self.vault, self.conn, self.item, [decision or self.decision], **kwargs,
        )

    def test_create_and_merge_replays_leave_markdown_unchanged(self):
        self.assertEqual(self.apply()["concepts_created"], 1)
        original = self.note.read_bytes()
        original_mtime = self.note.stat().st_mtime_ns
        with mock.patch.object(vault, "_render_update", side_effect=AssertionError("rendered replay")):
            self.assertEqual(self.apply()["skipped_redundant"], 1)
        self.assertEqual(self.note.read_bytes(), original)
        self.assertEqual(self.note.stat().st_mtime_ns, original_mtime)

        with self.note.open("a", encoding="utf-8") as note_file:
            note_file.write("\n## User notes\n\nKeep this note.\n")
        merge = dict(self.decision, action="merge_evidence", target_concept_id="salt-tolerance",
                     claim_summary="The trial measured growth.")
        self.assertEqual(self.apply(merge)["concepts_merged"], 1)
        merged = self.note.read_text()
        self.assertIn("## User notes\n\nKeep this note.", merged)
        self.assertIn("[PMID 12345](https://pubmed.ncbi.nlm.nih.gov/12345/)", merged)
        self.assertIn(f"**Limits:** {self.decision['limits']}", merged)
        self.assertEqual(self.apply(merge)["skipped_redundant"], 1)
        self.assertEqual(self.note.read_text(), merged)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM contributions").fetchone()[0], 2)

    def test_markdown_written_before_rollback_is_recovered_without_duplication(self):
        original_write = vault._write_note

        def interrupted_write(path, body, *, previous):
            original_write(path, body, previous=previous)
            raise OSError("write succeeded before the transaction failed")

        with mock.patch.object(vault, "_write_note", side_effect=interrupted_write):
            with self.assertRaises(OSError):
                self.apply()
        self.assertEqual(self.conn.execute("SELECT count(*) FROM concepts").fetchone()[0], 0)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM contributions").fetchone()[0], 0)
        interrupted_body = self.note.read_bytes()
        with mock.patch.object(vault, "_write_note", side_effect=AssertionError("rewrote note")):
            self.assertEqual(self.apply()["concepts_created"], 1)
        self.assertEqual(self.note.read_bytes(), interrupted_body)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM concepts_fts").fetchone()[0], 1)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM contributions").fetchone()[0], 1)

    def test_concurrent_replay_records_one_contribution(self):
        def apply_from_another_connection():
            conn = connect(self.db_path)
            try:
                return vault.apply_decisions_to_vault(self.vault, conn, self.item, [self.decision])
            finally:
                conn.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: apply_from_another_connection(), range(2)))
        self.assertEqual(sum(result["concepts_created"] for result in results), 1)
        self.assertEqual(sum(result["skipped_redundant"] for result in results), 1)
        self.assertEqual(self.note.read_text().count(self.decision["evidence_quote"]), 1)

    def test_unsafe_paths_and_audit_dispositions_have_no_side_effect(self):
        outside = self.root / "outside.md"
        outside.write_text("original")
        invalid = dict(self.decision, concept_id="../../outside")
        self.assertEqual(self.apply(invalid)["needs_review"], 1)
        self.assertFalse(self.vault.exists())
        self.note.parent.mkdir(parents=True)
        self.note.symlink_to(outside)
        self.assertEqual(self.apply()["needs_review"], 1)
        self.assertEqual(self.apply(dict(self.decision, audit_status="quarantined"))["quarantined"], 1)
        self.assertEqual(self.apply(dict(self.decision, audit_status="needs_review"))["needs_review"], 1)
        self.assertEqual(outside.read_text(), "original")
        self.assertEqual(self.conn.execute("SELECT count(*) FROM contributions").fetchone()[0], 0)

    def test_existing_notes_preserve_embeddings_and_reindex_edits(self):
        self.apply(embed_fn=lambda _: None)
        embed = mock.Mock(return_value=[1.0, 2.0])
        backfill = vault.index_existing_vault(self.vault, self.conn, embed_fn=embed)
        self.assertEqual(backfill, {"concepts_scanned": 1, "concepts_indexed": 1, "embeddings_generated": 1})
        unchanged = vault.index_existing_vault(self.vault, self.conn, embed_fn=embed)
        self.assertEqual(unchanged["concepts_indexed"], 0)
        self.assertEqual(embed.call_count, 1)
        original = self.note.read_text()
        self.note.write_text(original.replace("Plants respond differently to salinity.", "New observations."))
        vault.index_existing_vault(self.vault, self.conn, embed_fn=embed)
        self.assertEqual(embed.call_count, 2)
        concept = self.conn.execute("SELECT * FROM concepts").fetchone()
        self.assertEqual(concept["core_idea"], "New observations.")
        self.assertEqual(concept["body_hash"], vault.compute_body_hash(self.note.read_text()))
        self.assertEqual(concept["embedding_json"], "[1.0, 2.0]")
        self.assertEqual(self.conn.execute("SELECT count(*) FROM concepts_fts").fetchone()[0], 1)

    def test_existing_frontmatter_id_keeps_original_filename(self):
        self.note.parent.mkdir(parents=True)
        legacy_note = self.note.with_name("Original note title.md")
        legacy_note.write_text(
            "---\nconcept_id: salt-tolerance\ntitle: Original title\ntopics:\n  - Botany\n---\n\n"
            "## Core Idea\n\nPrevious analysis.\n\n"
            "## Evidence & Perspectives\n\nExisting evidence.  \n\n## User notes\n\nKeep this.\n",
        )
        self.assertEqual(vault.index_existing_vault(self.vault, self.conn)["concepts_indexed"], 1)
        merge = dict(self.decision, action="merge_evidence", target_concept_id="salt-tolerance")
        self.assertEqual(self.apply(merge)["concepts_merged"], 1)
        self.assertFalse(self.note.exists())
        self.assertIn("Existing evidence.  \n", legacy_note.read_text())
        self.assertIn("## User notes\n\nKeep this.", legacy_note.read_text())
        vault.rebuild_indexes(self.vault, self.conn)
        self.assertIn("Concepts/Original%20note%20title.md", (self.vault / "Knowledge.md").read_text())
        self.assertIn("../Concepts/Original%20note%20title.md", (self.vault / "Topics/botany.md").read_text())

    def test_sqlite_concept_and_search_index_rollback_together(self):
        self.conn.execute("DROP TABLE concepts_fts")
        with self.assertRaises(sqlite3.OperationalError):
            upsert_concept(self.conn, "atomic", title="A", core_idea="B", body="C", body_hash="D")
        self.assertEqual(self.conn.execute("SELECT count(*) FROM concepts").fetchone()[0], 0)

    def test_only_terminal_source_statuses_mark_sources_processed(self):
        statuses = ("ok", "skipped_empty", "skipped_screen", "quarantined", "needs_review", "error")
        self.conn.executemany(
            """INSERT INTO sources(source_uid, source_kind, title, status, processed_at)
               VALUES (?, 'pubmed', 'Paper', ?, '2026-01-01')""",
            [(status, status) for status in statuses],
        )
        self.assertEqual(load_processed_source_uids(self.conn), set(statuses[:3]))

    def test_index_links_connect_only_contributing_authors_to_concepts(self):
        self.apply()
        self.conn.executemany(
            """INSERT INTO sources(source_uid, source_kind, title, status, processed_at, authors_json)
               VALUES (?, 'pubmed', 'Paper', 'ok', '2026-01-01', ?)""",
            [(self.item.source_uid, '["First Author"]'), ("pmid:67890", '["Other Author"]')],
        )
        manual_topic = self.vault / "Topics/plant-physiology.md"
        manual_topic.parent.mkdir()
        manual_topic.write_text("My notes on plant physiology.\n")
        stats = vault.rebuild_indexes(self.vault, self.conn, run_summary={"concepts_created": 1})
        self.assertEqual(stats, {"concepts": 1, "authors": 1, "topics": 1, "contributions": 1})
        self.assertIn("Concepts/salt-tolerance.md", (self.vault / "Knowledge.md").read_text())
        self.assertIn("../Concepts/salt-tolerance.md", (self.vault / "Authors/first-author.md").read_text())
        self.assertFalse((self.vault / "Authors/other-author.md").exists())
        generated_topic, = manual_topic.parent.glob("plant-physiology-*.md")
        self.assertIn("../Concepts/salt-tolerance.md", generated_topic.read_text())
        self.assertEqual(manual_topic.read_text(), "My notes on plant physiology.\n")
        self.assertIn(self.decision["claim_summary"], (self.vault / "Changes.md").read_text())
