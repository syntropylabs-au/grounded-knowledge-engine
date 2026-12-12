import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from grounded_kg import vault
from grounded_kg.db import connect
from grounded_kg.embed import OllamaEmbedder, OpenAICompatibleEmbedder, embedding_identity


class VaultReviewTests(TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.conn = connect(self.root / "state.sqlite")
        self.addCleanup(self.conn.close)
        self.root = self.root / "vault"
        self.note = self.root / "Concepts" / "concept.md"
        self.item = SimpleNamespace(source_uid="pmid:123", source_version="1", url="")
        self.decision = {
            "action": "merge_evidence",
            "audit_status": "verified",
            "grounding_passed": True,
            "target_concept_id": "concept",
            "claim_summary": "The two approaches showed distinct results.",
            "evidence_quote": "The methods gave different values.",
            "limits": "The experiment used three samples.",
        }

    def write_note(self, body):
        self.note.parent.mkdir(parents=True, exist_ok=True)
        self.note.write_bytes(body.encode("utf-8"))

    def apply(self, decision=None, **kwargs):
        return vault.apply_decisions_to_vault(
            self.root, self.conn, self.item, [decision or self.decision], **kwargs,
        )

    def test_rebuild_preserves_unmarked_root_indexes_and_updates_marked_indexes(self):
        self.root.mkdir()
        knowledge = self.root / "Knowledge.md"
        changes = self.root / "Changes.md"
        knowledge.write_bytes(b"\xffmanually maintained\r\n")
        changes.write_text("# Manual changes\n")
        vault.rebuild_indexes(self.root, self.conn, run_summary={"sources_processed": 1})
        self.assertEqual(knowledge.read_bytes(), b"\xffmanually maintained\r\n")
        self.assertEqual(changes.read_text(), "# Manual changes\n")

        knowledge.unlink()
        changes.unlink()
        vault.rebuild_indexes(self.root, self.conn, run_summary={"sources_processed": 1})
        for path in (knowledge, changes):
            self.assertTrue(path.read_text().startswith("<!-- grounded-kg index -->\n"))
        self.write_note("# Existing concept\n")
        vault.index_existing_vault(self.root, self.conn)
        vault.rebuild_indexes(self.root, self.conn, run_summary={"sources_processed": 2})
        self.assertIn("Concepts/concept.md", knowledge.read_text())
        self.assertIn("Sources processed: 2", changes.read_text())

    def test_indexes_drop_deleted_or_renamed_concepts_and_keep_receipts(self):
        self.write_note("# Original concept\n")
        self.assertEqual(self.apply()["concepts_merged"], 1)
        renamed = self.note.with_name("new-name.md")
        self.note.rename(renamed)
        self.assertEqual(vault.index_existing_vault(self.root, self.conn)["concepts_indexed"], 1)
        for table in ("concepts", "concepts_fts"):
            self.assertEqual([row[0] for row in self.conn.execute(f"SELECT concept_id FROM {table}")],
                             ["new-name"])
        renamed.unlink()
        self.conn.execute(
            """CREATE TRIGGER fail_concept_delete BEFORE DELETE ON concepts
               BEGIN SELECT RAISE(ABORT, 'rollback deletion'); END"""
        )
        with self.assertRaises(sqlite3.IntegrityError):
            vault.index_existing_vault(self.root, self.conn)
        for table in ("concepts", "concepts_fts"):
            self.assertEqual(self.conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 1)
        self.conn.execute("DROP TRIGGER fail_concept_delete")
        vault.index_existing_vault(self.root, self.conn)
        for table in ("concepts", "concepts_fts"):
            self.assertEqual(self.conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
        self.assertEqual(self.conn.execute("SELECT concept_id FROM contributions").fetchone()[0],
                         "concept")

    def test_non_ascii_create_and_per_decision_reasons(self):
        outcomes = []
        self.assertEqual(self.apply(outcomes=outcomes)["needs_review"], 1)
        self.assertEqual(outcomes[0], {
            "vault_outcome": "needs_review", "vault_reason": "missing_merge_target",
        })
        create = dict(self.decision, action="create_concept", title="土壌科学", core_idea="Soil science.")
        self.assertEqual(self.apply(create, outcomes=outcomes)["concepts_created"], 1)
        self.assertEqual(self.apply(create, outcomes=outcomes)["skipped_redundant"], 1)
        self.assertEqual(self.apply(dict(create, title="栽培技術"), outcomes=outcomes)["concepts_created"], 1)
        notes = list(self.note.parent.glob("*.md"))
        self.assertEqual(len(notes), 2)
        for note in notes:
            self.assertRegex(note.stem, r"^[a-z0-9][a-z0-9-]+$")
        self.assertEqual(outcomes[1:3], [
            {"vault_outcome": "applied", "vault_reason": None},
            {"vault_outcome": "skipped_redundant", "vault_reason": "duplicate_contribution"},
        ])

    def test_multiline_fields_and_adjacent_yaml_are_preserved_without_optional_parser(self):
        source_lists = (
            'sources: [\r\n  "pmid:1", # inline comment\r\n  \'pmid:2, alternate\',\r\n]\r\n',
            "sources:\r\n- pmid:1\r\n- 'pmid:2, alternate'\r\n",
            "sources:\r\n  [pmid:1,\r\n   'pmid:2, alternate']\r\n",
        )
        for index, sources in enumerate(source_lists):
            with self.subTest(sources=sources), mock.patch.object(vault, "yaml", None):
                context = "details: |-\r\n  Leave these\r\n  lines as written.\r\n"
                self.write_note(
                    "---\r\n" + sources + "# Keep this comment\r\nupdated_at: >-\r\n"
                    "  previous timestamp\r\n  with continuation\r\n\r\n" + context
                    + "---\r\n\r\n# Original concept\r\n"
                )
                decision = dict(self.decision, claim_summary=f"{self.decision['claim_summary']} {index}")
                self.assertEqual(self.apply(decision)["concepts_merged"], 1)
                updated = self.note.read_bytes().decode("utf-8")
                self.assertIn("sources: [\"pmid:1\", \"pmid:2, alternate\", \"pmid:123\"]\r\n", updated)
                self.assertIn("# Keep this comment\r\nupdated_at:", updated)
                self.assertIn("\r\n\r\n" + context, updated)
                self.assertNotIn("previous timestamp", updated)
                self.assertNotIn("with continuation", updated)

    def test_unparseable_frontmatter_leaves_note_and_database_untouched(self):
        for body in (
            "---\nsources: [pmid:1,\n  pmid:2\n---\n\n# Note\n",
            "---\nsources: [pmid:1]\n",
            "---\nsources: &old [pmid:1]\nreferences: *old\n---\n\n# Note\n",
        ):
            with self.subTest(body=body):
                self.write_note(body)
                outcomes = []
                self.assertEqual(self.apply(outcomes=outcomes)["needs_review"], 1)
                self.assertEqual(outcomes[0]["vault_reason"], "invalid_frontmatter")
                self.assertEqual(self.note.read_bytes(), body.encode("utf-8"))
                self.assertEqual(self.conn.execute("SELECT count(*) FROM contributions").fetchone()[0], 0)

    def test_backtick_and_tilde_fence_headings_are_ignored(self):
        body = (
            "````md\n# Fake title\n```\n## Core Idea\nFake core\n````\n\n"
            "- ```md\n  ## Evidence & Perspectives\n  Fake evidence\n  ```\n\n"
            "# Real title\n\n## Core Idea\n\nReal core.\n\n## Evidence & Perspectives\n\n"
            "~~~markdown\n## Fake next section\n~~~\n\nExisting evidence.\n\n## Real next section\n\nUser notes.\n"
        )
        self.write_note(body)
        vault.index_existing_vault(self.root, self.conn)
        row = self.conn.execute("SELECT title, core_idea FROM concepts").fetchone()
        self.assertEqual(tuple(row), ("Real title", "Real core."))
        self.assertEqual(self.apply()["concepts_merged"], 1)
        updated = self.note.read_text()
        self.assertIn("~~~markdown\n## Fake next section\n~~~", updated)
        self.assertLess(updated.index("Existing evidence."), updated.index(self.decision["claim_summary"]))
        self.assertLess(updated.index(self.decision["claim_summary"]), updated.index("## Real next section"))

    def test_index_and_merge_generate_embeddings_for_current_provider_and_model(self):
        self.write_note("# Existing concept\n")
        ollama = OllamaEmbedder("model-a")
        changed_model = OllamaEmbedder("model-b")
        changed_provider = OpenAICompatibleEmbedder("https://example.test/v1", "model-b")

        def stored_vector():
            row = self.conn.execute("SELECT embedding_json, embedding_identity FROM concepts").fetchone()
            return json.loads(row["embedding_json"]), row["embedding_identity"]

        with mock.patch("grounded_kg.embed._post_json", return_value={"embedding": [1, 0]}) as embed:
            vault.index_existing_vault(self.root, self.conn, embed_fn=ollama.embed)
            vault.index_existing_vault(self.root, self.conn, embed_fn=ollama.embed)
            self.assertEqual(embed.call_count, 1)
            self.assertEqual(stored_vector(), ([1, 0], embedding_identity(ollama.embed)))
            embed.return_value = {"embedding": [0, 1]}
            vault.index_existing_vault(self.root, self.conn, embed_fn=changed_model.embed)
            self.assertEqual(embed.call_count, 2)
            self.assertEqual(stored_vector(), ([0, 1], embedding_identity(changed_model.embed)))
            embed.return_value = {"data": [{"embedding": [1, 1]}]}
            self.assertEqual(self.apply(embed_fn=changed_provider.embed)["concepts_merged"], 1)
            self.assertEqual(embed.call_count, 3)
            self.assertEqual(stored_vector(), ([1, 1], embedding_identity(changed_provider.embed)))
