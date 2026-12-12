from io import BytesIO
import json
import unittest
from unittest.mock import patch

from grounded_kg.db import connect, upsert_concept
from grounded_kg.embed import (
    NullEmbedder,
    OllamaEmbedder,
    OpenAICompatibleEmbedder,
    cosine,
    hybrid_match_concepts,
)


class EmbeddingTests(unittest.TestCase):
    def test_cosine(self):
        self.assertAlmostEqual(cosine([1, 1], [1, 0]), 2 ** -0.5)
        self.assertEqual(cosine([1, 0], [-1, 0]), -1.0)
        self.assertEqual(cosine([0], [4]), 0.0)
        self.assertEqual(cosine([1, 1], [1]), 0.0)
        self.assertAlmostEqual(cosine([1e308, 1e308], [1e308, 1e308]), 1.0)
        self.assertEqual(cosine([float("nan")], [1]), 0.0)
        self.assertIsNone(NullEmbedder().embed("text"))

    @patch("grounded_kg.embed.urlopen")
    def test_http_contracts(self, urlopen):
        urlopen.side_effect = [
            BytesIO(b'{"data": [{"embedding": [1, 2]}]}'),
            BytesIO(b'{"embedding": [3, 4]}'),
        ]
        provider = OpenAICompatibleEmbedder("https://example.org/v1/", "embed")
        self.assertEqual(provider.embed("text"), [1, 2])
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.org/v1/embeddings")
        self.assertEqual(json.loads(request.data), {"model": "embed", "input": "text"})
        self.assertEqual(OllamaEmbedder().embed("text"), [3, 4])
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/embeddings")
        self.assertEqual(json.loads(request.data), {"model": "nomic-embed-text", "prompt": "text"})


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.conn = connect(":memory:")
        self.addCleanup(self.conn.close)
        records = [
            ("a", "Archive", "Archive", "Archive", [-1, 0]),
            ("b", "Archive", "Storage", "Retention", [0, 1]),
            ("c", "Store", "Catalog", "Look up records", [1, 0]),
            ("d", "Archive", "Unrelated", "Long unrelated document with irrelevant text", []),
        ]
        for concept_id, title, core_idea, body, vector in records:
            upsert_concept(
                self.conn, concept_id, title=title, core_idea=core_idea, body=body,
                body_hash="", embedding=vector,
            )
        self.conn.execute(
            "UPDATE concepts SET embedding_json = ? WHERE concept_id = ?", ("malformed", "d")
        )

    def test_bm25_only_with_quoted_input(self):
        rows = hybrid_match_concepts(self.conn, 'archive "')  # malformed as raw FTS syntax
        self.assertEqual([row["concept_id"] for row in rows], ["a", "b", "d"])
        self.assertEqual([row["score"] for row in rows], [1.0, 0.8, 2 / 3])
        self.assertTrue(all(row["cosine_score"] is None for row in rows))
        self.assertEqual(hybrid_match_concepts(self.conn, "archive", embed_fn=lambda _: [1]), rows)
        self.assertEqual(hybrid_match_concepts(self.conn, "!!!"), [])

    def test_hybrid_uses_all_candidates_and_clamps_negative_similarity(self):
        rows = hybrid_match_concepts(self.conn, "archive", embed_fn=lambda _: [1.0, 0.0], top_k=2)
        self.assertEqual([row["concept_id"] for row in rows], ["c", "a"])
        self.assertAlmostEqual(rows[0]["score"], 0.72)
        self.assertAlmostEqual(rows[1]["score"], 0.28)
        self.assertEqual(rows[1]["cosine_score"], -1.0)
        self.assertEqual(rows[0]["body"], "Look up records")


if __name__ == "__main__":
    unittest.main()
