import json
import tempfile
import unittest
from pathlib import Path
from rag import Chunk, HashEmbedder, MemoryStore, Retriever, load_chunks, extractive_answer, evaluate

ROOT = Path(__file__).resolve().parents[1]


class RagTests(unittest.TestCase):
    def setUp(self):
        self.chunks = load_chunks(ROOT / "data" / "corpus.json")
        self.embedder = HashEmbedder(self.chunks)
        self.r = Retriever(self.chunks, self.embedder, "memory")

    def test_hash_deterministic_and_normalized(self):
        output = self.embedder.encode(["diarisation de la parole"])[0]
        self.assertEqual(len(output), 768)
        self.assertEqual(output, self.embedder.encode(["diarisation de la parole"])[0])
        self.assertAlmostEqual(sum(x*x for x in output), 1.0)

    def test_chunk_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "corpus.json"
            p.write_text(json.dumps([{"id":"test","title":"Demo","text":"a b c d e f g h"}]))
            chunks = load_chunks(p, size=4, overlap=1)
            self.assertEqual([x.text for x in chunks], ["a b c d", "d e f g", "g h"])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            load_chunks(ROOT / "data" / "corpus.json", size=5, overlap=5)

    def test_empty_question(self):
        self.assertEqual(self.r.retrieve("   "), [])

    def test_out_of_corpus(self):
        self.assertEqual(self.r.retrieve("Triton Neptune satellite"), [])
        self.assertIn("pas suffisamment", extractive_answer([]))

    def test_citations_and_relevance(self):
        hits = self.r.retrieve("Combien de dimensions possède le modèle SPECTER ?")
        self.assertTrue(hits[0].chunk.id.startswith("embedding-"))
        self.assertIn("[" + hits[0].chunk.id + "]", extractive_answer(hits))
        self.assertIn("768", extractive_answer(hits))

    def test_evaluation(self):
        passed, total, results = evaluate(self.r)
        self.assertEqual(passed, total, results)

    def test_topk(self):
        self.assertEqual(len(self.r.retrieve("graphe RDF", k=1)), 1)


if __name__ == "__main__":
    unittest.main()
