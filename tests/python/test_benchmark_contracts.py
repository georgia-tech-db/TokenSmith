from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from python_engine import tokensmith_engine as engine
from tests.benchmarks import test_buzzdb_embeddings as benchmark
from tests.benchmarks import buzzdb_live_worker
from tests.benchmarks.test_buzzdb_grounding import (
    assert_all_case_chunks_exist, load_buzzdb_fixture, load_grounding_cases, normalize_text, validate_grounding_case,
)


class BenchmarkContractTests(unittest.TestCase):
    def test_cross_domain_cases_have_collection_scoped_real_evidence(self):
        from tests.benchmarks import cross_domain
        cases = cross_domain.load_cases()
        self.assertEqual(len(cases), 6)
        self.assertEqual(len({c["id"] for c in cases}), 6)
        chunks = {c["tokensmithChunkId"]: c for c in cross_domain.load_chunks()}
        assert_all_case_chunks_exist(cases, chunks)
        for case in cases:
            self.assertTrue(case["referenceAnswer"])
            self.assertTrue(case["evidenceGroups"])
            ids = list(dict.fromkeys(cid for g in case["evidenceGroups"] for cid in g["chunkIds"]))
            self.assertTrue(all(chunks[cid]["_collectionId"] == case["collectionId"] for cid in ids))
            context = normalize_text("\n".join(chunks[cid]["text"] for cid in ids))
            self.assertEqual(validate_grounding_case(case, [], ids, context), [], case["id"])
            self.assertTrue(validate_grounding_case(case, [], [], context), case["id"])
            for group in case["evidenceGroups"]:
                for phrase in group.get("requiredContext", []):
                    self.assertTrue(validate_grounding_case(case, [], ids, context.replace(normalize_text(phrase), "")))

    def test_live_worker_keeps_setup_progress_out_of_its_json_protocol(self):
        output = io.StringIO()
        errors = io.StringIO()
        bench = benchmark.BuzzDBEmbeddingBenchmarkTests
        with patch.object(bench, "setUpClass", side_effect=lambda: print("Embedding book progress")), \
                patch.object(bench, "bundle", {"metadata": {"fixture": "test"}}, create=True), \
                patch.object(bench, "retrieve_sources", return_value={"sources": []}), \
                patch.object(bench, "doClassCleanups") as cleanup, \
                patch("sys.stdin", io.StringIO('{"id":1,"command":"search","query":"Q","limit":7}\n')), \
                patch("sys.stderr", errors), redirect_stdout(output):
            buzzdb_live_worker.main()
        messages = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertTrue(messages[0]["ready"])
        self.assertEqual(messages[1], {"id": 1, "ok": True, "result": {"sources": []}})
        self.assertIn("Embedding book progress", errors.getvalue())
        cleanup.assert_called_once()

    def test_reasoning_cases_extend_real_retrieval_without_replacing_basic_cases(self):
        cases = load_grounding_cases()
        self.assertEqual(len(cases), 27)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        plain = [case for case in cases if case.get("category") == "plain_language"]
        self.assertEqual(len(plain), 6)
        for case in plain:
            self.assertNotIn("retrievalQuery", case)
            self.assertTrue(case["expectedChunkIds"] and case["requiredContext"])
        self.assertEqual(sum(bool(case.get("evidenceGroups")) for case in cases), 11)
        regressions = cases[-5:]
        self.assertEqual([case["category"] for case in regressions],
                         ["distractor", "distractor", "multiple_evidence", "code", "table"])
        self.assertEqual(sum(bool(case.get("retrievalQuery")) for case in cases), 2)
        chunks = {chunk["tokensmithChunkId"]: chunk for chunk in benchmark.all_chunks()}
        assert_all_case_chunks_exist(cases, chunks)
        for case in cases:
            self.assertTrue(case["question"])
            self.assertTrue(case["referenceAnswer"])
            if not case.get("evidenceGroups"):
                continue
            ids = list(dict.fromkeys(chunk_id for group in case["evidenceGroups"] for chunk_id in group["chunkIds"]))
            context = normalize_text("\n".join(chunks[chunk_id]["text"] for chunk_id in ids))
            self.assertEqual(validate_grounding_case(case, [], ids, context), [], case["id"])

    def test_plain_language_leaf_links_retrieve_the_reason_without_citing_generated_text(self):
        # Frozen gemma4:e4b output for three prose passages. The question omits
        # "range scan", and the book also discusses linking expression tree leaves.
        terms = {
            "ch09.026": (
                "The leaf nodes are the bottom level of the tree where the actual information is stored, "
                "and they are linked together in a sequence."
            ),
            "ch09.079": (
                "When we put the numbers 1, 2, and 3 into the main starting spot, that spot gets "
                "completely full."
            ),
            "ch09.101": (
                "Because the actual information is only kept at the bottom level of the B+ Tree, it can "
                "link all the bottom nodes together like a chain, which makes it super fast to find "
                "groups of records that are close to each other."
            ),
        }
        with tempfile.TemporaryDirectory() as root:
            load_buzzdb_fixture(root, search_terms=terms)
            sources = engine.search_library({
                "userDataPath": root, "query": "Why do we link the leaves of a B+ tree together?",
                "searchMode": "keyword", "limit": 4,
                "materials": [{"id": "1", "status": "ready", "isActive": True}],
            })["sources"]
        evidence = {source["tokensmithChunkId"]: source["context"] for source in sources}
        self.assertIn("ch09.101", evidence)
        self.assertIn("adjacent leaf and continue scanning", evidence["ch09.101"])
        for sentence in terms.values():
            self.assertNotIn(sentence, json.dumps(sources))

    def test_code_and_table_evidence_cannot_pass_on_ids_with_missing_text(self):
        chunks = {chunk["tokensmithChunkId"]: chunk["text"] for chunk in benchmark.all_chunks()}
        for case in load_grounding_cases():
            if case.get("category") not in ("code", "table"):
                continue
            groups = case["evidenceGroups"]
            ids = list(dict.fromkeys(cid for group in groups for cid in group["chunkIds"]))
            context = normalize_text("\n".join(chunks[cid] for cid in ids))
            self.assertEqual(validate_grounding_case(case, [], ids, context), [])
            ids_only = {**case, "evidenceGroups": [{"id": g["id"], "chunkIds": g["chunkIds"]} for g in groups]}
            for group in groups:
                for required in group["requiredContext"]:
                    with self.subTest(case=case["id"], removed=required):
                        # Remove every copy: another intact supporting passage should legitimately pass.
                        damaged = context.replace(normalize_text(required), "")
                        self.assertEqual(validate_grounding_case(ids_only, [], ids, damaged), [])
                        self.assertTrue(validate_grounding_case(case, [], ids, damaged))
            for group in groups:
                for cid in group["chunkIds"]:
                    for required in group["requiredContext"]:
                        self.assertIn(normalize_text(required), normalize_text(chunks[cid]), cid)

    def test_evidence_groups_require_each_prerequisite_and_preserved_text(self):
        case = {"evidenceGroups": [
            {"id": "initializer", "chunkIds": ["a", "alternative-a"], "requiredContext": ["Field(0)"]},
            {"id": "update", "chunkIds": ["b"], "requiredContext": ["std::max"]},
        ]}
        full = normalize_text("Field(0) std::max")
        self.assertEqual(validate_grounding_case(case, [], ["alternative-a", "b"], full), [])
        self.assertTrue(any("update" in failure for failure in validate_grounding_case(case, [], ["a"], full)))
        failures = validate_grounding_case(case, [], ["a", "b"], normalize_text("std::max"))
        self.assertTrue(any("initializer" in failure for failure in failures))

    def cache_state(self):
        chunks = [{"tokensmithChunkId": "a", "text": "First passage"},
                  {"tokensmithChunkId": "b", "text": "Second passage"}]
        return SimpleNamespace(
            chunks=chunks,
            bundle={
                "metadata": {
                    "model": benchmark.MODEL["name"], "modelDigest": benchmark.MODEL["digest"],
                    "ollamaVersion": benchmark.MODEL["ollamaVersion"],
                    "fixtureSha256": benchmark.cache_metadata(chunks)["fixtureSha256"],
                    "chunksSha256": benchmark.chunks_sha256(chunks),
                    "inputSha256": benchmark.embedding_input_sha256(),
                },
                "chunk_ids": ["a", "b"],
                "passage_embeddings": np.ones((2, benchmark.MODEL["dimensions"])),
            },
        )

    def validate(self, state):
        benchmark.validate_bundle(state.bundle, state.chunks)

    def test_valid_cache_is_accepted(self):
        self.validate(self.cache_state())

    def test_cache_rejects_changed_text_even_when_chunk_ids_stay_the_same(self):
        state = self.cache_state()
        state.chunks[0]["text"] = "Changed chunker output"
        with self.assertRaisesRegex(AssertionError, "chunksSha256"):
            self.validate(state)

    def test_cache_cannot_omit_duplicate_or_reorder_chunks(self):
        for ids in (["a"], ["a", "a"], ["b", "a"]):
            with self.subTest(ids=ids):
                state = self.cache_state()
                state.bundle["chunk_ids"] = ids
                with self.assertRaisesRegex(AssertionError, "missing, duplicating, or reordering"):
                    self.validate(state)

    def test_cache_rejects_invalid_vectors(self):
        for value in (0, float("nan"), float("inf")):
            with self.subTest(value=value):
                state = self.cache_state()
                state.bundle["passage_embeddings"][0] = value
                with self.assertRaisesRegex(AssertionError, "invalid passage_embeddings"):
                    self.validate(state)

    def test_forbidden_chunk_ids_are_checked_even_without_forbidden_text(self):
        failures = validate_grounding_case(
            {"expectedChunkIds": ["a"], "forbiddenChunkIds": ["b"]}, [], ["a", "b"], "answer"
        )
        self.assertTrue(any("forbidden chunks" in failure for failure in failures))

    def test_cache_rejects_changed_model_or_embedding_input(self):
        for key in ("modelDigest", "ollamaVersion", "inputSha256"):
            with self.subTest(key=key):
                state = self.cache_state()
                state.bundle["metadata"][key] = "changed"
                with self.assertRaisesRegex(AssertionError, key):
                    self.validate(state)

    def test_installed_model_and_runtime_must_match_the_pin(self):
        version = {"version": benchmark.MODEL["ollamaVersion"]}
        models = {"models": [{"name": benchmark.MODEL["name"], "digest": benchmark.MODEL["digest"]}]}
        benchmark.validate_ollama_metadata(version, models)
        with self.assertRaisesRegex(AssertionError, "missing or changed"):
            benchmark.validate_ollama_metadata(version, {"models": []})
        models["models"][0]["digest"] = "new-model-under-same-tag"
        with self.assertRaisesRegex(AssertionError, "missing or changed"):
            benchmark.validate_ollama_metadata(version, models)
        with self.assertRaisesRegex(AssertionError, "requires Ollama"):
            benchmark.validate_ollama_metadata({"version": "different"}, models)

    def test_retrieval_adapter_embeds_live_query_and_rejects_keyword_only_fallback(self):
        instance = benchmark.BuzzDBEmbeddingBenchmarkTests()
        instance.user_data_path = "unused-test-path"
        instance.measurements = {"fresh_query_embedding_seconds": 0.0}

        def search(payload):
            self.assertEqual(payload["searchMode"], "hybrid")
            self.assertEqual(payload["materials"][0]["id"], "2")
            self.assertEqual(payload["documents"], [{"materialId": "2", "id": "selected"}])
            embed, reason = benchmark.engine.resolve_embedding_provider_for_key(benchmark.MODEL_KEY, payload["embeddingModels"])
            self.assertIsNone(reason)
            self.assertEqual(embed(payload["query"]), [1, 2, 3])
            benchmark.engine.vector_search("args unused by mock")
            return {"sources": [], "reason": None}

        with patch.object(benchmark.store, "study_documents", return_value=[
                {"materialId": "1", "id": "other"}, {"materialId": "2", "id": "selected"}]), \
                patch.object(benchmark.engine, "search_library", side_effect=search), \
                patch.object(benchmark.engine, "ollama_embedding", return_value=[1, 2, 3]) as embed_query, \
                patch.object(benchmark.store, "vector_search", return_value=[(1, 0.9)]) as vector_search:
            instance.retrieve_sources("A fresh question?", 8, "2")
            embed_query.assert_called_once_with("A fresh question?", benchmark.MODEL_SPEC, True)
            vector_search.return_value = []
            with self.assertRaisesRegex(AssertionError, "keyword-only"):
                instance.retrieve_sources("Another fresh question?", 8, "2")

    def test_retrieval_reports_embedding_failure_even_if_search_falls_back(self):
        instance = benchmark.BuzzDBEmbeddingBenchmarkTests()
        instance.user_data_path = "unused-test-path"
        instance.measurements = {"fresh_query_embedding_seconds": 0.0}

        def search(payload):
            try:
                benchmark.engine.ollama_embedding(payload["query"], benchmark.MODEL_SPEC)
            except RuntimeError:
                pass
            return {"sources": [], "reason": None}

        with patch.object(benchmark.store, "study_documents", return_value=[]), \
                patch.object(benchmark.engine, "search_library", side_effect=search), \
                patch.object(benchmark.engine, "ollama_embedding", side_effect=RuntimeError("runner missing")):
            with self.assertRaisesRegex(AssertionError, "Query embedding failed: runner missing"):
                instance.retrieve_sources("A question?", 8)


if __name__ == "__main__":
    unittest.main()
