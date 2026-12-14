import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from python_engine import tokensmith_preparation as prep
from python_engine import tokensmith_engine as engine
from python_engine import tokensmith_store as store
from python_engine import tokensmith_preparation_job as job

PASSAGE = ('When the buffer pool is full the evict method selects the least recently used page, '
           'flushes it when it is dirty, and removes it from the page table so the frame can be reused.')
SENTENCE = 'When memory is full the system kicks out the page nobody has used for longest to make room.'


def chunk(text=PASSAGE, **overrides):
    value = {'text': text, 'wordCount': len(text.split()), 'chunkSize': len(text),
             'sectionHeader': 'Making room', 'tokensmithChunkKind': 'prose'}
    value.update(overrides)
    return value


def responder(sentence=SENTENCE, calls=None):
    def complete(messages, schema):
        if calls is not None:
            calls.append(messages)
        return json.dumps({'sentence': sentence})
    return complete


class PlainLanguageTermsTests(unittest.TestCase):
    def test_one_call_per_unit_and_terms_land_on_the_first_part(self):
        calls = []
        chunks = [chunk(parentId='unit', part=1, parts=2), chunk('A later part of the same unit. ' * 6, parentId='unit', part=2, parts=2)]
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(prep.plain_language_terms(chunks, responder(calls=calls), Path(root)), (1, 0))
        self.assertEqual(len(calls), 1)
        self.assertEqual(chunks[0]['keywords'], SENTENCE)
        self.assertNotIn('keywords', chunks[1])

    def test_code_and_short_passages_are_skipped(self):
        calls = []
        chunks = [chunk(tokensmithChunkKind='code'), chunk('Too short.'), chunk(tokensmithChunkKind='table'), chunk()]
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(prep.plain_language_terms(chunks, responder(calls=calls), Path(root)), (1, 0))
        self.assertEqual(len(calls), 1)

    def test_repeated_preparation_of_unchanged_text_makes_no_model_call(self):
        calls = []
        with tempfile.TemporaryDirectory() as root:
            prep.plain_language_terms([chunk()], responder(calls=calls), Path(root))
            second = [chunk()]
            prep.plain_language_terms(second, responder(calls=calls), Path(root))
        self.assertEqual(len(calls), 1)
        self.assertEqual(second[0]['keywords'], SENTENCE)

    def test_rejects_bad_output_and_retries_without_reusing_a_failed_result(self):
        with tempfile.TemporaryDirectory() as root:
            for result in ('This passage explains buffer eviction in detail.', None, ['invalid'] * 8, 'x' * 321):
                parts = [chunk()]
                self.assertEqual(prep.plain_language_terms(parts, responder(result), Path(root)), (0, 1))
                self.assertNotIn('keywords', parts[0])
            calls = []
            for part in (chunk(), chunk(sectionHeader='Another section'), chunk(text=PASSAGE + ' Extra.')):
                self.assertEqual(prep.plain_language_terms([part], responder(calls=calls), Path(root)), (1, 0))
            self.assertEqual(len(calls), 3)

    def test_search_terms_never_force_a_passage_split(self):
        requests = []

        def embed(text):
            requests.append(text)
            if SENTENCE in text:
                raise engine.EmbeddingInputTooLong('input too long')
            return [1.0]

        def index(limit):
            return engine.indexed_chunks('m', 'book', 'd', 'chapter', Path('book.md'),
                                         [chunk(keywords=SENTENCE, tokensmithChunkId='ch01.001')], 'test', embed,
                                         embedding_model_spec={'inputTokenLimit': limit})

        for limit, expected in [(2048, [PASSAGE + '\n' + SENTENCE, PASSAGE]), (len(PASSAGE) + 32, [PASSAGE])]:
            requests.clear()
            rows = index(limit)
            self.assertEqual(requests, expected)
            self.assertEqual([(c['text'], c['keywords'], c['tokensmithChunkId']) for c in rows],
                             [(PASSAGE, SENTENCE, 'ch01.001')])
        rows = index(96)
        self.assertGreater(len(rows), 1)
        self.assertEqual(''.join(c['text'] for c in rows), PASSAGE)
        self.assertEqual([c['keywords'] for c in rows if c['keywords']], [SENTENCE])

    def test_failed_repreparation_preserves_previous_index_and_invalid_output_warns(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'book.txt'
            path.write_text(PASSAGE)
            payload = {'userDataPath': root, 'path': str(path), 'materialId': 'book',
                       'preparation': {'mode': 'basic', 'plainLanguageTerms': True}}
            with patch.object(engine, 'resolve_embedding_provider_from_spec', return_value=('test', lambda _: [1.0], None)), \
                 patch.object(job, 'completion_client') as client, patch.object(engine, 'send_progress') as progress:
                client.return_value = responder('')
                material = engine.index_material(payload)['material']
                self.assertEqual(material['preparationIssueCount'], 1)
                self.assertIn('0 of 1', job.report(payload)['documents'][0]['warning'])
                updates = [call.args[1] for call in progress.call_args_list]
                self.assertEqual([u['stageCompleted'] for u in updates if u.get('stage') == 'Search terms'], [0, 1])
                self.assertEqual([u['percent'] for u in updates], sorted(u['percent'] for u in updates))
                client.return_value = responder()
                self.assertEqual(engine.index_material(payload)['material']['preparationIssueCount'], 0)
                path.write_text(PASSAGE + ' New edition.')
                client.return_value = Mock(side_effect=TimeoutError('model timed out'))
                with self.assertRaises(ValueError):
                    engine.index_material(payload)
                self.assertEqual(job.report(payload)['documents'][0]['status'], 'needsReview')
                self.assertEqual([c['chunk_text'] for c in store.dump_index(root)['chunks']], [PASSAGE])
                payload['preparation']['plainLanguageTerms'] = False
                engine.index_material(payload)
                self.assertEqual([c['keywords'] for c in store.dump_index(root)['chunks']], [None])
                self.assertEqual(store.keyword_search(root, 'kicks', [material['id']], 4), [])

    def test_terms_are_searchable_and_embedded_without_changing_the_passage(self):
        with tempfile.TemporaryDirectory() as root:
            document_path = Path(root) / 'book.txt'
            document_path.write_text(PASSAGE + '\n')
            payload = {'userDataPath': root, 'path': str(document_path), 'materialId': 'test',
                       'preparation': {'mode': 'basic', 'instructions': '', 'documentInstructions': {},
                                       'plainLanguageTerms': True},
                       'preparationModel': {'id': 'test-model', 'engine': 'ollama', 'name': 'Test'},
                       'model': {'id': 'embed', 'name': 'Test embedder'}}
            embedded = []

            def embed(text):
                embedded.append(text)
                return [1.0, 0.0]

            with patch('python_engine.tokensmith_preparation_job.completion_client', return_value=responder()), \
                 patch.object(engine, 'resolve_embedding_provider_from_spec', return_value=('test-embed', embed, None)):
                material = engine.index_material(payload)['material']

            stored = store.dump_index(root)['chunks']
            self.assertEqual([row['chunk_text'] for row in stored], [PASSAGE])
            self.assertNotIn(SENTENCE, ''.join(row['chunk_text'] for row in stored))
            self.assertEqual([row['keywords'] for row in stored], [SENTENCE])
            self.assertTrue(any(SENTENCE in text and PASSAGE in text for text in embedded))
            hits = store.keyword_search(root, 'kicks out', [material['id']], 4)
            self.assertEqual(len(hits), 1)
            row, = store.get_chunks_by_rowids(root, [hits[0][0]], [material['id']])
            self.assertEqual(engine.source_row_query_matches(row, ['kicks', 'nobody']), 2)
            source = engine.source_from_sqlite_chunk(row, ['kicks'])
            self.assertNotIn(SENTENCE, json.dumps(source))
            self.assertEqual(source['context'], PASSAGE)
            report = job.report({**payload, 'documentPath': str(document_path.resolve())})
            self.assertEqual(report['documents'][0]['chunks'][0]['keywords'], SENTENCE)

    def test_basic_preparation_without_the_option_needs_no_model_and_stores_no_terms(self):
        with tempfile.TemporaryDirectory() as root:
            document_path = Path(root) / 'book.txt'
            document_path.write_text(PASSAGE + '\n')
            payload = {'userDataPath': root, 'path': str(document_path), 'materialId': 'test',
                       'preparation': {'mode': 'basic', 'instructions': '', 'documentInstructions': {}},
                       'model': {'id': 'embed', 'name': 'Test embedder'}}
            with patch('python_engine.tokensmith_preparation_job.completion_client') as client, \
                 patch.object(engine, 'resolve_embedding_provider_from_spec', return_value=('test-embed', lambda _: [1.0, 0.0], None)):
                engine.index_material(payload)
            client.assert_not_called()
            self.assertEqual([row['keywords'] for row in store.dump_index(root)['chunks']], [None])


if __name__ == '__main__':
    unittest.main()
