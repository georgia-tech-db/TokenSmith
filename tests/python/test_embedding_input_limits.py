import io
import json
import tempfile
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from pathlib import Path
from unittest.mock import patch

from python_engine import tokensmith_engine as engine
from python_engine import tokensmith_preparation_job as job
from python_engine.tokensmith_embedding_limits import (
    EmbeddingInputTooLong, embedding_byte_budget, input_too_long, split_text,
)


class EmbeddingLimitTests(unittest.TestCase):
    def test_cloud_http_size_rejection_recovers_without_metadata(self):
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append(body['input'])
                too_long = len(body['input']) > 128
                self.send_response(400 if too_long else 200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': {'message': 'Input token count exceeds the maximum allowed'}} if too_long
                                           else {'data': [{'embedding': [1., 0.]}]}).encode())
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = {'engine': 'remote', 'baseUrl': f'http://127.0.0.1:{server.server_port}/v1',
                     'apiKey': 'test-only', 'remoteModelName': 'custom-embedding'}
            text = 'Evidence from a cloud-indexed document. ' * 30
            chunks = self.indexed(text, lambda value: engine.remote_openai_embedding(value, model))
            self.assertEqual(''.join(c['text'] for c in chunks), text)
            self.assertGreater(len(chunks), 1)
            self.assertTrue(all(len(c['text']) <= 128 for c in chunks))
            self.assertTrue(any(len(t) > 128 for t in requests))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def indexed(self, text, embed, **kwargs):
        chunk = {'text': text, 'wordCount': len(text.split()), 'chunkSize': len(text),
                 'pageStart': 3, 'pageEnd': 4, 'lineFrom': 12, 'lineTo': 48,
                 'sectionHeader': 'Publications', 'tokensmithChunkId': 'original'}
        return engine.indexed_chunks('m', 'Resume', 'd', 'Resume', Path('resume.pdf'),
                                     [chunk], 'test', embed, **kwargs)

    def test_metadata_budget_uses_smaller_limit_and_handles_unknown(self):
        self.assertEqual(embedding_byte_budget({'contextLength': 2048, 'inputTokenLimit': 1024}), 992)
        self.assertEqual(embedding_byte_budget({}), 2048)
        self.assertEqual(embedding_byte_budget({'contextLength': True}), 2048)

    def test_unicode_and_long_unbroken_text_are_preserved(self):
        for text in ['研究📚Δ' * 1800, 'x' * 9000, 'word\n' * 1800, '  text' + ' ' * 5000]:
            with self.subTest(kind=text[:8]):
                chunks = self.indexed(text, lambda value: [1, 2], embedding_model_spec={'contextLength': 2048})
                self.assertEqual(''.join(c['text'] for c in chunks), text)
                self.assertTrue(all(c['text'].strip() for c in chunks))
                self.assertTrue(all(len(engine.normalize_text(c['text']).encode()) <= 2016 for c in chunks))
                self.assertTrue(all(c['pageStart'] == 3 and c['pageEnd'] == 4 and c['lineFrom'] == 12 and c['sectionHeader'] == 'Publications' for c in chunks))
                if len(chunks) > 1:
                    self.assertEqual([c['part'] for c in chunks], list(range(1, len(chunks) + 1)))
                self.assertEqual(len({c['tokensmithChunkId'] for c in chunks}), len(chunks))

    def test_unknown_or_inaccurate_provider_limit_splits_rejection_and_reports_real_total(self):
        calls, progress, extra = [], [], []
        def embed(text):
            calls.append(text)
            if len(text) > 75:
                raise EmbeddingInputTooLong('input too long')
            return [1, 2]
        text = 'Citations and publications. ' * 25
        chunks = self.indexed(text, embed, embedding_model_spec={'inputTokenLimit': 8192},
                              on_embedding_progress=lambda *args: progress.append(args), on_chunk_split=extra.append)
        self.assertEqual(''.join(c['text'] for c in chunks), text)
        self.assertTrue(all(len(c['text']) <= 75 for c in chunks))
        self.assertEqual(progress[-1], (len(chunks), len(chunks)))
        self.assertEqual(sum(extra), len(chunks) - 1)
        self.assertLess(len(calls), 50)

    def test_authentication_quota_and_timeout_do_not_split_or_retry(self):
        for error in ['HTTP 401: invalid credentials', 'HTTP 429: quota exceeded', 'timed out']:
            calls = []
            def embed(text):
                calls.append(text)
                raise engine.EngineError(error)
            with self.assertRaisesRegex(engine.EngineError, error):
                self.indexed('A passage with enough content.', embed)
            self.assertEqual(len(calls), 1)

    def test_rejection_of_minimal_input_terminates(self):
        calls = []
        def reject(text):
            calls.append(text)
            raise EmbeddingInputTooLong('too long')
        with self.assertRaisesRegex(engine.EngineError, 'minimal passage'):
            self.indexed('abcd', reject)
        self.assertLessEqual(len(calls), 3)

    def test_adapters_do_not_truncate_and_only_classify_size_errors(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return json.dumps({'data': [{'embedding': [1, 2]}], 'embeddings': [[1, 2]]}).encode()
        for adapter, model in [(engine.remote_openai_embedding, {'apiKey': 'secret', 'baseUrl': 'https://custom.test/v1', 'remoteModelName': 'embed'}),
                               (engine.ollama_embedding, {'ollamaModelName': 'embed', 'contextLength': 2048})]:
            requests = []
            def request(req, **kwargs):
                requests.append(json.loads(req.data))
                return Response()
            with patch.object(engine.urllib.request, 'urlopen', side_effect=request):
                adapter('x' * 9000, model)
            self.assertEqual(requests[0]['input'], 'x' * 9000)
            if adapter == engine.ollama_embedding:
                self.assertFalse(requests[0]['truncate'])
                self.assertEqual(requests[0]['options']['num_ctx'], 2048)
            for status, message, error_type in [(400, 'the input length exceeds the context length', EmbeddingInputTooLong),
                                                (429, 'token rate limit exceeded', ValueError),
                                                (401, 'invalid secret', ValueError)]:
                error = urllib.error.HTTPError('https://custom.test', status, 'failed', {}, io.BytesIO(message.encode()))
                with patch.object(engine.urllib.request, 'urlopen', side_effect=error):
                    with self.assertRaises(error_type) as result:
                        adapter('text', model)
                if status == 429:
                    self.assertIn('TS-CLOUD-004' if adapter == engine.remote_openai_embedding else 'TS-MODEL-001', str(result.exception))
                if adapter == engine.remote_openai_embedding:
                    self.assertNotIn('secret', str(result.exception))

    def test_preparation_publishes_split_passages_and_reuses_successful_vectors_on_resume(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root).resolve() / 'notes.md'
            text = 'Complete passage with citations and unicode 研究. ' * 100
            source.write_text(text)
            payload = {'path': str(source), 'userDataPath': str(Path(root) / 'db'), 'materialId': 'test',
                       'preparation': {'mode': 'ai', 'ocr': 'none'}, 'preparationModel': {},
                       'model': {'engine': 'ollama', 'ollamaModelName': 'test', 'contextLength': 2048}}
            calls = []
            def embed(value):
                calls.append(value)
                if len(value.encode()) > 300:
                    raise EmbeddingInputTooLong('input too long')
                return [1., 0.]
            with patch.object(job, 'completion_client', return_value=lambda *_: {'starts': []}), \
                 patch.object(engine, 'resolve_embedding_provider_from_spec', return_value=('test', embed, None)), \
                 patch.object(engine, 'send_progress'):
                result = engine.index_material(payload)['material']
                report = job.report({**payload, 'documentPath': str(source)})['documents'][0]
                self.assertEqual(''.join(c['text'] for c in report['chunks']), text)
                self.assertEqual(report['chunkCount'], len(report['chunks']))
                self.assertEqual(result['chunkCount'], len(report['chunks']))
                self.assertGreater(result['chunkCount'], 1)
                successful = [t for t in calls if len(t.encode()) <= 300]
                calls.clear()
                engine.index_material({**payload, 'resume': True})
                self.assertTrue(all(t not in successful for t in calls))


if __name__ == '__main__':
    unittest.main()
