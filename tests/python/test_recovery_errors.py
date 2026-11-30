import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from python_engine import tokensmith_engine as engine
from python_engine import tokensmith_preparation_job as job
from python_engine import tokensmith_preparation as prep
from python_engine.tokensmith_errors import coded_error, provider_error
from tests.python.test_tokensmith_pdf_preparation import write_pdf


def payload(error):
    return json.loads(str(error).split('TOKENSMITH_ERROR:')[1])


class RecoveryErrorsTests(unittest.TestCase):
    def test_blank_pdf_has_ocr_code_and_can_resume_with_ocr(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'scan.pdf'
            write_pdf(path, [''])
            config = {'userDataPath': root, 'preparation': {'mode': 'basic', 'ocr': 'none'}}
            with self.assertRaises(ValueError) as failed:
                job.prepare_document(path, 'm', config, engine, Mock(), Path(root), Mock())
            self.assertEqual(payload(failed.exception)['code'], 'TS-FILE-006')
            config['preparation']['ocr'] = 'rapid'
            with patch.object(job, 'read_pdf', return_value=([{'page': 1, 'text': 'Readable text from the scanned page. ' * 12}], 1)):
                document, chunks = job.prepare_document(path, 'm', config, engine, Mock(), Path(root), Mock())
            self.assertEqual(document['status'], 'ready')
            self.assertTrue(chunks)

    def test_ocr_failure_preserves_credentials_errors(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'scan.pdf'; write_pdf(path, [''])
            config = {'userDataPath': root, 'preparation': {'mode': 'basic', 'ocr': 'gemma'}}
            for error, code in [(RuntimeError('reader crashed'), 'TS-PREP-001'),
                                (coded_error('TS-CLOUD-001', 'Reconnect'), 'TS-CLOUD-001')]:
                with patch.object(job, 'read_pdf', side_effect=error), self.assertRaises(ValueError) as failed:
                    job.prepare_document(path, 'm', config, engine, Mock(), Path(root), Mock())
                self.assertEqual(payload(failed.exception)['code'], code)

    def test_error_payload_never_serializes_credentials_or_source_text(self):
        value = payload(coded_error('TS-CLOUD-001', 'Reconnect', modelId='test', apiKey='secret', text='private'))
        self.assertEqual(value, {'code': 'TS-CLOUD-001', 'modelId': 'test'})

    def test_provider_failure_stops_ai_chunking_after_one_request(self):
        with tempfile.TemporaryDirectory() as root:
            blocks = prep.source_blocks([{'text': 'A paragraph about indexing.\nA second paragraph about query planning.'}])
            complete = Mock(side_effect=provider_error(429, 'insufficient_quota', {'engine': 'remote', 'id': 'cloud'}, 'preparation'))
            with self.assertRaises(ValueError) as failed:
                prep.prepare_blocks(blocks, complete, Path(root))
            self.assertEqual(payload(failed.exception)['code'], 'TS-CLOUD-003')
            complete.assert_called_once()

    def test_invalid_model_boundaries_can_recover_with_basic_chunking(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'lesson.md'
            path.write_text('Range scans visit adjacent leaf pages. ' * 20)
            complete = Mock(return_value={'starts': 'invalid'})
            config = {'userDataPath': root, 'preparation': {'mode': 'ai', 'ocr': 'none'}}
            with self.assertRaises(ValueError) as failed:
                job.prepare_document(path, 'm', config, engine, complete, Path(root), Mock())
            self.assertEqual(payload(failed.exception)['code'], 'TS-PREP-002')
            self.assertEqual(complete.call_count, 3)
            config['preparation']['mode'] = 'basic'
            _, chunks = job.prepare_document(path, 'm', config, engine, complete, Path(root), Mock())
            self.assertTrue(chunks)
            self.assertEqual(complete.call_count, 3)
