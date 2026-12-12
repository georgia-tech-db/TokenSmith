import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import unittest
from python_engine.tokensmith_file_access import WorkerFileAccess, MacBookmarkAccess


class FileAccessTests(unittest.TestCase):
    def setUp(self):
        self.started = []
        self.stopped = []
        def start(token):
            if token == 'expired': raise ValueError('Select the file again')
            self.started.append(token)
            return lambda: self.stopped.append(token)
        self.access = WorkerFileAccess(start)

    def test_grants_end_on_success_and_failure(self):
        with self.access.for_command(['a', 'a', 'b']):
            self.assertEqual(self.started, ['a', 'b'])
            self.assertEqual(self.stopped, [])
        self.assertEqual(self.stopped, ['b', 'a'])
        with self.assertRaises(RuntimeError), self.access.for_command(['c']):
            raise RuntimeError('command failed')
        self.assertEqual(self.stopped[-1], 'c')

    def test_expired_request_does_not_poison_next_request(self):
        with self.assertRaises(ValueError), self.access.for_command(['first', 'expired']):
            self.fail('must not run without required grants')
        self.assertEqual(self.stopped, ['first'])
        with self.access.for_command(['new']):
            self.assertEqual(self.started[-1], 'new')
        self.assertEqual(self.stopped[-1], 'new')

    def test_worker_indexes_next_document_after_an_unrelated_folder_expires(self):
        from python_engine import tokensmith_engine as engine
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            document = root / 'new.md'
            document.write_text(
                'A B-tree stores sorted keys for efficient range scans. '
                'The database follows links between adjacent leaves to read a range of keys. '
                'Each internal node guides the search toward the first matching leaf.'
            )
            payload = {'path': str(document), 'materialId': 'new-document',
                       'userDataPath': str(root / 'library'), 'preparation': {'mode': 'basic'}}
            requests = [
                {'id': 'old', 'command': 'preview_cleaning', 'payload': {'path': str(root / 'old')},
                 'fileAccessBookmarks': ['expired']},
                {'id': 'new', 'command': 'index_material', 'payload': payload,
                 'fileAccessBookmarks': ['new-folder']},
            ]
            stream = io.StringIO(''.join(json.dumps(r) + '\n' for r in requests))
            output = io.StringIO()
            with patch('sys.stdin', stream), patch('sys.stdout', output), \
                    patch('python_engine.tokensmith_file_access.file_access', self.access), \
                    patch.object(engine, 'resolve_embedding_provider_from_spec',
                                 return_value=('test', lambda text: [1.0, 0.0], None)):
                engine.main()
            results = [json.loads(line) for line in output.getvalue().splitlines()]
            old, new = [result for result in results if 'ok' in result]
            self.assertFalse(old['ok'])
            self.assertTrue(new['ok'], new.get('error'))
            self.assertGreater(new['result']['material']['chunkCount'], 0)
            self.assertEqual(self.stopped, ['new-folder'])

    def test_empty_snapshot_does_not_load_native_code(self):
        access = WorkerFileAccess()
        for grants in [None, []]:
            with access.for_command(grants): pass
        self.assertIsNone(access._start)

    def test_invalid_input(self):
        for grants in ['string', [None], ['']]:
            with self.assertRaises(ValueError), self.access.for_command(grants):
                self.fail('invalid request')

    @unittest.skipUnless(sys.platform == 'darwin', 'CoreFoundation requires macOS')
    def test_native_resolution_rejects_invalid_bookmark(self):
        with self.assertRaises(ValueError): MacBookmarkAccess().start('bm90IGEgYm9va21hcms=')

if __name__ == '__main__': unittest.main()
