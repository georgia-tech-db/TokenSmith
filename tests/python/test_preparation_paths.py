import gc
import os
import shutil
import tempfile
import unittest
from pathlib import Path, PureWindowsPath
from unittest.mock import patch

from python_engine import tokensmith_engine as engine
from python_engine import tokensmith_preparation as prep
from python_engine import tokensmith_preparation_job as job


class WindowsPathTests(unittest.TestCase):
    def test_reported_embedding_path_lengths(self):
        library = (PureWindowsPath('C:/Users/alice/AppData/Roaming/TokenSmith/libraries')
                   / '00000000-0000-4000-8000-000000000000')
        cache = (library / 'preparation' / prep.digest('collection') / 'embeddings'
                 / 'full-input-v2' / prep.digest('model'))
        target = cache / (prep.digest('content') + '.json')
        for path, length in ((cache, 255), (target.with_suffix('.tmp'), 324), (target, 325)):
            self.assertEqual(len(str(path)), length)
            self.assertEqual(prep._extended_windows_path(str(path)), '\\\\?\\' + str(path))

    def test_normalization_network_shares_and_existing_prefixes(self):
        for path, expected in (
            (r'C:\notes\..\cache\test.json', r'\\?\C:\cache\test.json'),
            (r'\\server\share\Zoë\cache.json', r'\\?\UNC\server\share\Zoë\cache.json'),
            (r'\\.\C:\cache.json', r'\\.\C:\cache.json'),
        ):
            with self.subTest(path=path):
                self.assertEqual(prep._extended_windows_path(path), expected)
                self.assertEqual(prep._extended_windows_path(expected), expected)

    def test_relative_path_for_the_running_platform(self):
        relative = Path('preparation/../cache/test.json')
        expected = Path('\\\\?\\' + os.path.abspath(relative)) if os.name == 'nt' else relative
        self.assertEqual(prep._json_path(relative), expected)


class PreparationPathTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp()).resolve()
        # Teardown must also work on Windows hosts with legacy path limits.
        self.addCleanup(shutil.rmtree, prep._json_path(self.root))
        self.library = (self.root / 'Users' / 'Example with a long profile name' / 'AppData'
                        / 'Roaming' / 'TokenSmith' / 'libraries' / '00000000-0000-4000-8000-000000000000')

    def test_deep_cache_and_report_files_can_be_created_and_replaced(self):
        directory = self.library / ('données-' * 10) / 'preparation' / prep.digest('collection')
        model = directory / 'models' / prep.digest('model')
        name = prep.digest('content') + '.json'
        for path in (directory / 'report.json', directory / 'documents' / name,
                     directory / 'embeddings' / 'full-input-v2' / prep.digest('embedder') / name,
                     model / 'ocr' / name, model / 'text-boundaries' / name, model / 'terms' / name):
            with self.subTest(path=path):
                self.assertGreater(len(str(path)), 260)
                self.assertIsNone(prep.read_json(path))
                prep.write_json(path, {'text': 'initial'})
                prep.write_json(path, {'text': 'Résumé 中文'})
                self.assertEqual(prep.read_json(path), {'text': 'Résumé 中文'})
                self.assertFalse(prep._json_path(path).with_suffix('.tmp').exists())

    def test_retry_reuses_the_first_embedding_and_loads_the_report(self):
        # Release cyclic SQLite connections before Windows removes the test library.
        self.addCleanup(gc.collect)
        self.library.mkdir(parents=True)
        source = self.root / 'source'
        source.mkdir()
        for name in ('first', 'second'):
            (source / f'{name}.txt').write_text(
                f'The {name} lesson explains how a database uses indexes to find matching records '
                'without scanning every row in a large table.', encoding='utf-8')
        payload = {'path': str(source), 'userDataPath': str(self.library), 'materialId': 'long-path',
                   'preparation': {'mode': 'basic'}, 'model': {'id': 'embed', 'name': 'Test embedder'}}
        calls = []

        def embed(text):
            calls.append(text)
            if len(calls) == 2:
                raise RuntimeError('interrupted')
            return [1., 0.]

        with patch.object(engine, 'resolve_embedding_provider_from_spec', return_value=('test', embed, None)):
            with self.assertRaisesRegex(engine.EngineError, 'interrupted'):
                engine.index_material(payload)
            self.assertEqual(len(calls), 2)
            directory = job.job_directory(str(self.library), str(source))
            cache = directory / 'embeddings' / 'full-input-v2' / prep.digest('test')
            saved = cache / (prep.digest(calls[0]) + '.json')
            self.assertGreaterEqual(len(str(saved)), 325)
            self.assertEqual(prep.read_json(saved), [1., 0.])
            engine.index_material(payload)

        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1], calls[2])
        first = str(source / 'first.txt')
        report = engine.preparation_report({**payload, 'documentPath': first})
        self.assertEqual(report['documents'][0]['path'], first)
        self.assertIn('first lesson', report['documents'][0]['chunks'][0]['text'])


if __name__ == '__main__':
    unittest.main()
