import sys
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

    def test_new_selections_reach_existing_workers_and_release_old_grants(self):
        self.access.update(['first'])
        self.access.update(['first', 'second', 'second'])
        self.assertEqual(self.started, ['first', 'second'])
        self.access.update(['replacement', 'second'])
        self.assertEqual(self.stopped, ['first'])
        self.access.close()
        self.assertCountEqual(self.stopped, ['first', 'second', 'replacement'])
        self.access.close()
        self.assertEqual(len(self.stopped), 3)

    def test_failed_update_rolls_back_without_releasing_existing_access(self):
        self.access.update(['first'])
        with self.assertRaises(ValueError): self.access.update(['new', 'expired'])
        self.assertEqual(self.stopped, ['new'])
        self.access.update(['first'])
        self.assertEqual(self.started, ['first', 'new'])

    def test_empty_snapshot_releases_access_and_direct_build_is_noop(self):
        direct = WorkerFileAccess()
        direct.update(None)
        direct.update([])
        self.assertIsNone(direct._start)
        self.access.update(['first'])
        self.access.update([])
        self.assertEqual(self.stopped, ['first'])

    def test_malformed_input_fails_before_start(self):
        for value in ['string', [None], ['']]:
            with self.assertRaises(ValueError): self.access.update(value)
        self.assertEqual(self.started, [])

    @unittest.skipUnless(sys.platform == 'darwin', 'CoreFoundation requires macOS')
    def test_native_resolution_rejects_invalid_bookmark(self):
        with self.assertRaises(ValueError): MacBookmarkAccess().start('bm90IGEgYm9va21hcms=')

if __name__ == '__main__': unittest.main()
