"""Acquire ephemeral URL bookmarks shared by Electron before each worker command.

Persistent app-scoped bookmarks stay in Electron. This module consumes only
implicit-scope bookmarks, using Apple's documented interprocess URL protocol.
"""
from contextlib import ExitStack, contextmanager
import base64
import ctypes
import sys


class MacBookmarkAccess:
    def __init__(self):
        self.cf = ctypes.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
        signatures = {
            'CFDataCreate': ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long], ctypes.c_void_p),
            'CFURLCreateByResolvingBookmarkData': ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_void_p)], ctypes.c_void_p),
            'CFURLStopAccessingSecurityScopedResource': ([ctypes.c_void_p], None),
            'CFRelease': ([ctypes.c_void_p], None),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.cf, name); fn.argtypes = args; fn.restype = result

    def start(self, bookmark):
        raw = base64.b64decode(bookmark, validate=True)
        data = self.cf.CFDataCreate(None, raw, len(raw))
        if not data:
            raise ValueError('Cannot read file access bookmark.')
        error = ctypes.c_void_p()
        stale = ctypes.c_ubyte()
        try:
            # Resolve the implicit-scope IPC bookmark without UI or mounting a volume.
            # CoreFoundation starts access during resolution.
            url = self.cf.CFURLCreateByResolvingBookmarkData(None, data,
                (1 << 8) | (1 << 9), None, None, ctypes.byref(stale), ctypes.byref(error))
        finally:
            self.cf.CFRelease(data)
            if error.value: self.cf.CFRelease(error)
        if not url:
            raise ValueError('File access expired. Select the file or folder again.')
        def stop():
            self.cf.CFURLStopAccessingSecurityScopedResource(url)
            self.cf.CFRelease(url)
        if stale.value:
            stop()
            raise ValueError('File access expired. Select the file or folder again.')
        return stop


class WorkerFileAccess:
    def __init__(self, start=None):
        self._start = start

    @contextmanager
    def for_command(self, bookmarks):
        if bookmarks is None or bookmarks == []:
            yield
            return
        if not isinstance(bookmarks, list) or not all(isinstance(b, str) and b for b in bookmarks):
            raise ValueError('Invalid file access bookmarks.')
        if self._start is None:
            if sys.platform != 'darwin':
                raise ValueError('File access bookmarks require macOS.')
            self._start = MacBookmarkAccess().start
        with ExitStack() as scopes:
            for bookmark in dict.fromkeys(bookmarks):
                scopes.callback(self._start(bookmark))
            yield


file_access = WorkerFileAccess()
