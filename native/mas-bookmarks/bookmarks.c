// Node-API is ABI-stable across Node/Electron. Run only in the Electron main process.
#include <node_api.h>
#include <CoreFoundation/CoreFoundation.h>
#include <stdlib.h>
#include <sys/stat.h>

static napi_value create_bookmark(napi_env env, napi_callback_info info) {
  size_t argc = 1, length = 0;
  napi_value input, result;
  if (napi_get_cb_info(env, info, &argc, &input, NULL, NULL) != napi_ok || argc != 1 ||
      napi_get_value_string_utf8(env, input, NULL, 0, &length) != napi_ok) {
    napi_throw_type_error(env, NULL, "Expected a selected file path"); return NULL;
  }
  char *path = malloc(length + 1);
  if (!path) { napi_throw_error(env, NULL, "Cannot allocate bookmark path"); return NULL; }
  napi_get_value_string_utf8(env, input, path, length + 1, &length);
  struct stat entry;
  Boolean directory = stat(path, &entry) == 0 && S_ISDIR(entry.st_mode);
  CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (UInt8 *)path, length, directory);
  free(path);
  CFErrorRef error = NULL;
  // Options=0 embeds an implicit scope transferable to a child process. Persistent
  // app-scoped bookmarks from Electron's dialog must NOT be sent to other processes.
  CFDataRef data = url ? CFURLCreateBookmarkData(NULL, url, 0, NULL, NULL, &error) : NULL;
  if (url) CFRelease(url);
  if (error) CFRelease(error);
  if (!data) { napi_throw_error(env, NULL, "Cannot share file access. Select the file or folder again."); return NULL; }
  napi_status status = napi_create_buffer_copy(env, CFDataGetLength(data), CFDataGetBytePtr(data), NULL, &result);
  CFRelease(data);
  if (status != napi_ok) { napi_throw_error(env, NULL, "Cannot create file access bookmark"); return NULL; }
  return result;
}
static napi_value init(napi_env env, napi_value exports) {
  napi_value fn;
  napi_create_function(env, "createBookmark", NAPI_AUTO_LENGTH, create_bookmark, NULL, &fn);
  napi_set_named_property(env, exports, "createBookmark", fn);
  return exports;
}
NAPI_MODULE(NODE_GYP_MODULE_NAME, init)
