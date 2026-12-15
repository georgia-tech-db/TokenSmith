"""Use the app's real worker and limit requests to the Gemini embedding endpoint."""
from pathlib import Path
import sys
from time import monotonic, sleep
from urllib.request import HTTPRedirectHandler, build_opener, install_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python_engine"))
import tokensmith_engine


class GeminiEmbeddings(HTTPRedirectHandler):
    next_request = 0.0

    def https_request(self, request):
        if request.full_url != "https://generativelanguage.googleapis.com/v1beta/openai/embeddings":
            raise ValueError("Unexpected embedding endpoint")
        delay = self.next_request - monotonic()
        if delay > 0:
            sleep(delay)
        self.next_request = monotonic() + 2.1
        return request

    def redirect_request(self, *args):
        raise ValueError("Unexpected embedding redirect")


if __name__ == "__main__":
    install_opener(build_opener(GeminiEmbeddings()))
    tokensmith_engine.main()
