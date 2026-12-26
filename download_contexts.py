"""Opens web pages using Windows' own list of trusted certificates, then others, so antivirus scanning doesn't block it."""
import ssl
import urllib.error
import urllib.request


def _ways():
    try:
        import truststore

        yield truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        pass
    try:
        import certifi

        yield ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    yield ssl.create_default_context()


def read(request, limit: int) -> bytes:
    problem = None
    for context in _ways():
        try:
            with urllib.request.urlopen(request, timeout=30, context=context) as page:
                data = page.read(limit + 1)
            if len(data) > limit:
                raise ValueError("That file is too big to be a SinForge update.")
            return data
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ssl.SSLError):
                raise
            problem = error
    raise problem
