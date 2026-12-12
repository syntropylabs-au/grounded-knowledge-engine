"""HTTP transport for model providers."""

from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


_DEFAULT_PORTS = {"http": 80, "https": 443}
_CREDENTIAL_HEADERS = {
    "authorization", "proxy-authorization", "cookie", "cookie2",
    "api-key", "x-api-key", "x-goog-api-key", "openai-api-key", "x-api-token",
    "auth-token", "x-auth-token", "access-token", "x-access-token",
    "x-amz-security-token",
}


def _origin(parsed):
    port = parsed.port
    if port is None:
        port = _DEFAULT_PORTS.get(parsed.scheme)
    return parsed.scheme, parsed.hostname, port


class GuardedRedirectHandler(HTTPRedirectHandler):
    """Limit redirects that could expose credentials or downgrade TLS."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            newurl = urljoin(req.full_url, newurl)
            source_url, target_url = urlsplit(req.full_url), urlsplit(newurl)
            source, target = _origin(source_url), _origin(target_url)
        except ValueError:
            reason = "Redirect has an invalid origin"
        else:
            has_credentials = source_url.username is not None or any(
                name.lower() in _CREDENTIAL_HEADERS for name, _ in req.header_items()
            )
            if source[0] == "https" and target[0] == "http":
                reason = "HTTPS redirect to HTTP blocked"
            elif has_credentials and source != target:
                reason = "Cross-origin credentialed redirect blocked"
            else:
                return super().redirect_request(req, fp, code, msg, headers, newurl)
        if fp is not None:
            fp.close()
        error = HTTPError(req.full_url, code, reason, headers, None)
        error.close()
        raise error


def open_http(request: Request, *, timeout: float):
    return build_opener(GuardedRedirectHandler()).open(request, timeout=timeout)
