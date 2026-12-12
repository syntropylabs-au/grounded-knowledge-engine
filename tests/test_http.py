from io import BytesIO
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from grounded_kg.embed import OllamaEmbedder, OpenAICompatibleEmbedder
from grounded_kg.http_utils import GuardedRedirectHandler
from grounded_kg.judge import OpenAICompatibleJudge


class RedirectTests(unittest.TestCase):
    def setUp(self):
        self.handler = GuardedRedirectHandler()

    def redirect(self, request, url):
        return self.handler.redirect_request(request, BytesIO(), 302, "Found", {}, url)

    def test_credentialed_redirects_require_same_origin(self):
        cases = (
            ("https://model.example/input", "https://other.example/output", "Authorization"),
            ("https://model.example/input", "https://model.example:444/output", "Cookie"),
            ("http://model.example/input", "https://model.example/output", "x-aPi-kEy"),
            ("https://model.example:8443/input", "https://model.example/output", "X-Auth-Token"),
        )
        for source, target, header in cases:
            with self.subTest(source=source, target=target, header=header):
                request = Request(source, headers={header: "example"})
                with self.assertRaisesRegex(HTTPError, "Cross-origin credentialed redirect blocked"):
                    self.redirect(request, target)

    def test_unredirected_credential_header_is_detected(self):
        request = Request("https://model.example/input")
        request.add_unredirected_header("Proxy-Authorization", "example")
        with self.assertRaisesRegex(HTTPError, "Cross-origin credentialed redirect blocked"):
            self.redirect(request, "https://other.example/output")

    def test_https_downgrade_is_blocked_without_credentials(self):
        request = Request("https://model.example/input")
        with self.assertRaisesRegex(HTTPError, "HTTPS redirect to HTTP blocked"):
            self.redirect(request, "http://model.example/output")

    def test_same_origin_accepts_relative_urls_and_explicit_default_ports(self):
        request = Request("https://MODEL.example/input", headers={"Authorization": "example"})
        for target in ("/output", "https://model.example:443/output"):
            with self.subTest(target=target):
                redirected = self.redirect(request, target)
                self.assertTrue(redirected.full_url.endswith("/output"))
                self.assertEqual(redirected.get_header("Authorization"), "example")

    def test_nondowngrade_cross_origin_redirects_without_credentials_are_allowed(self):
        request = Request("http://model.example/input")
        redirected = self.redirect(request, "https://other.example/output")
        self.assertEqual(redirected.full_url, "https://other.example/output")

    @patch("grounded_kg.http_utils.build_opener")
    def test_all_model_http_backends_install_the_guard(self, build_opener):
        build_opener.return_value.open.side_effect = [
            BytesIO(json.dumps({"choices": [{"message": {"content": "[]"}}]}).encode()),
            BytesIO(b'{"data": [{"embedding": [1]}]}'),
            BytesIO(b'{"embedding": [2]}'),
        ]
        endpoint = "https://model.example"
        self.assertEqual(OpenAICompatibleJudge(endpoint, "chat").judge({}, []), [])
        self.assertEqual(OpenAICompatibleEmbedder(endpoint, "embed").embed("text"), [1])
        self.assertEqual(OllamaEmbedder(base_url=endpoint).embed("text"), [2])
        self.assertEqual(build_opener.call_count, 3)
        for call in build_opener.call_args_list:
            self.assertIsInstance(call.args[0], GuardedRedirectHandler)
