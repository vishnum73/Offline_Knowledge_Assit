import io
import json
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

from src.ollama_client import OllamaClient, OllamaError, OllamaModelMissing, OllamaUnavailable


def fake_response(payload: dict):
    response = MagicMock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


class OllamaClientTests(unittest.TestCase):
    def test_generate_returns_model_text(self):
        client = OllamaClient(model="qwen2.5:3b")
        with patch("urllib.request.urlopen", return_value=fake_response({"response": "  Hello [1]  "})):
            self.assertEqual(client.generate("prompt"), "Hello [1]")

    def test_empty_model_response_is_an_error(self):
        client = OllamaClient()
        with patch("urllib.request.urlopen", return_value=fake_response({"response": ""})):
            with self.assertRaises(OllamaError):
                client.generate("prompt")

    def test_connection_refused_becomes_unavailable(self):
        client = OllamaClient()
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
            with self.assertRaises(OllamaUnavailable):
                client.generate("prompt")

    def test_status_when_server_is_offline(self):
        client = OllamaClient()
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
            status = client.status()
        self.assertFalse(status.running)
        self.assertFalse(status.model_ready)
        self.assertIn("not running", status.message)

    def test_missing_model_is_reported_with_pull_command(self):
        client = OllamaClient(model="qwen2.5:3b")
        error = urllib.error.HTTPError(
            "url", 404, "Not Found", {}, io.BytesIO(b'{"error":"model \'qwen2.5:3b\' not found"}')
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(OllamaModelMissing) as ctx:
                client.generate("prompt")
        self.assertIn("ollama pull qwen2.5:3b", str(ctx.exception))

    def test_status_matches_model_with_and_without_latest_tag(self):
        client = OllamaClient(model="qwen2.5:3b")
        with patch("urllib.request.urlopen", return_value=fake_response({"models": [{"model": "qwen2.5:3b"}]})):
            self.assertTrue(client.status().model_ready)

        client_plain = OllamaClient(model="llama3")
        with patch("urllib.request.urlopen", return_value=fake_response({"models": [{"name": "llama3:latest"}]})):
            self.assertTrue(client_plain.status().model_ready)

    def test_status_when_model_not_downloaded(self):
        client = OllamaClient(model="qwen2.5:3b")
        with patch("urllib.request.urlopen", return_value=fake_response({"models": [{"model": "llama3:8b"}]})):
            status = client.status()
        self.assertTrue(status.running)
        self.assertFalse(status.model_ready)
        self.assertIn("ollama pull", status.message)


if __name__ == "__main__":
    unittest.main()
