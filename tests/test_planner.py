"""Planner transport and cache checks without a server."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import requests

import config
from engine.planner import ask


class PlannerTest(unittest.TestCase):
    def test_timeout_retry_and_cache(self):
        service = dict(
            config.PLANNER_OPTIONS,
            model="test-model",
            base_url="https://example.invalid/v1",
            key_env="DUMMY_TEST_KEY",
            require_key=False,
        )
        req = dict(anchor=1, evidence=[1], options={"A": {"value": "a", "bounds": None}})
        response = Mock(status_code=200)
        response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"option":"A","direction":"up","confidence":0.9,"evidence":[1],"region":null}'
                    }
                }
            ]
        }
        with (
            TemporaryDirectory() as tmp,
            patch("time.sleep"),
            patch("requests.post", side_effect=[requests.Timeout("test"), response]) as post,
        ):
            p = Path(tmp) / "reply.json"
            data = ask(req, service, p)
            self.assertEqual([e["status"] for e in data["events"]], ["network_error", "ok"])
            self.assertEqual(ask(req, service, p), data)
            self.assertEqual(post.call_count, 2)
