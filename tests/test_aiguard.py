"""The free-tier AI guard: pacing, daily budget, stop rules. Fake clock and fake HTTP: no real API call."""

import io
import json
import os
import tempfile
import unittest
import urllib.error
from unittest import mock

from helpdesk_agent import aiguard, llm

MODEL = llm._MODEL


def http_error(code: int, body: str = "{}") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://generativelanguage.googleapis.com/x", code, "err", {}, io.BytesIO(body.encode()))


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def ok_resp(text: str = "hi") -> FakeResp:
    return FakeResp(json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]}).encode())


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.t = 1_796_220_010.0                       # 2026-12-02 ~18:00 UTC
        patches = [
            mock.patch.object(aiguard, "_STATE", os.path.join(self.dir.name, "state.json")),
            mock.patch.object(aiguard, "_now", lambda: self.t),
            mock.patch.object(aiguard, "RPM", 7),
            mock.patch.object(aiguard, "DAILY", 60),
            mock.patch.object(llm.time, "sleep", lambda s: None),
            mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            mock.patch.object(aiguard, "_log", lambda **kw: self.logs.append(kw)),
        ]
        self.logs = []
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.dir.cleanup)

    def urlopen(self, *responses):
        seq = list(responses)
        calls = []

        def fake(req, timeout=None):
            calls.append(req)
            r = seq.pop(0) if seq else ok_resp()
            if isinstance(r, BaseException):
                raise r
            return r
        p = mock.patch.object(llm.urllib.request, "urlopen", fake)
        p.start()
        self.addCleanup(p.stop)
        return calls

    def test_key_goes_in_a_header_not_the_url(self):
        calls = self.urlopen(ok_resp("fine"))
        self.assertEqual(llm.complete("q"), "fine")
        self.assertNotIn("key=", calls[0].full_url)
        self.assertEqual(calls[0].get_header("X-goog-api-key"), "test-key")

    def test_no_thinking_budget_for_gemini_3(self):
        calls = self.urlopen(ok_resp())
        llm.complete("q")
        body = json.loads(calls[0].data)
        self.assertNotIn("thinkingConfig", body["generationConfig"])

    def test_paces_below_the_per_minute_limit(self):
        self.urlopen()
        for _ in range(7):
            llm.complete("q")
        slept = []

        def sleep(s):
            slept.append(s)
            self.t += s
        aiguard.acquire(MODEL, sleep=sleep)              # eighth in the same minute waits for the next one
        self.assertEqual(len(slept), 1)

    def test_daily_budget_refuses_without_calling(self):
        calls = self.urlopen()
        with mock.patch.object(aiguard, "DAILY", 2):
            llm.complete("q")
            llm.complete("q")
            self.assertFalse(aiguard.headroom(MODEL, need=1)[0])
            with self.assertRaises(llm.LLMError):
                llm.complete("q")
        self.assertEqual(len(calls), 2)

    def test_headroom_needs_a_whole_ticket(self):
        self.urlopen()
        with mock.patch.object(aiguard, "DAILY", 8):
            for _ in range(3):
                llm.complete("q")
            ok, why = aiguard.headroom(MODEL)           # 3 used + 6 needed > 8
            self.assertFalse(ok)
            self.assertIn("free AI tier", why)

    def test_403_blocks_everything_for_24h_with_one_alert(self):
        calls = self.urlopen(http_error(403, '{"error":{"status":"PERMISSION_DENIED"}}'))
        with self.assertRaises(llm.LLMError):
            llm.complete("q")
        with self.assertRaises(llm.LLMError):
            llm.complete("q")                             # no request sent while blocked
        self.assertEqual(len(calls), 1)
        self.assertEqual(sum(1 for l in self.logs if l.get("alert")), 1)
        self.t += 24 * 3600 + 1
        self.assertTrue(aiguard.headroom(MODEL, need=1)[0])

    def test_daily_429_blocks_until_pacific_midnight(self):
        calls = self.urlopen(http_error(429, '{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}'))
        with self.assertRaises(llm.LLMError):
            llm.complete("q")
        self.assertFalse(aiguard.headroom(MODEL, need=1)[0])
        self.t = aiguard.next_pacific_midnight(self.t) + 1
        self.assertTrue(aiguard.headroom(MODEL, need=1)[0])
        self.assertEqual(len(calls), 1)

    def test_minute_429_blocks_90s_and_does_not_retry(self):
        calls = self.urlopen(http_error(429, '{"quotaId":"PerMinute"}'))
        with self.assertRaises(llm.LLMError):
            llm.complete("q")
        self.assertEqual(len(calls), 1)
        self.t += 91
        self.assertEqual(llm.complete("q"), "hi")

    def test_5xx_one_retry_then_10_min_block(self):
        calls = self.urlopen(http_error(503), http_error(503))
        with self.assertRaises(llm.LLMError):
            llm.complete("q")
        self.assertEqual(len(calls), 2)
        self.assertFalse(aiguard.headroom(MODEL, need=1)[0])
        self.t += 601
        self.assertEqual(llm.complete("q"), "hi")

    def test_network_error_retries_once(self):
        calls = self.urlopen(urllib.error.URLError("down"), ok_resp("back"))
        self.assertEqual(llm.complete("q"), "back")
        self.assertEqual(len(calls), 2)

    def test_bad_request_is_not_retried(self):
        calls = self.urlopen(http_error(400))
        with self.assertRaises(llm.LLMError):
            llm.complete("q")
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
