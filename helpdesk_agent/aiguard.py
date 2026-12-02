"""Free-tier guard for every Gemini call (stdlib only; 2026-12-02, the owner's AI-layers playbook).

Since 2 Dec 2026 the hosted demo runs on a free Gemini key that other projects share, so every request:
- is paced below the free per-minute limit (Google counts a rolling minute; 7 per clock minute keeps any
  60 s window under 15) and counted against a daily budget (Pacific day, when Google's free quota resets);
- stops on errors instead of retrying in a loop: 401/403 blocks every call for 24 h (one alert line); a daily
  429 blocks until Pacific midnight (at least 2 h); a minute 429 blocks 90 s; a 5xx or network error gets one
  retry, then a 10 min block.
Blocked or out of budget -> LLMError with a plain reason, which the console shows as "model unavailable".
State lives in one JSON file under a lock (a single Render instance; it resets on redeploy, which only makes
the guard more lenient for the rest of that day). Logs carry model, status and error status, never keys or bodies.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone

try:
    from zoneinfo import ZoneInfo
    _PACIFIC = ZoneInfo("America/Los_Angeles")
except Exception:  # noqa: BLE001  (no tz database: fixed UTC-8 is close enough for a budget)
    _PACIFIC = timezone(timedelta(hours=-8))

RPM = int(os.environ.get("HDA_AI_RPM", 7))
DAILY = int(os.environ.get("HDA_AI_DAILY", 60))       # this demo's share of the shared free key
CALLS_PER_TICKET = 6                                   # up to 3 decision calls + 3 reply samples
_STATE = os.environ.get("HDA_AI_STATE", "/tmp/hda-ai-guard.json")
_LOCK = threading.Lock()


class Unavailable(RuntimeError):
    """The guard refused the call (blocked or out of budget)."""


def _now() -> float:
    return time.time()


def pacific_day(t: float | None = None) -> str:
    return datetime.fromtimestamp(_now() if t is None else t, _PACIFIC).strftime("%Y-%m-%d")


def next_pacific_midnight(t: float | None = None) -> float:
    d = datetime.fromtimestamp(_now() if t is None else t, _PACIFIC)
    nxt = (d + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return nxt.timestamp()


def _load() -> dict:
    try:
        with open(_STATE) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _save(s: dict) -> None:
    tmp = _STATE + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(s, fh)
    os.replace(tmp, _STATE)


def _log(**kw) -> None:
    print(json.dumps({"ai": kw.pop("event", "call"), **kw}), flush=True)


def _blocked_until(s: dict, model: str) -> float:
    b = s.get("block", {})
    return max(b.get("all", 0), b.get(model, 0))


def headroom(model: str, need: int = CALLS_PER_TICKET) -> tuple[bool, str]:
    """Whether a whole ticket fits today; the reason when it does not."""
    with _LOCK:
        s = _load()
        if _blocked_until(s, model) > _now():
            return False, "The AI model is paused right now. Try again later."
        if s.get("day", {}).get(f"{pacific_day()}:{model}", 0) + need > DAILY:
            return False, ("The demo runs on a free AI tier and has used today's budget. "
                           "It resumes after midnight Pacific time.")
        return True, ""


def acquire(model: str, sleep=time.sleep) -> None:
    """Take one call from the daily budget and a slot in this minute's pace, or raise Unavailable."""
    waited = 0.0
    while True:
        with _LOCK:
            s = _load()
            until = _blocked_until(s, model)
            if until > _now():
                raise Unavailable("the AI model is paused right now (free-tier guard)")
            day_key = f"{pacific_day()}:{model}"
            days = {k: v for k, v in s.get("day", {}).items() if k.startswith(pacific_day())}
            if days.get(day_key, 0) >= DAILY:
                raise Unavailable("the demo's free AI budget for today is used; it resumes after midnight Pacific time")
            minute = int(_now() // 60)
            mins = {k: v for k, v in s.get("minute", {}).items() if int(k.split(":")[0]) >= minute}
            mkey = f"{minute}:{model}"
            if mins.get(mkey, 0) < RPM:
                mins[mkey] = mins.get(mkey, 0) + 1
                days[day_key] = days.get(day_key, 0) + 1
                s["minute"], s["day"] = mins, days
                _save(s)
                return
        wait = 60 - (_now() % 60) + 0.25
        if waited + wait > 75:
            raise Unavailable("the AI model is busy; try again in a minute")
        sleep(wait)
        waited += wait


def block(scope: str, until: float, why: str, alert: bool = False) -> None:
    with _LOCK:
        s = _load()
        b = s.setdefault("block", {})
        if b.get(scope, 0) < until:
            b[scope] = until
            _save(s)
            _log(event="block", scope=scope, until=datetime.fromtimestamp(until, timezone.utc).isoformat(), why=why,
                 **({"alert": True} if alert else {}))


def classify(status: int, body: str) -> str:
    if status in (401, 403):
        return "auth"
    if status == 429:
        return "daily" if re.search(r"PerDay", body, re.I) else "minute"
    if status >= 500:
        return "server"
    return "other"


def after_error(model: str, status: int | None, body: str = "") -> str:
    """Applies the stop rules for a failed attempt; returns the class ('network' when status is None)."""
    kind = "network" if status is None else classify(status, body)
    gstatus = (re.search(r'"status":\s*"([A-Z_]+)"', body) or [None, None])[1]
    _log(model=model, status=status if status is not None else "network", error=gstatus, kind=kind)
    now = _now()
    if kind == "auth":
        block("all", now + 24 * 3600, f"HTTP {status}", alert=True)
    elif kind == "daily":
        block(model, max(next_pacific_midnight(), now + 2 * 3600), "daily quota (429)")
    elif kind == "minute":
        block(model, now + 90, "minute quota (429)")
    return kind
