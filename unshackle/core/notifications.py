"""Send remote alerts when a download finishes, fails, or waits on a login.

The ``notifications`` block of ``unshackle.yaml`` names the channels; with no block nothing is sent::

    notifications:
      events: [done, failed, needs_auth]   # optional, all three by default
      telegram: {bot_token: "123:abc", chat_id: "42"}
      discord: {webhook_url: "https://discord.com/api/webhooks/1/abc"}
      bark: {server: "https://api.day.app", device_key: "abc"}
      ntfy: {server: "https://ntfy.sh", topic: "abc", token: "tk_abc"}
      webhook: {url: "https://example.com/hook", headers: {X-Key: "abc"}}

Each channel posts JSON over HTTPS, or plain HTTP straight to a loopback host, with a bounded timeout
and no redirects. Delivery runs on a daemon thread and never raises: a failed alert logs a redacted
warning and never fails the download, and process exit waits for alerts at most ``TIMEOUT`` in all.
Message text and error lines pass through unshackle's redaction, so a signed URL, an Authorization
header or a channel's own token never reaches a channel or a log.
"""

from __future__ import annotations

import atexit
import logging
import re
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import requests

from unshackle.core.config import config
from unshackle.core.utils.redact import redact_all, redact_text

log = logging.getLogger("notifications")

EVENTS = ("done", "failed", "needs_auth")
CHANNELS = ("telegram", "discord", "bark", "ntfy", "webhook")
TIMEOUT = 10.0
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
MAX_TEXT = 1000
TITLES = {
    "done": "Download finished",
    "failed": "Download failed",
    "needs_auth": "Login needed",
    "test": "Test notification",
}

# the folders of an absolute POSIX or Windows path; a path after "~" or a "<token>" is already redacted
ABSOLUTE_FOLDERS_RE = re.compile(r"(?<![\w.~<>/\\])(?:[A-Za-z]:)?[\\/](?:[^\s\\/\"']+[\\/])+")

_warned: set[str] = set()


@dataclass(frozen=True)
class Delivery:
    """One HTTP POST to a channel."""

    url: str
    json: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)
    auth: tuple[str, str] | None = None


def check_url(url: Any, name: str) -> str:
    """``url`` when it is https://, or http:// to a loopback host; raises ValueError naming ``name``."""
    if not isinstance(url, str) or not url:
        raise ValueError(f"{name} is missing")
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        raise ValueError(f"{name} is not a URL") from None
    if host and (parts.scheme == "https" or (parts.scheme == "http" and host in LOOPBACK_HOSTS)):
        return url
    raise ValueError(f"{name} must use HTTPS; plain HTTP is allowed only on localhost, 127.0.0.1 or ::1")


def required(settings: Mapping[str, Any], key: str, channel: str) -> str:
    value = settings.get(key)
    if value is None or isinstance(value, (bool, dict, list)) or not str(value):
        raise ValueError(f"notifications.{channel}.{key} is missing")
    return str(value)


def build(channel: str, settings: Mapping[str, Any], event: str, title: str, text: str) -> Delivery:
    """The POST that sends ``title`` and ``text`` to ``channel``; raises ValueError on a bad channel config."""
    where = f"notifications.{channel}"
    if channel == "telegram":
        api = check_url(settings.get("api_url") or "https://api.telegram.org", f"{where}.api_url").rstrip("/")
        token = required(settings, "bot_token", channel)
        body = {"chat_id": required(settings, "chat_id", channel), "text": f"{title}\n{text}"}
        return Delivery(f"{api}/bot{token}/sendMessage", body | {"disable_web_page_preview": True})
    if channel == "discord":
        url = check_url(settings.get("webhook_url"), f"{where}.webhook_url")
        # no @everyone or role pings from a title id or an error line
        return Delivery(url, {"content": f"**{title}**\n{text}"[:2000], "allowed_mentions": {"parse": []}})
    if channel == "bark":
        server = check_url(settings.get("server") or "https://api.day.app", f"{where}.server").rstrip("/")
        body = {"device_key": required(settings, "device_key", channel), "title": title, "body": text}
        return Delivery(f"{server}/push", body | {"group": "unshackle"})
    if channel == "ntfy":
        server = check_url(settings.get("server") or "https://ntfy.sh", f"{where}.server").rstrip("/")
        topic = required(settings, "topic", channel)
        headers, auth = {}, None
        if settings.get("token"):
            headers["Authorization"] = f"Bearer {settings['token']}"
        elif settings.get("username"):
            auth = (str(settings["username"]), str(settings.get("password") or ""))
        return Delivery(f"{server}/", {"topic": topic, "title": title, "message": text, "tags": [event]}, headers, auth)
    if channel == "webhook":
        url = check_url(settings.get("url"), f"{where}.url")
        headers = settings.get("headers") or {}
        if not isinstance(headers, dict):
            raise ValueError(f"{where}.headers must map header names to values")
        body = {"event": event, "title": title, "message": text, "source": "unshackle"}
        return Delivery(url, body, {str(k): str(v) for k, v in headers.items()})
    raise ValueError(f"unknown notification channel {channel!r}; valid: {', '.join(CHANNELS)}")


def channel_secrets(settings: Any) -> list[str]:
    """Every text value in a channel's config, and the path and query of each URL among them."""
    found: list[str] = []
    if isinstance(settings, Mapping):
        for value in settings.values():
            found += channel_secrets(value)
    elif isinstance(settings, str) and settings:
        found.append(settings)
        try:
            parts = urlsplit(settings)
        except ValueError:
            return found
        # a bare "/" is in every URL, and masking it would hide nothing
        found += [part for part in (parts.path, parts.query) if len(part) > 1]
    return found


def scrub(text: Any, secrets: Iterable[str] = ()) -> str:
    """``text`` without known secrets, credentials, URLs or local folders, cut to a length a channel accepts."""
    cleaned = ABSOLUTE_FOLDERS_RE.sub("", redact_all(redact_text(str(text), secrets)) or "")
    return cleaned if len(cleaned) <= MAX_TEXT else f"{cleaned[: MAX_TEXT - 3]}..."


def warn_once(message: str) -> None:
    if message not in _warned:
        _warned.add(message)
        log.warning(message)


def deliver(channel: str, settings: Mapping[str, Any], event: str, text: str) -> bool:
    """POST one alert to one channel; True on a 2xx answer. Never raises."""
    secrets = channel_secrets(settings)
    try:
        delivery = build(channel, settings, event, TITLES.get(event, event), scrub(text, secrets))
        with requests.Session() as session:
            # plain HTTP is allowed only because it stays on this machine, so a loopback POST skips any proxy
            session.trust_env = urlsplit(delivery.url).hostname not in LOOPBACK_HOSTS
            with session.post(
                delivery.url,
                json=delivery.json,
                headers=delivery.headers,
                auth=delivery.auth,
                timeout=TIMEOUT,
                allow_redirects=False,  # a redirect could carry the token to plain HTTP or another host
                stream=True,  # the status is the answer; the body is never read
            ) as response:
                if 200 <= response.status_code < 300:
                    return True
                log.warning("Notification to %s failed: HTTP %s", channel, response.status_code)
    except ValueError as e:
        warn_once(f"Skipping notification channel {channel}: {scrub(e, secrets)}")
    except Exception as e:  # noqa: BLE001 - an alert must never fail the download
        log.warning("Notification to %s failed: %s: %s", channel, type(e).__name__, scrub(e, secrets))
    return False


def channels(settings: Any = None) -> dict[str, Mapping[str, Any]]:
    """The configured channels by name, or none when notifications are off or malformed."""
    settings = getattr(config, "notifications", None) if settings is None else settings
    if not settings:
        return {}
    if not isinstance(settings, Mapping):
        warn_once("Ignoring notifications config: it must be a mapping of channel names")
        return {}
    found = {}
    for name, value in settings.items():
        if name == "events":
            continue
        if name not in CHANNELS or not isinstance(value, Mapping):
            warn_once(f"Ignoring notifications.{name}: valid channels are {', '.join(CHANNELS)}, each a mapping")
            continue
        found[str(name)] = value
    return found


def wanted(event: str, settings: Any = None) -> bool:
    """Whether ``notifications.events`` asks for ``event``; all events when it is unset."""
    settings = getattr(config, "notifications", None) if settings is None else settings
    events = settings.get("events") if isinstance(settings, Mapping) else None
    if events is None:
        return True
    if isinstance(events, str):
        events = [events]
    if not isinstance(events, list):
        warn_once(f"Ignoring notifications.events: it must be a list of {', '.join(EVENTS)}")
        return True
    unknown = [str(name) for name in events if name not in EVENTS]
    if unknown:
        warn_once(f"notifications.events has unknown {', '.join(unknown)}; valid: {', '.join(EVENTS)}")
    return event in events


def notify(event: str, text: str, settings: Any = None) -> list[threading.Thread]:
    """Send ``text`` for ``event`` to every configured channel on threads of their own, and return the threads.

    The threads are daemons; :func:`wait_for_alerts` gives them one shared deadline at exit, so a CLI run that
    ends right after a download still delivers its alert and a stuck channel never holds the process open.
    Never raises.
    """
    try:
        found = channels(settings)
        if not found or not wanted(event, settings):
            return []
        threads = []
        for name, channel_settings in found.items():
            thread = threading.Thread(
                target=deliver, args=(name, channel_settings, event, text), name=f"notify-{name}", daemon=True
            )
            thread.start()
            threads.append(thread)
        return threads
    except Exception as e:  # noqa: BLE001 - an alert must never fail the download
        log.warning("Could not send %s notifications: %s", event, scrub(e))
        return []


@atexit.register
def wait_for_alerts(deadline: float = TIMEOUT) -> None:
    """Wait for alerts still being sent, ``deadline`` seconds in all."""
    end = time.monotonic() + deadline
    for thread in threading.enumerate():
        if thread.name.startswith("notify-"):
            thread.join(max(0.0, end - time.monotonic()))


def file_list(files: Sequence[Any]) -> str:
    """Up to five output file names, never their folders."""
    names = [str(getattr(f, "name", None) or str(f).replace("\\", "/").rsplit("/", 1)[-1]) for f in files]
    shown = ", ".join(names[:5])
    return f"{shown} and {len(names) - 5} more" if len(names) > 5 else shown


def notify_outcome(
    service: str, files: Sequence[Any] = (), error: Any = None, subject: str = ""
) -> list[threading.Thread]:
    """Alert ``failed`` for an error, else ``done`` when the run wrote files; a run that only listed titles sends none."""
    label = " ".join(part for part in (service, subject) if part) or "unshackle"
    if error is not None:
        reason = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
        return notify("failed", f"{label}: {reason}")
    if not files:
        return []
    count = len(files)
    return notify("done", f"{label}: {count} file{'s' if count != 1 else ''}: {file_list(files)}")


def notify_needs_auth(service: str, what: str) -> list[threading.Thread]:
    """Alert ``needs_auth`` when a login waits on the user; ``what`` says what it waits for, never the code or link."""
    return notify("needs_auth", f"{service or 'A service'} is waiting for {what}")


__all__ = ("CHANNELS", "EVENTS", "check_url", "deliver", "notify", "notify_needs_auth", "notify_outcome")
