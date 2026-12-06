# Notifications { #notifications }

Send an alert to your phone or chat when a download finishes, fails, or waits for you to log in.
It works for `dl` runs and for `serve` jobs. No new packages are needed.

## `notifications`

- **Type:** `dict` &nbsp;·&nbsp; **Default:** `{}` (unshackle sends no alerts)

```yaml title="unshackle.yaml"
notifications:
  events: [done, failed, needs_auth] # optional: all three when left out
  telegram:
    bot_token: "123456:ABC..."
    chat_id: "123456789"
  discord:
    webhook_url: "https://discord.com/api/webhooks/ID/TOKEN"
  bark:
    server: "https://api.day.app" # optional, this is the default
    device_key: "YOUR_KEY"
  ntfy:
    server: "https://ntfy.sh" # optional, this is the default
    topic: "my-unshackle-alerts"
    token: "tk_..." # optional bearer token; or username + password
  webhook:
    url: "https://example.com/unshackle-hook"
    headers: # optional
      X-Api-Key: "secret"
```

Add only the channels you use. Every configured channel gets every wanted event.

| Event | When |
| --- | --- |
| `done` | A `dl` run or `serve` job finished. The alert names up to five output files. |
| `failed` | A `dl` run or `serve` job failed. The alert carries the error, redacted. |
| `needs_auth` | A service waits for a login approval or a login prompt. The alert never carries the code or link. |

| Channel | Keys | Request |
| --- | --- | --- |
| `telegram` | `bot_token`, `chat_id`, optional `api_url` | `POST {api_url}/bot{token}/sendMessage` |
| `discord` | `webhook_url` | `POST {webhook_url}` with `content` |
| `bark` | `device_key`, optional `server` | `POST {server}/push` with `device_key`, `title`, `body` |
| `ntfy` | `topic`, optional `server`, `token` or `username` + `password` | `POST {server}/` with JSON `topic`, `title`, `message` |
| `webhook` | `url`, optional `headers` | `POST {url}` with JSON `event`, `title`, `message`, `source` |

## Safety

- Every URL must use `https://`. Plain `http://` works only for `localhost`, `127.0.0.1` and `::1`, for a
  bridge on the same machine, and goes straight there, never through a proxy. unshackle skips a channel with
  any other URL and logs a warning.
- Each request times out after 10 seconds and does not follow redirects.
- An alert runs on its own thread. A failed alert logs a warning and never fails or slows the download.
  When unshackle exits, it waits at most 10 seconds in all for alerts still being sent.
- unshackle removes tokens, `Authorization` values, URL credentials, URLs and local folders from the alert
  text, and removes the channel's own tokens and URLs from the warning it logs.
- The server config API does not return this block.

## Test your channels

```shell
unshackle util notify-test
```

It sends a test alert to every configured channel and exits 1 if one fails.
