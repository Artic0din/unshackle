# Running in Docker

The repository ships a `Dockerfile` and a `compose.yaml` that run `unshackle serve` on a
home server, NAS, or other LAN host. The image holds unshackle, Python, and its locked
dependencies, plus `ffmpeg`, MKVToolNix (`mkvmerge`), `git`, and MediaInfo. It runs as a
non-root user (`1000:1000` unless you change it) and listens on port `8786`.

## Folder layout

The container keeps nothing you need inside the image. Three host folders hold everything:

| Host folder | Container path | Holds |
|-------------|----------------|-------|
| `./config` | `/config` | `unshackle/unshackle.yaml` |
| `./data` | `/data` | cookies, WVDs, PRDs, cache, logs, key vaults, services, extra tools |
| `./downloads` | `/downloads` | finished files |

unshackle looks for its config at `$XDG_CONFIG_HOME/unshackle/unshackle.yaml`, and the image
sets `XDG_CONFIG_HOME=/config`. The default data folders sit inside the installed package,
which the container user cannot write, so point every data directory at `/data` in
`unshackle.yaml` (see below).

## First run

1. Create the folders as the user that will own them, so Docker does not create them as root:

    ```shell
    mkdir -p config/unshackle data downloads
    ```

2. Write `config/unshackle/unshackle.yaml`. Start from this, then add your services,
   CDM and vault settings from the [configuration reference](../reference/configuration/index.md):

    ```yaml title="config/unshackle/unshackle.yaml"
    serve:
      # paste a long random key between the quotes, such as the output of `openssl rand -hex 32`.
      # The server does not start while it is empty.
      api_secret: ""

    directories:
      downloads: /downloads
      temp: /data/temp
      cache: /data/cache
      cookies: /data/cookies
      logs: /data/logs
      exports: /data/exports
      wvds: /data/WVDs
      prds: /data/PRDs
      dcsl: /data/DCSL
      plugins: /data/plugins
      services:
        - /data/services
    ```

    Put `.wvd` and `.prd` device files in `data/WVDs` and `data/PRDs`, cookie files in
    `data/cookies`, and your services in `data/services`. Give an SQLite
    [key vault](vaults.md) a path under `/data` too, so the keys survive a rebuild.

3. If your user is not `1000:1000`, set `PUID` and `PGID` to its numbers (`id -u`, `id -g`),
   in a `.env` file next to `compose.yaml` or in the shell:

    ```shell
    echo "PUID=$(id -u)" >> .env
    echo "PGID=$(id -g)" >> .env
    ```

4. Build and start it:

    ```shell
    docker compose up -d --build
    ```

5. Check it answers:

    ```shell
    curl -H "X-Secret-Key: <your api_secret>" http://127.0.0.1:8786/api/health
    ```

`docker compose logs -f` shows the server log. `docker compose run --rm unshackle env check`
lists the external tools the container finds.

## Compose settings

`compose.yaml` reads these variables from the shell or a `.env` file:

| Variable | Default | Effect |
|----------|---------|--------|
| `PUID` / `PGID` | `1000` / `1000` | User and group the server runs as. Must own the three folders. |
| `UNSHACKLE_BIND` | `0.0.0.0` | Host address the port is published on. `127.0.0.1` keeps it on this host. |
| `UNSHACKLE_PORT` | `8786` | Host port. |
| `TZ` | `UTC` | Time zone for logs and file times, such as `Australia/Melbourne`. |

The service also runs with `init: true` (a small init process passes signals on and reaps
child processes), `no-new-privileges`, `restart: unless-stopped`, and a 30-second stop
grace period. `docker compose stop` sends `SIGTERM`, and the server finishes its cleanup
within that time.

## External tools

The image does not include shaka-packager or Bento4's `mp4decrypt`. shaka-packager is the
default decryptor, so DRM downloads need one of them (see
[External tools on your PATH](../getting-started/installation.md#external-tools-on-your-path)).
Use a Linux build for the container's CPU (`amd64` or `arm64`), and add it one of two ways:

- Copy it into `data/unshackle/binaries/`, for example `data/unshackle/binaries/shaka-packager`,
  and make it executable. unshackle checks that folder before `PATH`.
- Mount it read-only onto the container's `PATH`, with lines like the commented examples in
  `compose.yaml`:

    ```yaml
    volumes:
      - /usr/local/bin/mp4decrypt:/usr/local/bin/mp4decrypt:ro
    ```

Run `docker compose run --rm unshackle env check` afterwards to confirm unshackle finds them.

The image's FFmpeg is Debian's 5.1 build. Muxing H.266 needs FFmpeg 8.0 or later, so for H.266
put a Linux build of `ffmpeg` and `ffprobe` 8.0 or later in `data/unshackle/binaries/` the same way.

The image includes `git` and an SSH client for service repositories. For an `ssh://` or `git@`
URL, put the key and a `known_hosts` file in `data/.ssh/`, since the container's home is `/data`.
SSH also needs the server to run as `1000:1000`, the only user the image creates. With other
`PUID`/`PGID` values, use an HTTPS URL.

## Authentication on a LAN

The server refuses to start without `serve.api_secret`, and every request, `/api/health`
included, must send it in the `X-Secret-Key` header. Give each person or client their own key
under `serve.users` (see [Authentication](../dev/rest-api/authentication.md)).

The server speaks plain HTTP, so keys cross the network unencrypted. On a network where you do not
trust every device, set `UNSHACKLE_BIND=127.0.0.1` and reach the server through an HTTPS reverse
proxy.

`--no-key` turns authentication off, so anyone who can reach the port can submit downloads.
Use it only with `UNSHACKLE_BIND=127.0.0.1`. To pass it, override the command in `compose.yaml`:

```yaml
    command: ["serve", "--host", "0.0.0.0", "--port", "8786", "--no-key"]
```
