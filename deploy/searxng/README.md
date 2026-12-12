# Self-hosted SearXNG (web research backend)

RION's Deep Research tab can research the **live web**, not just the vault. The
retrieval layer is a self-hosted [SearXNG](https://github.com/searxng/searxng)
metasearch instance (the same setup PewDiePie uses) — it aggregates results from
many engines, with no API key, no tracking, and no rate limits.

## One-time setup

1. Set a real secret key in `settings.yml` (replace the placeholder):

   ```bash
   openssl rand -hex 32
   ```

   Paste the output as `server.secret_key`.

2. Start it (needs Docker):

   ```bash
   cd deploy/searxng
   docker compose up -d
   ```

3. Verify the JSON API works:

   ```bash
   curl "http://localhost:8892/search?q=test&format=json" | head
   ```

   You should get JSON with a `results` array. If you get HTML or a 403,
   re-check `search.formats` includes `json` and `limiter: false`.

## Point RION at it

Rion reads the `RION_SEARX_URL` env var (default `http://127.0.0.1:8892`, which is what the
compose file publishes, on this machine only). To use a different host/port:

```bash
# Windows (PowerShell)
$env:RION_SEARX_URL = "http://127.0.0.1:8892"

# macOS / Linux
export RION_SEARX_URL="http://127.0.0.1:8892"
```

Keep it bound to `127.0.0.1`: `limiter: false` means anyone who can reach the port can use it
as a free search proxy, and Docker's published ports skip the host firewall.

Then launch the GUI server as usual. In the Deep Research tab, pick **Web** or
**Both** from the source dropdown.

## How it's used

`cycle61_gui_server.py` calls `GET {SEARXNG_URL}/search?format=json` per
sub-query (`_web_search`), dedupes URLs, then fetches and extracts readable text
from the top pages (`_fetch_page_text`) before assembling a cited report.

## Stop / update

```bash
docker compose down          # stop
docker compose pull && docker compose up -d   # update
```
