"""Ask a cloud model when Rion is stuck (gem #33, part two). Off by default; you pick the provider.

Works with any OpenAI-compatible chat endpoint (OpenRouter, OpenAI, Groq, Anthropic's
OpenAI-compatible endpoint, or Ollama / llama.cpp on another of your machines). Nothing is sent
automatically: the chat shows an "Ask the cloud" button under an answer Rion couldn't give, and
only the question goes out, never your notes or the rest of the chat.

The API key never goes through the web app or the settings file. Put it in
~/.config/rion/cloud_key (one line, chmod 600), or set RION_CLOUD_KEY for the web app.
A local server without a key (Ollama) works too.
"""
import ipaddress
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

KEY_PATH = Path.home() / ".config" / "rion" / "cloud_key"
DEFAULT = {"enabled": False, "url": "", "model": ""}
SYSTEM = ("A small local assistant called Rion couldn't answer this question, so it is asking you. "
          "Answer accurately and briefly, in under 150 words. If you aren't sure, say so.")


def _private_host(host: str) -> bool:
    if host in ("localhost",) or host.endswith((".local", ".localhost", ".ts.net")):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip in ipaddress.ip_network("100.64.0.0/10")   # Tailscale


def check_url(url: str) -> str:
    """https anywhere; plain http only to this machine or your own network (no key in clear text
    over the internet)."""
    url = url.strip()
    if not url:
        return ""
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password:
        raise ValueError("cloud URL must look like https://host/v1")
    if u.scheme == "http" and not _private_host(u.hostname):
        raise ValueError("plain http is only allowed for your own machines; use https")
    return url.rstrip("/")


def clean_cfg(values: dict | None, old: dict | None = None) -> dict:
    out = dict(DEFAULT, **(old or {}))
    v = values or {}
    if "enabled" in v:
        out["enabled"] = bool(v["enabled"])
    if "url" in v:
        out["url"] = check_url(str(v["url"])[:300])
    if "model" in v:
        m = " ".join(str(v["model"]).split())[:120]
        if any(c in m for c in "\"'<>\\"):
            raise ValueError("model name has odd characters")
        out["model"] = m
    return out


def key() -> str:
    k = os.environ.get("RION_CLOUD_KEY", "").strip()
    if not k:
        try:
            k = KEY_PATH.read_text(encoding="utf-8-sig").strip()
        except OSError:
            k = ""
    return k.splitlines()[0].strip() if k else ""      # one line: a stray second line must not reach a header


def ready(cfg: dict) -> tuple[bool, str]:
    """(usable, why not)."""
    if not cfg.get("enabled"):
        return False, "the cloud fallback is off (Settings -> Answers)"
    if not cfg.get("url") or not cfg.get("model"):
        return False, "set the cloud URL and model in Settings -> Answers"
    if not key() and not _private_host(urlparse(cfg["url"]).hostname or ""):
        return False, f"no API key: put it in {KEY_PATH}"
    return True, ""


def endpoint(url: str) -> str:
    return url if url.endswith("/chat/completions") else url + "/chat/completions"


def ask(cfg: dict, question: str, timeout: float = 60, opener=urllib.request.urlopen) -> dict:
    """-> {"text", "model", "ms"}. Raises RuntimeError with a readable message (never the key)."""
    ok, why = ready(cfg)
    if not ok:
        raise RuntimeError(why)
    q = " ".join(str(question).split())[:2000]
    if not q:
        raise ValueError("empty question")
    body = json.dumps({"model": cfg["model"], "max_tokens": 400, "temperature": 0.2,
                       "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]})
    headers = {"Content-Type": "application/json", "User-Agent": "rion-local"}
    req = urllib.request.Request(endpoint(cfg["url"]), data=body.encode("utf-8"), headers=headers, method="POST")
    k = key()
    if k:
        # unredirected: if the provider redirects, the key is not sent on to wherever it points
        req.add_unredirected_header("Authorization", f"Bearer {k}")
    t0 = time.time()
    try:
        with opener(req, timeout=timeout) as r:
            data = json.loads(r.read(2_000_000).decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read(20_000)).get("error", "")
            detail = detail.get("message", "") if isinstance(detail, dict) else str(detail)
        except Exception:               # noqa: BLE001
            pass
        if k and detail:
            detail = detail.replace(k, "[key]")         # some providers echo the key they rejected
        raise RuntimeError(f"the cloud model said {e.code}" + (f": {detail[:200]}" if detail else "")) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RuntimeError(f"couldn't reach {urlparse(cfg['url']).hostname}: {getattr(e, 'reason', e)}") from None
    except ValueError:
        raise RuntimeError("the cloud model sent something that isn't JSON") from None
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("the cloud model's reply had no answer in it") from None
    if isinstance(text, list):          # some providers send content parts
        text = "".join(str(p.get("text") or "") for p in text if isinstance(p, dict))
    text = str(text or "").strip()      # null content (a refusal, or all of it spent on reasoning)
    if not text:
        raise RuntimeError("the cloud model sent an empty answer")
    return {"text": text, "model": str(data.get("model") or cfg["model"]),
            "ms": int((time.time() - t0) * 1000)}
