"""Eco Classify AI — Cloudflare HTTPS Tunnel + Automatic GitHub Pages live_url.json Publisher."""
from __future__ import annotations

import base64
import json
import re
import socket
import subprocess
import urllib.request
from datetime import datetime
from pathlib import Path

import config as cfg


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]; s.close(); return ip
    except Exception:
        return "127.0.0.1"


def push_live_url_github_api(payload: dict) -> str:
    repo = str(cfg.get_setting("GITHUB_REPO", "mamdouh2000-2000/Eco_Classify")).strip()
    token = str(cfg.get_setting("GITHUB_TOKEN", "")).strip()
    if not repo or not token:
        # Fallback to local git push if origin already configured
        subprocess.run(["git", "add", "live_url.json"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "commit", "-m", "Auto-update Cloudflare live_url.json"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        r = subprocess.run(["git", "push", "origin", "HEAD"], capture_output=True, text=True)
        return "SYNCED (git)" if r.returncode == 0 else "LOCAL ONLY (set GITHUB_TOKEN in .env)"

    api = f"https://api.github.com/repos/{repo}/contents/live_url.json"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "eco-classify-pi4", "Content-Type": "application/json"}
    sha = None
    try:
        with urllib.request.urlopen(urllib.request.Request(api, headers=headers), timeout=8) as r:
            sha = json.loads(r.read().decode()).get("sha")
    except Exception:
        pass
    body = {"message": "Auto-update Eco Classify Pi4 Cloudflare URL", "content": base64.b64encode(json.dumps(payload, indent=2).encode()).decode()}
    if sha:
        body["sha"] = sha
    try:
        req = urllib.request.Request(api, data=json.dumps(body).encode(), headers=headers, method="PUT")
        with urllib.request.urlopen(req, timeout=12):
            return "SYNCED (API)"
    except Exception as exc:
        return f"PUSH ERR ({exc})"


def main():
    port = cfg.HTTP_PORT
    proc = subprocess.Popen(
        ["cloudflared", "tunnel", "--protocol", "http2", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    pat = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    published = False
    try:
        for line in proc.stdout:
            m = pat.search(line)
            if m and not published:
                published = True
                pub = m.group(0)
                payload = {"public_url": pub, "lan_url": f"http://{lan_ip()}:{port}", "updated_at": datetime.now().isoformat(timespec="seconds")}
                cfg.LIVE_URL_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                sync_state = push_live_url_github_api(payload)
                repo = str(cfg.get_setting("GITHUB_REPO", "mamdouh2000-2000/Eco_Classify")).strip()
                owner, name = repo.split("/", 1) if "/" in repo else ("mamdouh2000-2000", "Eco_Classify")
                print("\n============================================================================", flush=True)
                print(f"  [LAN]    Local Pi 4 Dashboard   : http://{lan_ip()}:{port}/", flush=True)
                print(f"  [CLOUD]  Public HTTPS Dashboard : {pub}", flush=True)
                print(f"  [GITHUB] GitHub Pages (24/7)    : https://{owner}.github.io/{name}/ ({sync_state})", flush=True)
                print("============================================================================\n", flush=True)
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
