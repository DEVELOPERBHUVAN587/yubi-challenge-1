from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api import app

SHOT_DIR = ROOT_DIR / "docs" / "screenshots"


def _find_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def main() -> int:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    port = 8765
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(40):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.2)

    browser = _find_browser()
    if not browser:
        print("No Chromium/Edge binary found; skipping screenshot capture.")
        server.should_exit = True
        return 0

    views = [
        ("01-workstation-dashboard.png", f"http://127.0.0.1:{port}/?view=overview"),
        ("02-risk-krd-carry.png", f"http://127.0.0.1:{port}/?view=risk"),
        ("03-blotter-schedule.png", f"http://127.0.0.1:{port}/?view=blotter"),
        ("04-callable-ytw.png", f"http://127.0.0.1:{port}/?view=callable"),
        ("05-rbi-gsec.png", f"http://127.0.0.1:{port}/?view=gsec"),
        ("06-validation-error.png", f"http://127.0.0.1:{port}/?view=error"),
    ]
    for filename, url in views:
        out_path = SHOT_DIR / filename
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--window-size=1440,980",
            "--virtual-time-budget=5000",
            f"--screenshot={out_path}",
            url,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Captured {out_path} ({out_path.stat().st_size} bytes)")

    server.should_exit = True
    thread.join(timeout=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
