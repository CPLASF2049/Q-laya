"""Download one remote file via SFTP using the same env/credentials as remote.py."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, r"E:\desktop\project\Q-laya\tools")
from remote import connect  # noqa: E402

remote = sys.argv[1]
local = Path(sys.argv[2])
local.parent.mkdir(parents=True, exist_ok=True)
with connect() as client:
    with client.open_sftp() as sftp:
        sftp.get(remote, str(local))
print("DOWNLOADED", remote, "->", local, local.stat().st_size, flush=True)
