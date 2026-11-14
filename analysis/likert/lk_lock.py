"""
lk_lock.py -- record the SHA-256 of prereg_likert.md (and optionally other files) with a timestamp.   NO API CALLS.

    .venv\\Scripts\\python.exe analysis\\likert\\lk_lock.py "<note>" [extra files ...]

Appends one entry to analysis/likert/prereg_likert.lock.json (a list; earlier entries are never changed).  This is the
"commit" of the pre-registration: the project folder is not a git repository.
"""
import hashlib
import json
import os
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = os.path.join(HERE, "prereg_likert.lock.json")


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    note = sys.argv[1] if len(sys.argv) > 1 else ""
    files = ["prereg_likert.md"] + sys.argv[2:]
    hist = json.load(open(LOCK, encoding="utf-8")) if os.path.exists(LOCK) else []
    entry = {"at": datetime.now().astimezone().isoformat(timespec="seconds"), "note": note,
             "sha256": {f: sha256(os.path.join(HERE, f)) for f in files}}
    hist.append(entry)
    tmp = LOCK + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(hist, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, LOCK)
    print(json.dumps(entry, indent=1))


if __name__ == "__main__":
    main()
