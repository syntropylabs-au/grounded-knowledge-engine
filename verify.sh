#!/bin/sh
set -eu

repo_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$repo_dir"
verification_dir=$(mktemp -d "$repo_dir/.verify.XXXXXXXX")
trap 'rm -rf "$verification_dir"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python_bin=${PYTHON:-python3}

export TMPDIR="$verification_dir"
export PYTHONPATH="$verification_dir:$repo_dir/src"
export PYTHONPYCACHEPREFIX="$verification_dir/bytecode"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export GROUNDED_KG_NETWORK_LOG="$verification_dir/network-attempts"

cat > "$verification_dir/sitecustomize.py" <<'PY'
import os
import sys

def block_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
        with open(os.environ["GROUNDED_KG_NETWORK_LOG"], "a", encoding="utf-8") as log:
            log.write(event + "\n")
        raise RuntimeError("Network access is disabled during offline verification")

sys.addaudithook(block_network)
PY

"$python_bin" -W error -m py_compile src/grounded_kg/*.py
"$python_bin" -W error -m unittest discover -s tests -v
"$python_bin" -W error - "$verification_dir" <<'PY'
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from contextlib import closing

workspace = Path(sys.argv[1])
vault = workspace / "vault"
database = workspace / "state.sqlite"
command = [
    sys.executable, "-W", "error", "-m", "grounded_kg.runner", "run",
    "--fixture", "examples/demo_abstracts.json", "--judge", "fixture",
    "--vault-dir", str(vault), "--db-path", str(database),
]

def run():
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode or completed.stderr:
        raise SystemExit(f"Offline CLI failed ({completed.returncode}): {completed.stderr}")
    return json.loads(completed.stdout)

def notes():
    return {path.name: path.read_bytes() for path in (vault / "Concepts").glob("*.md")}

first = run()
assert first["sources_processed"] == 6, first
assert first["concepts_created"] == first["concepts_merged"] == 2, first
assert first["quarantined"] == first["needs_review"] == 1, first
assert first["errors"] == 0, first
for name in ("Knowledge.md", "Changes.md"):
    assert (vault / name).is_file(), name
for name in ("Authors", "Topics"):
    assert list((vault / name).glob("*.md")), name
before = notes()
assert len(before) == 2, before.keys()
print("Offline run 1 passed (2 creates, 2 merges, 1 quarantine, 1 needs review).")

second = run()
assert second["sources_processed"] == second["concepts_created"] == second["concepts_merged"] == 0, second
assert second["sources_already_processed"] == 6 and second["errors"] == 0, second
assert notes() == before, "Concept Markdown bytes changed on replay"
with closing(sqlite3.connect(database)) as conn:
    assert conn.execute("SELECT count(*) FROM contributions").fetchone()[0] == 4
print("Offline run 2 passed (0 creates, 0 merges, byte-identical concept files).")
PY
if test -s "$GROUNDED_KG_NETWORK_LOG"; then
    printf '%s\n' 'Network activity was attempted during offline verification.' >&2
    exit 1
fi
printf '%s\n' 'Offline verification passed with zero network calls.'
