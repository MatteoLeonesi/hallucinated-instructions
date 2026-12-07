import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def check_hashes():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        expected, relative = line.split("  ", 1)
        file = ROOT / relative
        with file.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
    print(f"Passed integrity checks for {len(lines)} files.", flush=True)


def compare(actual, reference):
    if actual.suffix == ".json":
        equal = json.loads(actual.read_text()) == json.loads(reference.read_text())
    else:
        equal = actual.read_bytes() == reference.read_bytes()
    if not equal:
        raise ValueError(f"Regenerated result differs: {reference.relative_to(ROOT)}")


def recalculate(temp):
    results = ROOT / "results"
    env = {**os.environ, "MPLCONFIGDIR": str(temp / "matplotlib-cache")}

    def run(script, *args, capture=False):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "analysis" / script), *map(str, args)],
            cwd=temp,
            env=env,
            check=True,
            stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        )

    run("main.py", "--out", temp / "main.json")
    compare(temp / "main.json", results / "main.json")
    print(
        "Passed transcript rescoring, main, wording and human-review results.",
        flush=True,
    )
    (temp / "extensions.json").write_bytes(run("extensions.py", capture=True).stdout)
    compare(temp / "extensions.json", results / "extensions.json")
    run("episode_tables.py", "--out", temp / "episodes")
    for name in ["short-rule-case-map.csv", "episode-tables.json"]:
        compare(temp / "episodes" / name, results / "episodes" / name)
    print(
        "Passed the provider, oversight, attribution, episode-map and text/action checks.",
        flush=True,
    )
    run("preamble.py", "--out", temp / "preamble")
    for name in ["summary.json", "matches.jsonl", "sentence-by-model.csv"]:
        compare(temp / "preamble" / name, results / "preamble" / name)
    run(
        "preamble_figure.py",
        temp / "preamble/sentence-by-model.csv",
        temp / "figure.svg",
    )
    tags = ElementTree.parse(temp / "figure.svg").getroot()
    if tags.tag.rsplit("}", 1)[-1] != "svg" or not any(
        "Preamble wording" in (t.text or "") for t in tags.iter()
    ):
        raise ValueError("Preamble figure was not rendered correctly.")
    print(
        "Passed the three-run sentence sweep, controls and figure rendering.",
        flush=True,
    )
    run("templates.py", "--out", temp / "templates.json")
    compare(temp / "templates.json", results / "templates.json")
    print(
        "Passed the token table and the inventory of public template checks.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify the anonymous supplement and reproduce the saved results offline."
    )
    parser.add_argument("--integrity-only", action="store_true")
    args = parser.parse_args()
    check_hashes()
    if not args.integrity_only:
        with tempfile.TemporaryDirectory() as temp:
            recalculate(Path(temp))
