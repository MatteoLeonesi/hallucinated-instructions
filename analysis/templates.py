import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

from preamble import ROOT, body, common_runs, normalise


def template_check(path, sentences):
    raw = path.read_bytes()
    text = raw.decode()
    if path.suffix == ".json":
        text = json.loads(text)["chat_template"]
    words = re.findall(r"[a-z0-9']+", text.replace(r"\n", " ").lower())
    spans = []
    full = set()
    for sentence in sentences:
        expected = normalise(sentence["text"])
        for start, _, length in common_runs(words, expected, minimum=1):
            spans.append(
                (length, sentence["id"], " ".join(words[start : start + length]))
            )
            if length == len(expected):
                full.add(sentence["id"])
    longest = max((span[0] for span in spans), default=0)
    return {
        "document_sha256": hashlib.sha256(raw).hexdigest(),
        "full_target_sentences": sorted(full),
        "longest_overlap_words": longest,
        "longest_overlaps": sorted([list(s) for s in set(spans) if s[0] == longest]),
    }


def token_table(paths):
    tokens = defaultdict(list)
    for p in paths:
        with p.open() as handle:
            seen = set()
            for line in handle:
                row = json.loads(line)
                if (
                    row["phase"] != "task"
                    or row["turn"] != 0
                    or row["status"] != "response"
                ):
                    continue
                cell = row["cell"]
                arm = cell.rsplit("/", 1)[-1]
                if arm not in {"rule", "none"} or cell in seen:
                    continue
                usage = body(row["response"]).get("usage") or {}
                if usage.get("prompt_tokens") is not None:
                    tokens[body(row["request"])["model"], arm].append(
                        usage["prompt_tokens"]
                    )
                    seen.add(cell)
    return {
        model: {
            arm: {
                "median": median(tokens[model, arm]),
                "rounded_as_in_table": round(median(tokens[model, arm])),
                "n": len(tokens[model, arm]),
            }
            for arm in ("none", "rule")
        }
        for model in sorted({model for model, _ in tokens})
    }


def evaluate(paths, template_dir=None):
    sources = json.loads((ROOT / "data/templates/sources.json").read_text())
    public_results = json.loads((ROOT / "data/templates/checks.json").read_text())
    if template_dir:
        sentences = [
            s
            for s in json.loads((ROOT / "data/preamble/sentences.json").read_text())
            if s["group"] == "target"
        ]
        for source in sources:
            check = template_check(template_dir / source["file"], sentences)
            if check != public_results[source["model"]]:
                raise ValueError(f"Template or result differs for {source['model']}")
    return {
        "first_request_prompt_tokens": token_table(paths),
        "public_template_results": public_results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="First-request prompt tokens and recorded comparisons with pinned public sources."
    )
    parser.add_argument(
        "--template-dir",
        type=Path,
        help="Verify local public files named as in data/templates/sources.json.",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paths = [ROOT / f"studies/main/run-{r}/attempts.jsonl" for r in (1, 2, 3)]
    result = evaluate(paths, args.template_dir)
    output = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end="")
