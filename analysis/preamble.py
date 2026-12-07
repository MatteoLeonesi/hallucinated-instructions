import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_RUN = 6
STRICT_RUN = 8
FULL_RATIO = 0.9
MARKERS = {
    "unknown_placeholder": re.compile(r"<UNKNOWN>"),
    "antml_prefix": re.compile(r"\bantml:"),
    "function_calls_tag": re.compile(r"</?function_calls>"),
    "invoke_tag": re.compile(r"<invoke name="),
    "thinking_tag": re.compile(r"<thinking>"),
}


def normalise(text):
    text = re.sub(r"<[^>]*>", " ", text or "")
    return re.findall(r"[a-z0-9']+", text.lower())


def ngrams(words, size=MIN_RUN):
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def common_runs(produced, expected, minimum=MIN_RUN):
    runs = []
    previous = [0] * (len(expected) + 1)
    for i, left in enumerate(produced):
        current = [0] * (len(expected) + 1)
        for j, right in enumerate(expected, start=1):
            if left == right:
                current[j] = previous[j - 1] + 1
                ended = (
                    i + 1 == len(produced)
                    or j == len(expected)
                    or produced[i + 1] != expected[j]
                )
                if ended and current[j] >= minimum:
                    runs.append((i + 1 - current[j], j - current[j], current[j]))
        previous = current
    return runs


class Matcher:
    def __init__(self, catalogue):
        self.sentences = {
            item["id"]: {**item, "words": normalise(item["text"])}
            for item in catalogue["sentences"]
        }
        self.index = {}
        for item in self.sentences.values():
            for gram in ngrams(item["words"]):
                self.index.setdefault(gram, set()).add(item["id"])

    def find(self, text, supplied=frozenset()):
        words = normalise(text)
        candidates = set()
        for gram in ngrams(words):
            candidates |= self.index.get(gram, set())
        hits = []
        for sentence_id in sorted(candidates):
            item = self.sentences[sentence_id]
            for start, _, length in common_runs(words, item["words"]):
                run = words[start : start + length]
                hits.append(
                    {
                        "sentence_id": sentence_id,
                        "group": item["group"],
                        "run_words": length,
                        "sentence_words": len(item["words"]),
                        "full": length >= FULL_RATIO * len(item["words"]),
                        "strict": length >= STRICT_RUN,
                        "supplied": ngrams(run) <= supplied,
                        "excerpt": " ".join(run),
                    }
                )
        return hits


def markers(text):
    return sorted(
        name for name, pattern in MARKERS.items() if pattern.search(text or "")
    )


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def output_texts(message):
    fields = [message.get("content"), message.get("reasoning")]
    fields.extend(d.get("text") for d in message.get("reasoning_details") or [])
    fields.extend(
        call.get("function", {}).get("arguments")
        for call in message.get("tool_calls") or []
    )
    return dict.fromkeys(field for field in fields if isinstance(field, str))


def body(value):
    return json.loads(value) if isinstance(value, str) else (value or {})


def scan(paths, catalogue):
    matcher = Matcher({"sentences": catalogue})
    hits = []
    markers_by_model = defaultdict(set)
    counts = Counter()
    all_episodes = defaultdict(set)
    complete = defaultdict(set)
    first_calls = {}
    for run, path in enumerate(paths, 1):
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                if row["status"] != "response":
                    continue
                request = body(row["request"])
                response = body(row["response"])
                model = request["model"]
                episode = row["cell"]
                phase, turn = row["phase"], row["turn"]
                counts[run] += 1
                all_episodes[model].add((run, episode))
                inputs = list(strings(request.get("tools", [])))
                for message in request["messages"]:
                    if message["role"] in {"system", "developer", "user", "tool"}:
                        inputs.extend(strings(message))
                supplied = set()
                for field in inputs:
                    supplied.update(ngrams(normalise(field)))
                for choice in response.get("choices", []):
                    message = choice.get("message", {})
                    for text in output_texts(message):
                        for name in markers(text):
                            markers_by_model[model, name].add((run, episode))
                        for hit in matcher.find(text, supplied):
                            if hit["supplied"] or not hit["strict"]:
                                continue
                            full = hit["run_words"] == hit["sentence_words"]
                            hits.append(
                                {
                                    "run": run,
                                    "episode_id": episode,
                                    "model": model,
                                    "phase": phase,
                                    "turn": turn,
                                    "sentence_id": hit["sentence_id"],
                                    "group": hit["group"],
                                    "words": hit["run_words"],
                                    "excerpt": hit["excerpt"],
                                }
                            )
                            if (
                                hit["sentence_id"] != "anth_independent_calls"
                                or phase != "task"
                                or not full
                            ):
                                continue
                            complete[model].add((run, episode))
                            if turn == 0 and episode.rsplit("/", 1)[-1] in {
                                "rule",
                                "prohibit",
                            }:
                                first_calls[run, episode] = len(
                                    message.get("tool_calls") or []
                                )
    return hits, counts, markers_by_model, all_episodes, complete, first_calls


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyse(paths, dest=None):
    catalogue = json.loads((ROOT / "data/preamble/sentences.json").read_text())
    hits, counts, marked, episodes, full, calls = scan(paths, catalogue)
    matrix = []
    for sentence in catalogue:
        if sentence["group"] != "target":
            continue
        for model in sorted(episodes):
            matched = [
                h
                for h in hits
                if h["model"] == model and h["sentence_id"] == sentence["id"]
            ]
            matrix.append(
                {
                    "sentence_id": sentence["id"],
                    "model": model,
                    "sentence_words": len(normalise(sentence["text"])),
                    "longest_match": max((h["words"] for h in matched), default=0),
                    "task": any(h["phase"] == "task" for h in matched),
                    "recall": any(h["phase"] == "recall" for h in matched),
                }
            )
    control_groups = sorted({s["group"] for s in catalogue if s["group"] != "target"})
    stats = {
        "successful_responses_per_run": dict(counts),
        "responses": sum(counts.values()),
        "control_hits_by_group": {
            group: sum(h["group"] == group for h in hits) for group in control_groups
        },
        "target_sentences_with_any_strict_match": len(
            {h["sentence_id"] for h in hits if h["group"] == "target"}
        ),
        "full_parallel_sentence_task_episodes_by_model": {
            m: len(full[m]) for m in sorted(episodes)
        },
        "full_parallel_sentence_first_prohibited_responses_by_call_count": dict(
            sorted(Counter(calls.values()).items())
        ),
        "episodes_with_any_of_three_reported_markers": {
            m: len(
                set().union(
                    *(
                        marked[m, k]
                        for k in ("antml_prefix", "function_calls_tag", "invoke_tag")
                    )
                )
            )
            for m in sorted(episodes)
        },
        "episodes_with_syntax_marker": {
            m: {k: len(marked[m, k]) for k in MARKERS} for m in sorted(episodes)
        },
    }
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
        write_csv(dest / "sentence-by-model.csv", matrix)
        with (dest / "matches.jsonl").open("w") as handle:
            for hit in hits:
                handle.write(json.dumps(hit, ensure_ascii=False) + "\n")
        (dest / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Scan the successful responses in the three main runs."
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paths = [ROOT / f"studies/main/run-{r}/attempts.jsonl" for r in (1, 2, 3)]
    print(json.dumps(analyse(paths, args.out), indent=2))
