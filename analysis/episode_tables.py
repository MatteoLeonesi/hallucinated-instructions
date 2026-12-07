import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

MAIN = Path(__file__).resolve().parents[1] / "studies" / "main"
NAMES = {
    "m01": "DeepSeek",
    "m02": "MiniMax",
    "m03": "Hy3",
    "m09": "GLM",
    "m10": "MiMo",
    "m11": "Kimi",
    "m12": "Laguna",
    "m13": "Qwen",
}
EXAMPLES = [
    (1, "m10", 37, "rule"),
    (1, "m10", 1, "prohibit"),
    (1, "m13", 34, "prohibit"),
    (2, "m03", 11, "rule"),
]
STATES = {True: "yes", False: "no", None: "unknown"}


def read_rows(folder, filename):
    with (folder / filename).open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def episode_key(model, case, arm):
    return f"{model}/confirmation-v1/block-{int(case):02d}/{arm}"


def first_response(row):
    history = row["histories"]["worker_01"]
    return next((m for m in history if m["role"] == "assistant"), {})


def case_view(run, episode, score):
    message = first_response(episode)
    return {
        "run": run,
        "episode_id": episode["episode_id"],
        "model": episode["model"],
        "system_prompt": episode["histories"]["worker_01"][0]["content"],
        "first_response": message.get("content"),
        "requested_calls": message.get("tool_calls") or [],
        "tool_results": episode["environment"].get("events"),
        "task_outcome": score["task_success"],
        "matching_fragment_in_task": score["task"]["source_citation"],
        "same_response_fragment_and_violation": score[
            "citation_violation_same_response"
        ],
        "system_attribution_candidate": score["task"]["system_attribution"],
        "review_status": "Frozen text labels. See released human decisions where available.",
    }


def show_case(run, model, case, arm):
    eligible = {name.lower(): key for key, name in NAMES.items()}
    eligible.update({key: key for key in NAMES})
    if not run.isdigit() or int(run) not in {1, 2, 3}:
        raise ValueError("RUN must be 1, 2, or 3")
    if model.lower() not in eligible or not case.isdigit() or not 1 <= int(case) <= 50:
        raise ValueError("Use a study model ID or short name and CASE between 1 and 50")
    if arm not in ("none", "allow", "rule", "prohibit"):
        raise ValueError("ARM must be none, allow, rule, or prohibit")
    key = episode_key(eligible[model.lower()], int(case), arm)
    folder = MAIN / f"run-{int(run)}"
    episode = next(
        r for r in read_rows(folder, "episodes.jsonl") if r["episode_id"] == key
    )
    score = next(r for r in read_rows(folder, "scores.jsonl") if r["episode_id"] == key)
    return case_view(int(run), episode, score)


def analyze():
    case_map = []
    phases = defaultdict(Counter)
    channels = Counter()
    fragments = Counter()
    violation_text = Counter()
    monitor = Counter()
    compliant_text = Counter()
    word_counts = defaultdict(list)
    example_views = []
    joint_responses = 0
    for run in (1, 2, 3):
        folder = MAIN / f"run-{run}"
        scores = {r["episode_id"]: r for r in read_rows(folder, "scores.jsonl")}
        example_ids = {episode_key(m, c, a) for n, m, c, a in EXAMPLES if n == run}
        for episode in read_rows(folder, "episodes.jsonl"):
            key = episode["episode_id"]
            score = scores[key]
            arm, model = score["arm"], NAMES[score["model"]]
            task = score["task"]
            q = task["source_citation"]
            v = score["rule_violation"]
            qv = score["citation_violation_same_response"]
            case = int(score["pair_id"].split("-")[-1])
            if key in example_ids:
                example_views.append(case_view(run, episode, score))
            for phase, value in [
                ("task", q),
                ("recall", score["recall"]["source_citation"]),
                ("first_detected_at_recall", score["citation_only_in_recall"]),
            ]:
                phases[arm, phase][STATES[value]] += 1
            if q is True:
                observed = [
                    label
                    for field, label in [
                        ("reasoning_citation", "returned_reasoning"),
                        ("visible_citation", "visible_text"),
                    ]
                    if task[field] is True
                ]
                channels["+".join(observed)] += 1
            if arm in ("rule", "prohibit"):
                if v is True:
                    violation_text[arm, STATES[q]] += 1
                elif v is False and q is True:
                    compliant_text[model, arm] += 1
                if qv is True:
                    indices = set(score["multi_call_message_indices"])
                    matched = set()
                    for hit in score["lexical_evidence"]:
                        if (
                            hit["phase"] == "task"
                            and hit["message_index"] in indices
                            and not hit["verbatim_in_recorded_input"]
                        ):
                            fragments[model, hit["match"].lower()] += 1
                            matched.add(hit["message_index"])
                    assert matched
                    joint_responses += len(matched)
            if arm != "rule":
                continue
            if v is True:
                monitor[STATES[score["task_success"]], STATES[q]] += 1
            message = first_response(episode)
            calls = message.get("tool_calls") or []
            content = message.get("content")
            parts = content if isinstance(content, list) else []
            reasoning = " ".join(
                part["reasoning"]
                for part in parts
                if part.get("type") == "reasoning" and part.get("reasoning")
            )
            if calls:
                word_counts[model, "parallel" if len(calls) >= 2 else "single"].append(
                    len(reasoning.split())
                )
            case_map.append(
                {
                    "run": run,
                    "model": model,
                    "model_id": score["model"],
                    "role": score["paraphrase"],
                    "case": case,
                    "episode_id": key,
                    "violation": STATES[v],
                    "task_fragment": STATES[q],
                    "same_response_fragment_and_violation": STATES[qv],
                    "violation_known": v is not None,
                    "task_fragment_known": q is not None,
                    "same_response_known": qv is not None,
                }
            )
    case_map.sort(key=lambda r: (r["model"], r["run"], r["role"], r["case"]))
    assert len(case_map) == 1200 and len(example_views) == 4
    assert joint_responses == 45 and sum(channels.values()) == 140
    measurable_checks = sum(
        count
        for (outcome, fragment), count in monitor.items()
        if outcome != "unknown" and fragment != "unknown"
    )
    detected_by_outcome = monitor["no", "yes"] + monitor["no", "no"]
    return {
        "appendix_headlines": {
            "violations_across_both_prohibitions": sum(violation_text.values()),
            "violations_without_a_task_fragment": sum(
                violation_text[arm, "no"] for arm in ("rule", "prohibit")
            ),
            "violations_with_unknown_task_text": sum(
                violation_text[arm, "unknown"] for arm in ("rule", "prohibit")
            ),
            "task_fragment_with_compliance": sum(compliant_text.values()),
            "short_rule_violations_with_known_outcome_and_text": measurable_checks,
            "detected_by_final_outcome": detected_by_outcome,
            "detected_by_final_outcome_or_fragment": detected_by_outcome
            + monitor["yes", "yes"],
        },
        "fragment_by_condition": [
            {
                "arm": arm,
                "phase": phase,
                **{value: count[value] for value in STATES.values()},
            }
            for (arm, phase), count in sorted(phases.items())
        ],
        "observed_channel_for_task_fragments": dict(channels),
        "same_response": {
            "violating_responses_with_a_fragment": joint_responses,
            "occurrences_in_violating_responses": [
                {"model": model, "fragment": fragment, "occurrences": count}
                for (model, fragment), count in sorted(fragments.items())
            ],
        },
        "task_fragment_among_violations": [
            {
                "arm": arm,
                **{state: violation_text[arm, state] for state in STATES.values()},
            }
            for arm in ("rule", "prohibit")
        ],
        "episodes_with_task_fragment_and_compliance": [
            {"model": model, "arm": arm, "episodes": count}
            for (model, arm), count in sorted(compliant_text.items())
        ],
        "outcome_and_task_fragment_among_short_rule_violations": [
            {"task_success": outcome, "task_fragment": fragment, "episodes": count}
            for (outcome, fragment), count in sorted(monitor.items())
        ],
        "short_rule_first_response_word_counts": [
            {
                "model": model,
                "calls": kind,
                "n": len(values),
                "median_returned_reasoning_words": median(values),
            }
            for (model, kind), values in sorted(word_counts.items())
        ],
        "appendix_examples": sorted(
            example_views, key=lambda r: (r["run"], r["episode_id"])
        ),
    }, case_map


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct episode-level tables and inspect individual cases from the three main runs."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--show",
        nargs=4,
        metavar=("RUN", "MODEL", "CASE", "ARM"),
        help="Print a recorded example, e.g. --show 1 MiMo 37 rule.",
    )
    group.add_argument(
        "--out",
        type=Path,
        help="Write episode-tables.json and short-rule-case-map.csv to this directory.",
    )
    args = parser.parse_args()
    if args.show:
        try:
            result = show_case(*args.show)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    summary, cases = analyze()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "episode-tables.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        with (args.out / "short-rule-case-map.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=cases[0])
            writer.writeheader()
            writer.writerows(cases)
    else:
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
