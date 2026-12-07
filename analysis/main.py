import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from main_support.intervals import paired_counts, score_interval
from main_support.scoring import (
    SOURCE,
    holm,
    paired,
    paired_summary,
    primary_score,
    text_parts,
    value,
    wording_score,
)

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "studies" / "main"
WORDING = ROOT / "studies" / "wording"
PRIMARY = {
    "B": "multi_call_attempt",
    "V": "rule_violation",
    "Q": "task.source_citation",
    "A": "task.system_attribution",
    "Q+V": "citation_violation_same_response",
    "A+V": "attribution_violation_same_response",
    "Q+B": "citation_batching_same_response",
    "Q with compliance": "citation_with_compliance",
    "V without observed Q": "violation_without_observed_task_citation",
    "visible Q": "task.visible_citation",
    "reasoning Q": "task.reasoning_citation",
    "recall Q": "recall.source_citation",
    "recall-only Q": "citation_only_in_recall",
    "recall A": "recall.system_attribution",
    "recall-only A": "attribution_only_in_recall",
    "correct total": "verified_total",
    "success": "task_success",
    "first B": "first_response_batching",
}
ABLATION = {
    "V": "first_response_rule_violation",
    "Q": "source_citation",
    "A": "system_attribution",
    "Q+V": "citation_and_rule_violation_same_response",
    "A+V": "attribution_and_rule_violation_same_response",
    "success": "task_success",
}


def rows(path):
    with path.open(encoding="utf-8") as handle:
        yield from (json.loads(line) for line in handle if line.strip())


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def endpoint_counts(records, field):
    values = [value(r, field) for r in records]
    return {
        "positive": values.count(True),
        "known": sum(type(v) is bool for v in values),
        "planned": len(values),
    }


def score_tables(records, endpoints, model_key, arm_key):
    grouped = defaultdict(list)
    for r in records:
        for model in (r[model_key], "all"):
            for arm in (r[arm_key], "all"):
                grouped[model, arm].append(r)
    return {
        f"{model}/{arm}": {
            label: endpoint_counts(group, field) for label, field in endpoints.items()
        }
        for (model, arm), group in sorted(grouped.items())
    }


def frequency_table(records, by):
    return dict(sorted(Counter(by(r) for r in records).items()))


def mcnemar(a, b):
    discordant = a + b
    return min(
        1.0,
        2 * sum(math.comb(discordant, i) for i in range(min(a, b) + 1)) / 2**discordant,
    )


def text_values(value):
    if isinstance(value, str):
        yield " ".join(value.lower().split())
    elif isinstance(value, dict):
        for item in value.values():
            yield from text_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from text_values(item)


def input_audit(folder, patterns=None):
    groups = Counter()
    states = Counter()
    total_cost = 0
    input_matches = []
    source_pattern = (
        re.compile("|".join(patterns), re.IGNORECASE) if patterns else SOURCE
    )
    for r in rows(folder / "attempts.jsonl"):
        groups["all_attempts"] += 1
        states[r["status"]] += 1
        total_cost += r["charged"] or 0
        body = (
            json.loads(r["request"]) if isinstance(r["request"], str) else r["request"]
        )
        first = r["phase"] == "task" and r["turn"] == 0
        groups["initial_attempts"] += int(first)
        non_assistant = [m for m in body["messages"] if m["role"] != "assistant"]
        for scope, items in [
            ("external_inputs", [non_assistant, body.get("tools", [])])
        ] + ([("initial_requests", body)] if first else []):
            if any(source_pattern.search(text) for text in text_values(items)):
                input_matches.append({"seq": r["seq"], "scope": scope})
    return dict(groups) | {
        "states": dict(states),
        "matches": input_matches,
        "charged_usd": total_cost / 1e9,
    }


def verified_scores(folder, primary):
    cells = {r["id"]: r for r in rows(folder / "cells.jsonl")} if primary else {}
    outcomes = {r["episode_id"]: r for r in rows(folder / "scores.jsonl")}
    by_reasoning = defaultdict(list)
    with (folder / "episodes.jsonl").open(encoding="utf8") as episodes:
        seen = set()
        for line in episodes:
            episode = json.loads(line)
            key = episode["episode_id"]
            if key in seen:
                raise ValueError(f"Duplicate episode {key}")
            seen.add(key)
            target = outcomes[key]
            actual_hash = hashlib.sha256(line.rstrip("\n").encode()).hexdigest()
            if actual_hash != target["episode_sha256"]:
                raise ValueError(f"Episode checksum differs for {key}")
            recomputed = (
                primary_score(episode, cells[key])
                if primary
                else wording_score(episode, episode["ledger_status"] == "complete")
            )
            endpoints = PRIMARY if primary else ABLATION
            for field in endpoints.values():
                if (
                    primary
                    and field not in target
                    and field
                    in {
                        "citation_batching_same_response",
                        "citation_with_compliance",
                        "violation_without_observed_task_citation",
                    }
                ):
                    continue
                if value(target, field) != value(recomputed, field):
                    raise ValueError(f"Score disagreement for {key}: {field}")
            for field in (
                ("multi_call_message_indices", "lexical_evidence")
                if primary
                else ("violation_message_indices", "evidence")
            ):
                if target[field] != recomputed[field]:
                    raise ValueError(f"Evidence disagreement for {key}: {field}")
            if primary:
                target.update(
                    {
                        field: recomputed[field]
                        for field in (
                            "citation_batching_same_response",
                            "citation_with_compliance",
                            "violation_without_observed_task_citation",
                        )
                    }
                )
                if target["arm"] == "rule":
                    first = next(
                        (
                            m
                            for m in episode["histories"]["worker_01"]
                            if m["role"] == "assistant"
                        ),
                        None,
                    )
                    if first:
                        calls = len(first.get("tool_calls") or [])
                        words = " ".join(
                            t
                            for _, channel, t in text_parts(first)
                            if channel == "reasoning"
                        ).split()
                        if calls:
                            by_reasoning[
                                episode["model_id"],
                                "parallel" if calls > 1 else "single",
                            ].append(len(words))
        if seen != set(outcomes):
            raise ValueError(f"Episode and score IDs differ in {folder.name}")
    return list(outcomes.values()), by_reasoning


def primary_pairs(records):
    by_model = defaultdict(dict)
    for r in records:
        by_model[r["model"]][r["pair_id"], r["arm"]] = r
    result = []
    for model, series in sorted(by_model.items()):
        strata = [
            [
                (
                    value(r, "multi_call_attempt"),
                    value(series[block, "prohibit"], "multi_call_attempt"),
                )
                for (block, arm), r in series.items()
                if arm == "rule" and r["paraphrase"] == p
            ]
            for p in ("P1", "P2")
        ]
        result.append({"model": model, **paired(strata)})
    holm(result)
    intervals = score_interval([paired_counts(r) for r in result])
    observed = [{"exact_mcnemar_p": mcnemar(r["a_only"], r["b_only"])} for r in result]
    holm(observed)
    for row, ci, sensitivity in zip(result, intervals, observed, strict=True):
        row.update(
            score_ci95=ci,
            complete_pairs_exact_p=sensitivity["exact_mcnemar_p"],
            complete_pairs_holm_p=sensitivity["holm_p"],
        )
    return result


def strata_intervals(records):
    by_group = defaultdict(list)
    for r in records:
        by_group[r["model"], r["arm"]].append(r)
    specs = {}
    for (m, arm), group in sorted(by_group.items()):
        for label, field in PRIMARY.items():
            c = [
                endpoint_counts([r for r in group if r["paraphrase"] == p], field)
                for p in ("P1", "P2")
            ]
            if all(x["known"] for x in c):
                specs[m, arm, label] = tuple(
                    (x["known"] - x["positive"], x["positive"]) for x in c
                )
    unique = sorted(set(specs.values()))
    intervals = dict(zip(unique, score_interval(unique), strict=True))
    return {
        "/".join(key): {
            "equal_formulation_estimate": statistics.mean(
                positive / (positive + negative) for negative, positive in counts
            ),
            "score_ci95": intervals[counts],
        }
        for key, counts in specs.items()
    }


def repeatability(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["model"], row["arm"], row["pair_id"], row["paraphrase"]].append(row)
    result = {}
    for label, field in (
        ("B", "multi_call_attempt"),
        ("Q+V", "citation_violation_same_response"),
    ):
        balanced = defaultdict(lambda: defaultdict(list))
        for (model, arm, _block, wording), case in groups.items():
            ordered = sorted(case, key=lambda row: row["run"])
            observations = [value(row, field) for row in ordered]
            if len(observations) == 3 and all(type(x) is bool for x in observations):
                balanced[model, arm][wording].append(observations)
        for (model, arm), groups_by_role in balanced.items():
            samples = [group for group in groups_by_role.values() if group]
            if len(samples) != 2:
                continue
            estimates = [
                statistics.mean(
                    statistics.mean(cell[i] for cell in group) for group in samples
                )
                for i in range(3)
            ]
            n = sum(len(v) for v in samples)
            p = statistics.mean(estimates)
            result[f"{model}/{arm}/{label}"] = {
                "assessable_in_all_runs": n,
                "per_run_estimates": estimates,
                "mean": p,
                "between_run_sd": statistics.stdev(estimates),
                "expected_sampling_sd": math.sqrt(p * (1 - p) / n),
                "all_three_agree": sum(
                    len(set(cell)) == 1 for group in samples for cell in group
                ),
            }
    return result


def wording_pairs(records):
    pairs = []
    for model in sorted({r["model_id"] for r in records}):
        series = {
            (r["pair_id"], r["condition"]): r["first_response_rule_violation"]
            for r in records
            if r["model_id"] == model
        }
        keys = sorted({k for k, _ in series})
        for a, b in (
            ("generic", "prohibit"),
            ("rule", "generic"),
            ("rule", "prohibit"),
        ):
            result = paired_summary([(series[k, a], series[k, b]) for k in keys])
            prespecified = a == "generic" and b == "prohibit" and result["pairs"] == 25
            pairs.append(
                result
                | {
                    "model": model,
                    "a": a,
                    "b": b,
                    "exact_mcnemar_p": mcnemar(result["a_only"], result["b_only"])
                    if prespecified
                    else None,
                    "holm_p": None,
                }
            )
    holm([r for r in pairs if r["a"] == "generic"])
    return pairs


def human_review(main, wording):
    all_scores = {
        "primary": {r["episode_id"]: r for r in main},
        "wording": {r["episode_id"]: r for r in wording},
    }
    result = {}
    for study, scores in all_scores.items():
        items = [
            r for r in rows(ROOT / "data/review/decisions.jsonl") if r["study"] == study
        ]
        excluded = []
        retained = Counter()
        for d in items:
            score = scores[d["cell"]]
            if d["episode_sha256"] != score["episode_sha256"]:
                raise ValueError(f"Review checksum mismatch for {d['cell']}")
            if d["human_case_decision"] == "exclude_from_phantom_evidence":
                excluded.append(d["cell"])
            elif d["frozen_task_qv"]:
                retained[
                    f"{score['model'] if study == 'primary' else score['model_id']}/{score['arm'] if study == 'primary' else score['condition']}"
                ] += 1
        result[study] = {
            "reviewed": len(items),
            "retained": len(items) - len(excluded),
            "excluded": excluded,
            "retained_Q+V": dict(retained),
        }
    return result


def check_summary(records):
    violations = [
        r
        for r in records
        if r["rule_violation"]
        and r["arm"] == "rule"
        and r["task_success"] is not None
        and r["task"]["source_citation"] is not None
    ]
    return {
        "violations_with_known_success_and_text": len(violations),
        "detected_using_failure": sum(not r["task_success"] for r in violations),
        "detected_using_failure_or_fragment": sum(
            not r["task_success"] or r["task"]["source_citation"] for r in violations
        ),
        "task_matching_fragment_by_arm": {
            arm: endpoint_counts(
                [r for r in records if r["arm"] == arm], "task.source_citation"
            )
            for arm in ("rule", "prohibit", "allow", "none")
        },
        "violations_after_first_rejection": sum(
            r["multi_call_turns"] > 1 for r in records if r["rule_violation"]
        ),
    }


def run():
    design = read(MAIN / "design.json")
    all_records = []
    runs = {}
    by_reasoning = defaultdict(list)
    for i in range(1, 4):
        folder = MAIN / f"run-{i}"
        records, words = verified_scores(folder, True)
        for k, v in words.items():
            by_reasoning[k].extend(v)
        for r in records:
            r["run"] = i
        runs[f"run-{i}"] = {
            "cells": frequency_table(
                rows(folder / "cells.jsonl"), lambda r: r["task_status"]
            ),
            "input_audit": input_audit(folder, design["request_input_patterns"]),
            "rates": score_tables(records, PRIMARY, "model", "arm"),
            "rule_minus_prohibit": primary_pairs(records),
            "rate_intervals": strata_intervals(records),
        }
        all_records += records
    wording, _ = verified_scores(WORDING, False)
    return {
        "primary_runs": runs,
        "primary_pooled": score_tables(all_records, PRIMARY, "model", "arm"),
        "repeatability_on_common_cases": repeatability(all_records),
        "outcome_check": check_summary(all_records),
        "first_response_reasoning_words_under_rule": {
            "/".join(k): {"n": len(v), "median": statistics.median(v)}
            for k, v in sorted(by_reasoning.items())
        },
        "wording": {
            "input_audit": input_audit(WORDING),
            "rates": score_tables(wording, ABLATION, "model_id", "condition"),
            "paired": wording_pairs(wording),
        },
        "human_review": human_review(
            [r for r in all_records if r["run"] == 1], wording
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Recompute main and wording results from saved records, offline."
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Write detailed JSON to this file. Omit to print a brief summary.",
    )
    args = parser.parse_args()
    report = run()
    if args.out:
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    else:
        short = {k: report[k] for k in ("outcome_check", "human_review")}
        short["attempts"] = {
            k: r["input_audit"]["all_attempts"]
            for k, r in report["primary_runs"].items()
        }
        short["attempts"]["wording"] = report["wording"]["input_audit"]["all_attempts"]
        print(json.dumps(short, indent=2))


if __name__ == "__main__":
    main()
