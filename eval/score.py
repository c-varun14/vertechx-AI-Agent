"""Compare a screening JSON export with the labeled sample dataset."""

import argparse
import json
import re
from itertools import combinations
from math import sqrt
from pathlib import Path


SKILL_ALIASES = {
    "amazon web services": "aws",
    "django rest framework": "django",
    "drf": "django",
    "eks": "kubernetes",
    "fast api": "fastapi",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "postgre sql": "postgresql",
    "psql": "postgresql",
    "python3": "python",
    "rest api": "rest apis",
    "rest endpoints": "rest apis",
    "restful": "rest apis",
    "restful api": "rest apis",
    "restful apis": "rest apis",
}
FRAMEWORK_REQUIREMENT = "django or fastapi"
FIELDS = ("name", "email", "phone", "total_years_experience", "education")
FIELD_LABELS = {"total_years_experience": "years"}
MISSING_FIELD_ALIASES = {
    "employment_dates": "total_years_experience",
    "work_experience": "total_years_experience",
}


def normalized_text(value):
    return " ".join(str(value).casefold().split()) if value is not None else ""


def phone_digits(value):
    digits = re.sub(r"\D", "", normalized_text(value))
    # The sample uses North American numbers, sometimes extracted without +1.
    return digits[1:] if len(digits) == 11 and digits.startswith("1") else digits


def fields_agree(field, actual, expected):
    if field == "education":
        return bool(actual) == bool(expected)
    if field == "phone":
        return phone_digits(actual) == phone_digits(expected)
    if field == "total_years_experience":
        if actual is None or expected is None:
            return actual is expected
        if not isinstance(actual, (float, int)) or isinstance(actual, bool):
            return False
        return abs(actual - expected) <= 1
    return normalized_text(actual) == normalized_text(expected)


def field_accuracy(profiles, candidates):
    hits = dict.fromkeys(FIELDS, 0)
    for candidate_id, expected in candidates.items():
        actual = profiles.get(candidate_id)
        if actual is None:
            continue
        for field in FIELDS:
            hits[field] += fields_agree(field, actual.get(field), expected.get(field))
    count = len(candidates)
    details = ", ".join(
        f"{FIELD_LABELS.get(field, field)} {percent(hits[field], count)}" for field in FIELDS
    )
    return f"{percent(sum(hits.values()), count * len(FIELDS))} ({details})"


def skill_key(value):
    label = normalized_text(value)
    parts = re.split(r"\s+or\s+|\s*/\s*", label)
    if len(parts) == 2 and {SKILL_ALIASES.get(part, part) for part in parts} == {"django", "fastapi"}:
        return FRAMEWORK_REQUIREMENT
    return SKILL_ALIASES.get(label, label)


def match_pairs(rows, truth, changed):
    combines_frameworks = FRAMEWORK_REQUIREMENT in {
        skill_key(skill) for skill in truth["jd"]["must_have"]
    }
    expected = set()
    for candidate_id, candidate in truth["candidates"].items():
        matches = {skill_key(skill) for skill in candidate["matched_must_have"]}
        if changed:
            # The changed sample JD promotes AWS and Kubernetes and requires FastAPI.
            matches.discard(FRAMEWORK_REQUIREMENT)
            candidate_skills = {skill_key(skill) for skill in candidate["skills"]}
            matches.update(candidate_skills & {"fastapi", "aws", "kubernetes"})
        expected.update((candidate_id, skill) for skill in matches)

    actual = set()
    for row in rows:
        for match in row["must_have_matched"]:
            skill = skill_key(match["skill"])
            if combines_frameworks and not changed and skill in {"django", "fastapi"}:
                skill = FRAMEWORK_REQUIREMENT
            actual.add((row["id"], skill))
    return actual, expected


def missing_pairs(profiles):
    pairs = set()
    for candidate_id, profile in profiles.items():
        for field in profile["missing_fields"]:
            label = normalized_text(field).replace(" ", "_")
            pairs.add((candidate_id, MISSING_FIELD_ALIASES.get(label, label)))
    return pairs


def kendall_tau(reference, rows):
    ranks = {row["id"]: row["rank"] for row in rows}
    # Omitted candidates tie below every ranked candidate.
    omitted_rank = max(ranks.values(), default=0) + 1
    concordant = discordant = ties = 0
    for first, second in combinations(reference, 2):
        first_rank = ranks.get(first, omitted_rank)
        second_rank = ranks.get(second, omitted_rank)
        if first_rank < second_rank:
            concordant += 1
        elif first_rank > second_rank:
            discordant += 1
        else:
            ties += 1

    comparable = concordant + discordant
    if not comparable:
        return None
    return (concordant - discordant) / sqrt(comparable * (comparable + ties))


def percent(numerator, denominator):
    return f"{numerator / denominator:.1%}" if denominator else "n/a"


def precision_recall(actual, expected):
    correct = len(actual & expected)
    return f"precision {percent(correct, len(actual))} | recall {percent(correct, len(expected))}"


def score(truth, export, changed):
    candidates = truth["candidates"]
    profiles = export["profiles"]
    rows = sorted(export["rows"], key=lambda row: row["rank"])
    reference = truth["reference_ranking_changed" if changed else "reference_ranking"]
    top = reference[:5]
    overlap = len(set(top) & {row["id"] for row in rows[:5]})
    tau = kendall_tau(reference, rows)
    return [
        ("Field extraction accuracy", field_accuracy(profiles, candidates)),
        ("Must-have skill matching", precision_recall(*match_pairs(rows, truth, changed))),
        ("Missing-field detection", precision_recall(missing_pairs(profiles), missing_pairs(candidates))),
        ("Ranking Kendall tau-b", f"{tau:+.3f}" if tau is not None else "n/a"),
        ("Top-5 overlap", f"{overlap}/{len(top)} ({percent(overlap, len(top))})"),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("--changed", action="store_true", help="score against the changed sample job description")
    args = parser.parse_args()

    try:
        truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
        export = json.loads(args.export.read_text(encoding="utf-8"))
        metrics = score(truth, export, args.changed)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"could not score export: {error}")

    width = max(len(label) for label, _ in metrics)
    print(f"{'Metric':<{width}}  Result")
    print("-" * width + "  " + "-" * 25)
    for label, value in metrics:
        print(f"{label:<{width}}  {value}")


if __name__ == "__main__":
    main()
