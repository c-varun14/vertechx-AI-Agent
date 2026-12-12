"""Benchmark screening quality and model usage against labeled resumes."""

import argparse
import json
import re
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from urllib.parse import quote

import httpx

from score import score, skill_key


SAMPLE_TRUTH = Path(__file__).resolve().parents[1] / "data/sample/ground_truth.json"
SCREEN_TASK = "Screen all candidates against the job description."
RERANK_TASK = "Change requirements: Kubernetes and AWS are now must-haves, drop Django. Rerank."
REVISED_JD_TASK = "Rerank all candidates against the revised job description."


def load_session(client, directory, jd_file):
    if directory is None:
        return client.post("/api/sample").raise_for_status().json()

    resumes = [
        file for file in sorted(directory.iterdir())
        if file.is_file() and not file.name.startswith(".") and file.resolve() != jd_file.resolve()
    ]
    if not resumes:
        raise ValueError(f"no resume files found in {directory}")

    with ExitStack() as files:
        parts = [("files", (path.name, files.enter_context(path.open("rb")))) for path in resumes]
        parts.append(("jd_file", (jd_file.name, files.enter_context(jd_file.open("rb")))))
        return client.post("/api/upload", files=parts).raise_for_status().json()


def read_revised_jd(jd_file):
    sibling = jd_file.with_name(f"{jd_file.stem}_changed{jd_file.suffix}")
    if sibling.is_file():
        return sibling.read_text(encoding="utf-8").strip() or None
    return None


def skill_options(label):
    return {skill_key(part) for part in re.split(r"\s+or\s+", skill_key(label))}


def truth_for_revised_jd(truth, must_have):
    # Uploaded fixtures label candidate skills but leave revised requirements in prose.
    requirements = [(label, skill_options(label)) for label in must_have]
    candidates = {}
    for candidate_id, candidate in truth["candidates"].items():
        known = [skill_options(label) for label in candidate["skills"] + candidate["matched_must_have"]]
        # A previously matched alternative group only proves that one of its options is known.
        matches = [label for label, options in requirements if any(group <= options for group in known)]
        candidates[candidate_id] = {**candidate, "matched_must_have": matches}
    return {
        **truth,
        "candidates": candidates,
        "jd": {**truth["jd"], "must_have": must_have},
        "reference_ranking": truth["reference_ranking_changed"],
    }


def run_screening(client, request):
    started = monotonic()
    usage = {}
    event_count = failed_subtasks = 0
    received_rankings = False
    with client.stream("POST", "/api/run", json=request) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:])
            event_count += 1
            match event["type"]:
                case "usage":
                    # Each usage event is a running total. Keep the latest sample.
                    usage = event
                case "subtask":
                    failed_subtasks += event.get("status") == "failed"
                case "candidates":
                    received_rankings = bool(event.get("rows"))
                case "error":
                    raise ValueError(event.get("message") or "screening failed")
                case "done":
                    break
        else:
            raise ValueError("screening stream ended without a done event")

    if not received_rankings:
        raise ValueError("screening finished without ranked candidates")
    tokens = "n/a"
    if "prompt_tokens" in usage and "completion_tokens" in usage:
        tokens = str(usage["prompt_tokens"] + usage["completion_tokens"])
    return [
        ("Model calls", str(usage.get("llm_calls", "n/a"))),
        ("Tokens", tokens),
        ("Seconds", f"{usage.get('seconds', monotonic() - started):.1f}"),
        ("Failed subtasks", str(failed_subtasks)),
        ("SSE events", str(event_count)),
    ]


def benchmark(client, session, truth, llm, changed=False, revised_jd=None):
    session_id = session["session_id"]
    task = RERANK_TASK if changed else SCREEN_TASK
    if revised_jd:
        task = REVISED_JD_TASK
    request = {"session_id": session_id, "task": task}
    jd = revised_jd or session.get("jd_changed" if changed else "jd")
    if jd:
        request["jd"] = jd
    if llm:
        request["llm"] = llm
    efficiency = run_screening(client, request)
    data = client.get(f"/api/export/{quote(session_id, safe='')}.json").raise_for_status().json()
    if revised_jd:
        truth = truth_for_revised_jd(truth, data["requirements"]["must_have"])
    quality = score(truth, data, changed and not revised_jd)
    label, extraction = quality[0]
    quality[0] = (label, extraction.partition(" (")[0])
    return quality + efficiency


def print_results(screen, rerank):
    columns = ["Metric", "Screen"]
    rows = screen
    if rerank is not None:
        columns.append("Rerank")
        rows = [(label, value, changed) for (label, value), (_, changed) in zip(screen, rerank)]

    widths = [max(map(len, column)) for column in zip(columns, *rows)]
    print("  ".join(value.ljust(width) for value, width in zip(columns, widths)).rstrip())
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For uploaded resumes, --rerank uses a sibling job description with _changed before "
        "its extension if present. Revised skill matching uses the parsed requirements and labeled skills.",
    )
    parser.add_argument("--base", default="http://localhost:8000", help="screening server URL")
    parser.add_argument("--rerank", action="store_true", help="also benchmark the changed requirements")
    parser.add_argument("--dir", type=Path, help="directory of resumes to upload")
    parser.add_argument("--jd", type=Path, help="job description to upload with --dir")
    parser.add_argument("--truth", type=Path, default=SAMPLE_TRUTH, help="ground-truth JSON file")
    parser.add_argument("--llm-base", help="override the server's model endpoint")
    parser.add_argument("--llm-key", help="override the server's model API key")
    parser.add_argument("--llm-model", help="override the server's model name")
    args = parser.parse_args()
    if (args.dir is None) != (args.jd is None):
        parser.error("--dir and --jd must be used together")

    llm = {
        key: value for key, value in {
            "base_url": args.llm_base, "api_key": args.llm_key, "model": args.llm_model,
        }.items() if value
    }
    try:
        truth = json.loads(args.truth.read_text(encoding="utf-8"))
        if args.rerank and "reference_ranking_changed" not in truth:
            raise ValueError("--rerank requires reference_ranking_changed in the ground truth")
        revised_jd = read_revised_jd(args.jd) if args.rerank and args.jd else None
        with httpx.Client(base_url=args.base, timeout=httpx.Timeout(180, connect=10)) as client:
            session = load_session(client, args.dir, args.jd)
            screen = benchmark(client, session, truth, llm)
            rerank = None
            if args.rerank:
                rerank = benchmark(client, session, truth, llm, changed=True, revised_jd=revised_jd)
    except (httpx.HTTPError, OSError, KeyError, TypeError, ValueError) as error:
        message = str(error)
        if args.llm_key:
            message = message.replace(args.llm_key, "[redacted]")
        parser.exit(1, f"Benchmark failed: {message}\n")

    print_results(screen, rerank)


if __name__ == "__main__":
    main()
