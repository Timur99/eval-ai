import argparse
import hashlib
import json
import math
import os
import shlex
import sys
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values, load_dotenv

from .dataset import load_cases
from .targets import TargetError, open_target


TARGET_FLAGS = ("python", "command", "url", "mcp_command")


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="eval-ai", description="Evaluate a labeled dataset with DeepEval.")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("serve-mcp", help="Expose command preparation as a stdio MCP tool")
    for name, help_text in (("prepare", "Validate labels and print a ready-to-run command"),
                            ("run", "Invoke the target and score the results")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--dataset", required=name == "run", type=Path,
                             help="Labeled JSON dataset. Omit for a generation suggestion in prepare.")
        target = command.add_mutually_exclusive_group(required=True)
        target.add_argument("--python", metavar="MODULE:FUNCTION", help="Call a Python entry point")
        target.add_argument("--command", help="Run an executable with JSON in and out, without a shell")
        target.add_argument("--url", help="POST JSON to an HTTP API")
        target.add_argument("--mcp-command", help="Call an MCP tool on a local stdio server")
        command.add_argument("--python-bin", help="Interpreter for --python, such as .venv/bin/python")
        command.add_argument("--request-key", help="Wrap the HTTP input in an object under this key")
        command.add_argument("--bearer-env", help="Name of the environment variable holding a bearer token")
        command.add_argument("--judge-model", help="Override EVAL_AI_JUDGE_MODEL")
        command.add_argument("--case", action="append", help="Run only this case ID. Repeat to select multiple.")
        command.add_argument("--timeout", type=float, default=60, help="Target timeout in seconds")
        command.add_argument("--report", type=Path, default=Path("eval-ai-report.json"))
    return parser.parse_args(argv)


def validate_target(args):
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout must be a finite positive number.")
    if args.dataset is not None and args.dataset.resolve() == args.report.resolve():
        raise ValueError("Choose a report path different from the dataset path.")
    if args.url is not None:
        url = urlsplit(args.url)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password:
            raise ValueError("--url needs an HTTP(S) endpoint. Pass bearer credentials via --bearer-env.")
    elif args.request_key is not None or args.bearer_env is not None:
        raise ValueError("--request-key and --bearer-env require --url.")
    if args.python is not None:
        module, separator, function = args.python.partition(":")
        if not separator or not function.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
            raise ValueError("--python needs MODULE:FUNCTION, for example app.main:answer.")
    elif args.python_bin is not None:
        raise ValueError("--python-bin requires --python.")
    if args.python_bin is not None and not args.python_bin.strip():
        raise ValueError("--python-bin needs an interpreter executable.")
    if args.command is not None and not shlex.split(args.command):
        raise ValueError("--command needs an executable and optional arguments.")
    if args.mcp_command is not None and not shlex.split(args.mcp_command):
        raise ValueError("--mcp-command needs the MCP server executable and optional arguments.")


def prepare(args, cases, runner):
    target_flag = next(flag for flag in TARGET_FLAGS if getattr(args, flag) is not None)
    command = [*runner, "run", f"--dataset={args.dataset}",
               "--" + target_flag.replace("_", "-") + "=" + getattr(args, target_flag),
               f"--report={args.report}"]
    for field in ("python_bin", "request_key", "bearer_env", "judge_model", "timeout"):
        value = getattr(args, field)
        if value is not None:
            command.append(f"--{field.replace('_', '-')}={value}")
    for case_id in args.case or []:
        command.append(f"--case={case_id}")
    judge_cases = [case["id"] for case in cases if "rubric" in case]
    missing = []
    if judge_cases and not args.judge_model:
        missing.append("Set EVAL_AI_JUDGE_MODEL in the project .env and configure its provider credentials.")
    return {"ready": not missing, "engine": "deepeval", "cases": len(cases), "g_eval_cases": judge_cases,
            "missing": missing, "argv": command if not missing else None,
            "command": shlex.join(command) if not missing else None}


def load_plan(args, project_dir=None):
    validate_target(args)
    if args.dataset is None:
        return suggest_dataset(args, "A labeled dataset is required."), None, None
    try:
        raw = args.dataset.read_bytes()
    except FileNotFoundError:
        if args.action != "prepare":
            raise
        return suggest_dataset(args, f"Dataset file not found: {args.dataset}"), None, None
    cases = load_cases(raw)
    if args.case:
        unknown = set(args.case) - {case["id"] for case in cases}
        if unknown:
            raise ValueError(f"Unknown case IDs: {', '.join(sorted(unknown))}.")
        cases = [case for case in cases if case["id"] in args.case]
    if args.mcp_command is not None:
        for case in cases:
            value = case["input"]
            if (not isinstance(value, dict) or not isinstance(value.get("tool"), str)
                    or not value["tool"].strip() or not isinstance(value.get("arguments", {}), dict)
                    or value.keys() - {"tool", "arguments"}):
                raise ValueError(f"{case['id']}: MCP input needs a tool name in 'tool' and an optional "
                                 "object in 'arguments'.")
    model = (args.judge_model or "").strip() or os.getenv("EVAL_AI_JUDGE_MODEL", "").strip()
    if not model:
        env_file = (project_dir or Path.cwd()) / ".env"
        model = (dotenv_values(env_file).get("EVAL_AI_JUDGE_MODEL") or "").strip()
    args.judge_model = model or None
    return prepare(args, cases, (sys.executable, "-m", "eval_ai")), cases, raw


def suggest_dataset(args, reason):
    path = str(args.dataset or Path("evals/golden.generated.json"))
    input_format = (
        "For MCP use input={\"tool\": \"name\", \"arguments\": {...}}."
        if args.mcp_command is not None else
        "Use the JSON input accepted by the supplied entry point."
    )
    return {"ready": False, "engine": "deepeval", "missing": [reason], "argv": None, "command": None,
            "next_action": {
                "type": "generate_dataset",
                "suggested_path": path,
                "instructions": (
                    "Offer to draft a labeled JSON array from the task requirements, API or tool contracts, "
                    "fixtures, and existing tests. Cover typical and relevant edge cases. Give each case "
                    "a unique id, input, and at least one of expected (exact output), checks (JSON fields), "
                    f"or rubric (semantic criteria). {input_format} Derive labels from independent evidence; "
                    "leave uncertain cases for review and do not treat the current target's responses as gold labels. "
                    "After saving the draft, call prepare again with its path."
                ),
            }}


def plan_error(exc):
    return {"ready": False, "missing": [str(exc)], "argv": None, "command": None}


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        scratch = Path(output.name)
        try:
            json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.close()
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)


def run(args, cases, raw):
    target_env = os.environ.copy()
    if args.judge_model:
        load_dotenv(Path.cwd() / ".env", override=False)
    with redirect_stdout(sys.stderr):
        from .scoring import score_case

    results = []
    with open_target(args, target_env) as invoke:
        for case in cases:
            result = {"id": case["id"]}
            try:
                actual = invoke(case["input"])
            except TargetError as exc:
                result.update(status="error", stage="target", error=str(exc))
            else:
                result["actual"] = actual
                try:
                    result.update(score_case(case, actual, args.judge_model))
                except Exception as exc:
                    result.update(status="error", stage="deepeval", error=type(exc).__name__)
            results.append(result)
    counts = Counter(result["status"] for result in results)
    summary = {status: counts[status] for status in ("pass", "fail", "error")}
    write_report(args.report, {"schema_version": 1, "engine": "deepeval", "deepeval_version": version("deepeval"),
                               "dataset_sha256": hashlib.sha256(raw).hexdigest(), "judge_model": args.judge_model,
                               "summary": summary, "cases": results})
    print(json.dumps({"report": str(args.report), **summary}, ensure_ascii=False))
    return 2 if counts["error"] else int(bool(counts["fail"]))


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.action == "serve-mcp":
            from .mcp_support import serve

            serve()
            return 0
        plan, cases, raw = load_plan(args)
        if args.action == "prepare":
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0 if plan["ready"] else 2
        if not plan["ready"]:
            raise ValueError(" ".join(plan["missing"]))
        return run(args, cases, raw)
    except (ImportError, OSError, ValueError) as exc:
        if args.action == "prepare":
            print(json.dumps(plan_error(exc), ensure_ascii=False))
        else:
            print(f"eval-ai: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
