import json
import math


OPERATORS = {"equals", "contains", "exists", "subset"}
MISSING = object()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def load_cases(raw):
    cases = json.loads(raw)
    if not isinstance(cases, list) or not cases:
        raise ValueError("Dataset must be a nonempty JSON array of cases.")
    seen = set()
    for index, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise ValueError(f"Case #{index} must be a JSON object.")
        validate_case(case, index, seen)
    encode(cases)
    return cases


def validate_case(case, index, seen):
    case_id = case.get("id")
    if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
        raise ValueError(f"Case #{index} needs a unique, nonempty string 'id'.")
    seen.add(case_id)
    extra = case.keys() - {"id", "input", "expected", "checks", "rubric", "threshold"}
    if extra:
        raise ValueError(f"{case_id}: unknown fields {', '.join(sorted(extra))}.")
    if "input" not in case:
        raise ValueError(f"{case_id}: supply 'input' to pass to the target.")
    if "rubric" in case and not (isinstance(case["rubric"], str) and case["rubric"].strip()):
        raise ValueError(f"{case_id}: 'rubric' must explain what a correct answer does.")
    if "threshold" in case:
        threshold = case["threshold"]
        if (not case.get("rubric") or type(threshold) not in (int, float)
                or not math.isfinite(threshold) or not 0 < threshold <= 1):
            raise ValueError(f"{case_id}: 'threshold' requires a rubric and a number in (0, 1].")
    checks = case.get("checks", [])
    if not isinstance(checks, list):
        raise ValueError(f"{case_id}: 'checks' must be an array.")
    if "expected" not in case and not checks and not case.get("rubric"):
        raise ValueError(f"{case_id}: add 'expected' for exact match, 'checks' for JSON fields, "
                         "or 'rubric' for semantic evaluation.")
    for index, check in enumerate(checks, start=1):
        if not isinstance(check, dict) or not isinstance(check.get("op"), str):
            raise ValueError(f"{case_id}: check #{index} needs an 'op'.")
        op = check["op"]
        if op not in OPERATORS:
            raise ValueError(f"{case_id}: check #{index} has unsupported operator {op!r}.")
        allowed = {"path", "op"} if op == "exists" else {"path", "op", "value"}
        if check.keys() - allowed or (op != "exists" and "value" not in check):
            raise ValueError(f"{case_id}: check #{index} requires fields from {sorted(allowed)}.")
        pointer_parts(check.get("path", ""), case_id)


def pointer_parts(path, case_id):
    if not isinstance(path, str) or (path and not path.startswith("/")):
        raise ValueError(f"{case_id}: check 'path' must be a JSON Pointer, e.g. '/answer'.")
    parts = path.split("/")[1:]
    if any("~" in part.replace("~0", "").replace("~1", "") for part in parts):
        raise ValueError(f"{case_id}: invalid JSON Pointer escape in {path!r}.")
    return [part.replace("~1", "/").replace("~0", "~") for part in parts]


def lookup(value, parts):
    for part in parts:
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif (isinstance(value, list) and part.isascii() and part.isdigit()
              and (part == "0" or not part.startswith("0")) and len(part) <= len(str(len(value)))
              and int(part) < len(value)):
            value = value[int(part)]
        else:
            return MISSING
    return value


def is_subset(expected, actual):
    if isinstance(expected, dict) and isinstance(actual, dict):
        return all(key in actual and is_subset(value, actual[key]) for key, value in expected.items())
    return encode(expected) == encode(actual)


def evaluate_checks(case, output):
    checks = list(case.get("checks", []))
    if "expected" in case and "rubric" not in case:
        checks.insert(0, {"op": "equals", "value": case["expected"]})
    results = []
    for check in checks:
        path, op, expected = check.get("path", ""), check["op"], check.get("value")
        actual = lookup(output, pointer_parts(path, case["id"]))
        passed = False
        if actual is not MISSING:
            if op == "exists":
                passed = True
            elif op == "equals":
                passed = encode(expected) == encode(actual)
            elif op == "subset":
                passed = is_subset(expected, actual)
            elif isinstance(actual, list):
                passed = any(encode(expected) == encode(item) for item in actual)
            elif isinstance(actual, str) and isinstance(expected, str):
                passed = expected in actual
        result = {"path": path, "op": op, "passed": passed, "found": actual is not MISSING}
        if op != "exists":
            result["expected"] = expected
        if actual is not MISSING:
            result["actual"] = actual
        results.append(result)
    return results
