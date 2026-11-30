import os
import sys
from contextlib import redirect_stdout

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("DEEPEVAL_FILE_SYSTEM", "READ_ONLY")
os.environ["CONFIDENT_API_KEY"] = ""

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
from deepeval.metrics import AnswerRelevancyMetric, BaseMetric, FaithfulnessMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from .dataset import encode, evaluate_checks


JUDGE_THRESHOLD = 0.7
ANSWER_FIELDS = ("answer", "text", "response", "output")


class DatasetChecks(BaseMetric):
    threshold = 1.0
    async_mode = False
    verbose_mode = False
    __name__ = "Dataset checks"

    def __init__(self, case, actual):
        self.case = case
        self.actual = actual
        self.results = []

    def measure(self, test_case, **kwargs):
        self.results = evaluate_checks(self.case, self.actual)
        self.success = all(result["passed"] for result in self.results)
        self.score = float(self.success)
        return self.score

    async def a_measure(self, test_case, **kwargs):
        return self.measure(test_case, **kwargs)

    def is_successful(self):
        return self.error is None and self.success is True


def find_text(value, fields):
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for field in fields:
            text = value.get(field)
            if isinstance(text, str) and text.strip():
                return text.strip()
    return None


def standard_judge_metrics(case, actual, test_case, model):
    answer = find_text(actual, ANSWER_FIELDS)
    if answer is None:
        return [], [{"name": "Standard judge metrics", "reason": "No textual answer in target output."}]

    test_case.actual_output = answer
    question = find_text(case["input"], ("question", "query", "prompt", "message", "input", "text"))
    if question:
        test_case.input = question
    settings = {"model": model, "threshold": JUDGE_THRESHOLD, "async_mode": False}
    metrics = [AnswerRelevancyMetric(**settings, eval_mode="llm")]
    skipped = []

    reference = find_text(case.get("expected"), ANSWER_FIELDS)
    if reference:
        test_case.expected_output = reference
        metrics.append(GEval(
            name="Reference correctness",
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
            evaluation_steps=[
                "Compare the actual answer to the reference for this input.",
                "Penalize missing essential facts and contradictions. Accept equivalent phrasing.",
            ],
            **settings,
        ))
    else:
        skipped.append({"name": "Reference correctness", "reason": "No textual reference answer."})

    context = actual.get("retrieval_context") if isinstance(actual, dict) else None
    if isinstance(context, list) and all(isinstance(chunk, str) for chunk in context):
        test_case.retrieval_context = [chunk for chunk in context if chunk.strip()]
    if test_case.retrieval_context:
        metrics.append(FaithfulnessMetric(**settings, eval_mode="llm"))
    else:
        skipped.append({"name": "Faithfulness", "reason": "No captured retrieval_context passages."})
    return metrics, skipped


def score_case(case, actual, judge_model):
    has_judge = "rubric" in case
    test_case = LLMTestCase(name=case["id"], input=encode(case["input"]),
                            actual_output=encode(actual))
    rule_checks = DatasetChecks(case, actual)
    metrics = []
    judge_skipped = []
    if case.get("checks") or ("expected" in case and not has_judge):
        metrics.append(rule_checks)
    if has_judge:
        params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]
        if "expected" in case:
            params.append(SingleTurnParams.EXPECTED_OUTPUT)
            test_case.expected_output = encode(case["expected"])
        metrics.append(GEval(name="Dataset rubric", evaluation_params=params, criteria=case["rubric"],
                             model=judge_model, threshold=case.get("threshold", JUDGE_THRESHOLD), async_mode=False))
    elif judge_model:
        judge_metrics, judge_skipped = standard_judge_metrics(case, actual, test_case, judge_model)
        metrics.extend(judge_metrics)
    with redirect_stdout(sys.stderr):
        outcome = evaluate(
            test_cases=[test_case], metrics=metrics,
            async_config=AsyncConfig(run_async=False),
            cache_config=CacheConfig(use_cache=False, write_cache=False),
            display_config=DisplayConfig(show_indicator=False, print_results=False),
            error_config=ErrorConfig(ignore_errors=True),
        )
    if len(outcome.test_results) != 1 or outcome.test_results[0].name != case["id"]:
        raise RuntimeError("DeepEval did not return the requested case.")
    result = outcome.test_results[0]
    scores = result.metrics_data or []
    if len(scores) != len(metrics):
        raise RuntimeError("DeepEval did not return a result for every metric.")
    error = any(metric.error or metric.score is None for metric in scores)
    status = "error" if error else "pass" if result.success else "fail"
    return {"status": status, "checks": rule_checks.results, "judge_skipped": judge_skipped, "metrics": [
        {"name": metric.name, "passed": metric.success, "score": metric.score,
         "threshold": metric.threshold, "reason": metric.reason, "model": metric.evaluation_model,
         "error": "DeepEval metric failed." if metric.error or metric.score is None else None}
        for metric in scores
    ]}
