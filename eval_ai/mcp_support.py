import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

try:
    from mcp import Client, StdioServerParameters
    from mcp.server.mcpserver import MCPServer
except ImportError as exc:
    raise ImportError("Install eval-ai with the [mcp] extra to use MCP integration.") from exc


@dataclass
class EvaluationPlan:
    ready: bool
    missing: list[str]
    argv: list[str] | None
    command: str | None
    engine: str = "deepeval"
    cases: int | None = None
    g_eval_cases: list[str] | None = None
    next_action: dict[str, str] | None = None


async def call_tool(command, value, timeout):
    server = StdioServerParameters(command=command[0], args=command[1:])
    async with asyncio.timeout(timeout):
        async with Client(server, read_timeout_seconds=timeout) as client:
            result = await client.call_tool(value["tool"], value.get("arguments", {}))
            return result.model_dump(mode="json", by_alias=True, exclude_none=True)


def serve():
    from .__main__ import load_plan, parse_args, plan_error

    server = MCPServer("eval-ai")

    @server.tool(structured_output=True)
    def prepare_evaluation(
        target: Literal["python", "command", "url", "mcp-command"],
        entrypoint: str,
        dataset: str | None = None,
        project_dir: str | None = None,
        python_bin: str | None = None,
        report: str | None = None,
        judge_model: str | None = None,
        request_key: str | None = None,
        bearer_env: str | None = None,
        cases: list[str] | None = None,
        timeout: float = 60,
    ) -> EvaluationPlan:
        """Read a labeled JSON dataset and prepare a DeepEval command without invoking the solution.

        Omit dataset to get a generation suggestion, or provide an absolute path local to this server.
        The entrypoint is a Python module:function,
        executable with arguments, HTTP endpoint, or stdio MCP server command, depending on target.
        Pass the absolute project_dir to read the judge model from the project's .env and run the
        prepared command there. For a Python target with its own environment, pass python_bin,
        for example .venv/bin/python.
        """
        if dataset is not None and not Path(dataset).is_absolute():
            return EvaluationPlan(**plan_error(ValueError("Pass the absolute path to the dataset.")))
        argv = ["prepare", f"--{target}={entrypoint}", f"--timeout={timeout}"]
        options = {"dataset": dataset, "python-bin": python_bin, "report": report, "judge-model": judge_model,
                   "request-key": request_key, "bearer-env": bearer_env}
        argv.extend(f"--{key}={value}" for key, value in options.items() if value is not None)
        argv.extend(f"--case={case_id}" for case_id in cases or [])
        try:
            directory = Path(project_dir) if project_dir is not None else None
            if directory is not None and not directory.is_absolute():
                raise ValueError("Pass the absolute path to the project directory.")
            plan, _, _ = load_plan(parse_args(argv), project_dir=directory)
        except (OSError, ValueError) as exc:
            plan = plan_error(exc)
        return EvaluationPlan(**plan)

    server.run(transport="stdio")
