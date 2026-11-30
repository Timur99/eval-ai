import json
import shlex
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import httpx

from .dataset import encode


class TargetError(Exception):
    pass


@contextmanager
def open_target(args, environment):
    if args.url:
        headers = {}
        if args.bearer_env:
            token = environment.get(args.bearer_env)
            if not token:
                raise ValueError(f"Set {args.bearer_env} before running the HTTP target.")
            headers["Authorization"] = f"Bearer {token}"
        with httpx.Client(headers=headers, timeout=args.timeout, follow_redirects=False) as client:
            def invoke(value):
                body = {args.request_key: value} if args.request_key is not None else value
                try:
                    response = client.post(args.url, content=encode(body).encode(),
                                           headers={"Content-Type": "application/json"})
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise TargetError(f"HTTP target returned status {exc.response.status_code}.") from exc
                except httpx.RequestError as exc:
                    raise TargetError(f"HTTP request failed ({type(exc).__name__}).") from exc
                return decode_output(response.content)

            yield invoke
    elif args.mcp_command is not None:
        import asyncio

        from .mcp_support import call_tool

        command = shlex.split(args.mcp_command)

        def invoke(value):
            try:
                return asyncio.run(call_tool(command, value, args.timeout))
            except Exception as exc:
                raise TargetError(f"MCP tool call failed ({type(exc).__name__}).") from exc

        yield invoke
    else:
        if args.python_bin:
            worker = Path(__file__).with_name("worker.py")
            command = [
                args.python_bin, "-c", "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')",
                str(worker), args.python,
            ]
        elif args.python:
            command = [sys.executable, "-m", "eval_ai.worker", args.python]
        else:
            command = shlex.split(args.command)

        def invoke(value):
            try:
                result = subprocess.run(command, input=encode(value), encoding="utf-8",
                                        capture_output=True, timeout=args.timeout, check=False, env=environment)
            except subprocess.TimeoutExpired as exc:
                raise TargetError(f"Target timed out after {args.timeout:g}s.") from exc
            except (OSError, UnicodeError) as exc:
                raise TargetError(f"Could not run target ({type(exc).__name__}).") from exc
            if result.returncode:
                raise TargetError(f"Target process exited with code {result.returncode}.")
            return decode_output(result.stdout)

        yield invoke


def decode_output(raw):
    try:
        value = json.loads(raw)
        encode(value)
        return value
    except (ValueError, UnicodeError) as exc:
        raise TargetError("Target output must be a single valid JSON value.") from exc
