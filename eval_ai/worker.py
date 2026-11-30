import asyncio
import inspect
import json
import sys
from contextlib import redirect_stdout
from importlib import import_module


async def invoke(spec, value):
    module, name = spec.split(":", 1)
    function = getattr(import_module(module), name)
    output = function(value)
    return await output if inspect.isawaitable(output) else output


if __name__ == "__main__":
    value = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        result = asyncio.run(invoke(sys.argv[1], value))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
