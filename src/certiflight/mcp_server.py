"""MCP server (stdio) with two tools, `solve` and `check`, on top of a served Certiflight model.

    bash scripts/serve.sh                          # terminal 1: vLLM with the final model
    python -m certiflight.mcp_server               # started by the MCP client, see README.md

The model writes a program for each sample, which runs in `certiflight.sandbox`. Neither tool has a reference answer. They report how many independent samples agree, and a note on what that means.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from .eval import make_openai_client
from .sandbox import isolation
from .solver import CompleteFn, check_answer, solve

INSTRUCTIONS = """Solves short aerospace engineering calculations (ISA atmosphere, aerodynamics, aircraft performance, \
structures, propulsion) with a small language model that was trained on 25 problem types. Give the complete problem \
in one text: all values with units, and the unit wanted for the answer. Answers are model output, not verified \
results: always pass the note on to the user, and do not use an answer for a real design without an independent check."""


# Measured in reports/v2_stage6_release.md (code) and reports/stage5_serving.md (text).
MEASURED = {
    "code_si": "in 99 % of cases on the 25 problem types the model was trained on and in 96 % on new pairs of them, but only in 12 of "
               "315 cases on three problem types it did not know",
    "cot": "in 88 % of cases on the 25 problem types the model was trained on, and in none of 23 cases on other problem types",
}


def note(votes: int, samples: int, mode: str = "code_si") -> str:
    """What the agreement means, in words."""
    if votes == samples and samples >= 8:
        return (f"All samples agree. In tests, such answers were right {MEASURED[mode]}. Agreement is not proof: check the "
                "method in the solution, above all if the problem is of an unusual type or gives a value the solution does not use.")
    return "The samples do not all agree. Treat this answer as unreliable and work the problem out independently."


def build_server(complete: CompleteFn, samples: int = 8, mode: str = "code_si") -> Any:
    from mcp.server import MCPServer  # optional dependency: pip install -e '.[mcp]'

    server = MCPServer("certiflight", instructions=INSTRUCTIONS)

    @server.tool(name="solve")
    def solve_tool(problem: str) -> dict[str, Any]:
        """Solve an aerospace calculation. Returns the majority answer of several samples, how many samples agree
        with it, one worked solution, and a note on how far to trust it."""
        out = solve(problem, complete, samples, mode)
        return {**out, "note": note(out["votes"], out["samples"], mode)}

    @server.tool(name="check")
    def check_tool(problem: str, answer: str) -> dict[str, Any]:
        """Compare a proposed answer (number with unit, for example "12.4 kN") with the model's own majority answer.
        verdict is "agrees" (within 1 %), "disagrees", "inconclusive" (the samples have no majority) or "unreadable"
        (the proposed answer could not be parsed). "disagrees" can also mean that the model is wrong."""
        out = check_answer(problem, answer, complete, samples, mode)
        if out["verdict"] == "unreadable":
            return {**out, "note": "Give the answer as one number with its unit, for example 12.4 kN."}
        return {**out, "note": note(out["votes"], out["samples"], mode)}

    return server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("CERTIFLIGHT_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("CERTIFLIGHT_MODEL", "certiflight"))
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--mode", choices=["code_si", "cot"], default="code_si", help="cot: for the version 1 model, without programs")
    ap.add_argument("--weak-sandbox", action="store_true", help="run model-written programs also without kernel isolation")
    args = ap.parse_args(argv)
    if args.mode == "code_si" and not args.weak_sandbox and set(isolation()) != {"network", "files"}:
        print("The kernel cannot isolate model-written programs here (needs Linux with user namespaces and Landlock). "
              "Use --weak-sandbox to run them with resource limits only.", file=sys.stderr)
        raise SystemExit(2)
    # The sampling settings of the pass@8 evaluation runs, so the measured agreement applies.
    complete = make_openai_client(
        args.base_url, args.model, temperature=0.7, top_p=0.8, max_tokens=1536 if args.mode == "cot" else 3072,
        extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}, api_key=None, timeout=300)
    build_server(complete, args.samples, args.mode).run("stdio")


if __name__ == "__main__":
    main()
