"""MCP server (stdio) with two tools, `solve` and `check`, on top of a served Certiflight model.

    bash scripts/serve.sh                          # terminal 1: vLLM with the final model
    python -m certiflight.mcp_server               # started by the MCP client, see README.md

Neither tool has a reference answer. They report how many independent samples agree, and a note on what that means.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

from .eval import make_openai_client
from .solver import CompleteFn, check_answer, solve

INSTRUCTIONS = """Solves short aerospace engineering calculations (ISA atmosphere, aerodynamics, aircraft performance, \
structures, propulsion) with a small language model that was trained on 25 problem types. Give the complete problem \
in one text: all values with units, and the unit wanted for the answer. Answers are model output, not verified \
results: always pass the note on to the user, and do not use an answer for a real design without an independent check."""


def note(votes: int, samples: int) -> str:
    """What the agreement means, in words. The numbers are measured in reports/stage5_serving.md."""
    if votes == samples and samples >= 8:
        return ("All samples agree. In tests, such answers were right in 88 % of cases on the 25 problem types the model "
                "was trained on, and in none of 23 cases on other problem types. Agreement is not proof: check the "
                "method in the solution, above all if the problem combines several steps or is of an unusual type.")
    return "The samples do not all agree. Treat this answer as unreliable and work the problem out independently."


def build_server(complete: CompleteFn, samples: int = 8) -> Any:
    from mcp.server import MCPServer  # optional dependency: pip install -e '.[mcp]'

    server = MCPServer("certiflight", instructions=INSTRUCTIONS)

    @server.tool(name="solve")
    def solve_tool(problem: str) -> dict[str, Any]:
        """Solve an aerospace calculation. Returns the majority answer of several samples, how many samples agree
        with it, one worked solution, and a note on how far to trust it."""
        out = solve(problem, complete, samples)
        return {**out, "note": note(out["votes"], out["samples"])}

    @server.tool(name="check")
    def check_tool(problem: str, answer: str) -> dict[str, Any]:
        """Compare a proposed answer (number with unit, for example "12.4 kN") with the model's own majority answer.
        verdict is "agrees" (within 1 %), "disagrees", "inconclusive" (the samples have no majority) or "unreadable"
        (the proposed answer could not be parsed). "disagrees" can also mean that the model is wrong."""
        out = check_answer(problem, answer, complete, samples)
        if out["verdict"] == "unreadable":
            return {**out, "note": "Give the answer as one number with its unit, for example 12.4 kN."}
        return {**out, "note": note(out["votes"], out["samples"])}

    return server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("CERTIFLIGHT_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("CERTIFLIGHT_MODEL", "certiflight"))
    ap.add_argument("--samples", type=int, default=8)
    args = ap.parse_args(argv)
    # The sampling settings of the pass@8 evaluation runs, so the measured agreement applies.
    complete = make_openai_client(
        args.base_url, args.model, temperature=0.7, top_p=0.8, max_tokens=1536,
        extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}, api_key=None, timeout=300)
    build_server(complete, args.samples).run("stdio")


if __name__ == "__main__":
    main()
