import asyncio

import pytest

pytest.importorskip("mcp")
from mcp import Client  # noqa: E402

from certiflight import mcp_server  # noqa: E402
from certiflight.mcp_server import build_server, note  # noqa: E402


def _complete(messages, n):
    return [("Plan: D.\n```python\nprint('ANSWER: 5 kN')\n```", "stop")] * n, 10


def _call(tool, arguments):
    async def run():
        async with Client(build_server(_complete)) as client:
            tools = await client.list_tools()
            return [t.name for t in tools.tools], await client.call_tool(tool, arguments)

    return asyncio.run(run())


def test_solve_over_mcp():
    names, result = _call("solve", {"problem": "What is the drag in kN?"})
    assert sorted(names) == ["check", "solve"]
    out = result.structured_content
    assert (out["answer"], out["votes"], out["samples"]) == ("5 kN", 8, 8)
    assert out["note"] == note(8, 8)


@pytest.mark.parametrize("answer, verdict", [("5000 N", "agrees"), ("6 kN", "disagrees"), ("five", "unreadable")])
def test_check_over_mcp(answer, verdict):
    _, result = _call("check", {"problem": "What is the drag in kN?", "answer": answer})
    assert result.structured_content["verdict"] == verdict


def test_note_never_promises_correctness():
    assert "not proof" in note(8, 8)
    assert "88 %" in note(8, 8, "cot") and "99 %" in note(8, 8)
    assert "unreliable" in note(7, 8)


def test_refuses_to_run_programs_without_isolation(monkeypatch, capsys):
    monkeypatch.setattr(mcp_server, "isolation", lambda: ["network"])
    with pytest.raises(SystemExit):
        mcp_server.main([])
    assert "--weak-sandbox" in capsys.readouterr().err
