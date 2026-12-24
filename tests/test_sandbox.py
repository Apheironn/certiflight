import sys

import pytest

from certiflight.eval import grade_sample
from certiflight.reward import UNREADABLE_PENALTY, score
from certiflight.sandbox import isolation, run_code

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux kernel features")


def test_constants_and_math_are_predefined():
    code = 'print(f"ANSWER: {sqrt(gamma * R * T0):.6g} m/s")'
    assert run_code(code, mode="code_si").stdout.strip() == "ANSWER: 340.294 m/s"
    assert run_code(code).returncode != 0  # not promised by the older pot prompt


@linux
def test_program_cannot_reach_files_network_or_other_programs(tmp_path):
    if isolation() != ["network", "files"]:
        pytest.skip(f"this kernel offers only {isolation()}")
    secret = tmp_path / "secret"
    secret.write_text("x")
    for code in (f"print(open({str(secret)!r}).read())", f"open({str(tmp_path / 'new')!r}, 'w')",
                 "import os; os.execv('/usr/bin/id', ['id'])", "import os; print(os.listdir('/home'))",
                 "import _socket as s; s.socket().connect(('1.1.1.1', 80))"):
        res = run_code(code)
        assert res.returncode != 0 and not res.stdout.strip(), (code, res.stdout)
    assert run_code("open('a.txt', 'w').write('ok'); print(open('a.txt').read())").stdout.strip() == "ok"


FORCE = {"answer": {"value": 4.78, "unit": "kN", "rtol": 0.01}}


@pytest.mark.parametrize("body, reward", [
    ("m, V, s = 1200 * 0.45359237, 90 * 1852 / 3600, 400 * 0.3048\nprint(f'ANSWER: {m * V**2 / (2 * s) / 1000} kN')", 1.0),
    ("print('ANSWER: 3 kN')", 0.0),
    ("print('ANSWER: 4.78 kN'); 1 / 0", 1.0),  # the answer was printed before the crash
    ("print('ANSWER:', undefined)", UNREADABLE_PENALTY),
    ("print(4.78)", UNREADABLE_PENALTY),
])
def test_reward_runs_the_program(body, reward):
    assert score(f"Plan: F.\n```python\n{body}\n```", FORCE, "code_si")[0] == reward


def test_code_mode_needs_a_program():
    text = "ANSWER: 4.78 kN"
    assert score(text, FORCE)[0] == 1.0
    assert score(text, FORCE, "code_si")[0] == UNREADABLE_PENALTY
    assert not grade_sample(text, "stop", FORCE, "code_si", 5)["verify"]["correct"]
    assert grade_sample(text, "stop", FORCE, "pot", 5)["verify"]["correct"]  # p2 behaviour, unchanged
