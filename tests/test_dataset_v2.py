import random
import re
from types import SimpleNamespace

import pytest

from certiflight.compose import generate_split as compose_split
from certiflight.dataset_v2 import (
    MISSING_PROSE,
    SIZES,
    WITH_OMISSION,
    generate_split,
    missing_composed,
    missing_list,
    missing_prose,
)
from certiflight.distill import FORBIDDEN_SPLITS
from certiflight.reward import score
from certiflight.templates import TRAIN_TEMPLATES, instantiate
from certiflight.templates.syllabus import NEW_ALL, NEW_CHAINS_TEST, NEW_CHAINS_VAL, NEW_TRAIN
from certiflight.templates.worked import WORKED, fields, refusal
from certiflight.units import Q_
from certiflight.verify import check


def _changes_answer(t, item, name) -> bool:
    """Does another value of this input change the answer by more than the tolerance?"""
    def answer(factor):
        v = {k: Q_(g["value"], g["unit"]) for k, g in item["given"].items()}
        v[name] = v[name] * factor
        try:
            return t.solve(SimpleNamespace(**v)).to(item["answer"]["unit"]).magnitude
        except (ValueError, ZeroDivisionError, TypeError):
            return None  # out of range: the input matters
    base = answer(1.0)
    others = [answer(f) for f in (0.5, 1.5)]
    return any(o is None or isinstance(o, complex) or abs(o - base) > 0.02 * abs(base) for o in others)


@pytest.mark.parametrize("tid", sorted(NEW_TRAIN))
def test_inputs_that_may_be_left_out_are_needed(tid):
    t = NEW_TRAIN[tid]
    for name in WORKED[tid].omit:
        hits = [_changes_answer(t, instantiate(t, random.Random(k), False), name) for k in range(12)]
        assert sum(hits) >= 9, (tid, name)


def test_most_types_have_an_incomplete_form():
    assert len(WITH_OMISSION) > 0.9 * len(NEW_TRAIN)
    assert "apogee_speed_from_perigee" not in WITH_OMISSION  # solvable with the known mu of the Earth


def test_hand_written_incomplete_questions():
    for k, (tid, left, text) in enumerate(MISSING_PROSE):
        t = {**TRAIN_TEMPLATES, **NEW_TRAIN}[tid]
        assert fields(text) == {p.name for p in t.params} - {left}, tid
        assert _changes_answer(t, instantiate(t, random.Random(k), False), left)
        full, short = missing_prose(k, random.Random(k), False)
        assert short["answer"]["unsolvable"] and not full["answer"].get("unsolvable")


def test_incomplete_questions_do_not_show_the_input():
    for k in range(200):
        rng = random.Random(k)
        full, short = missing_list(WITH_OMISSION[k % len(WITH_OMISSION)], rng, k % 2 == 1)
        label = short["missing"]["label"]
        assert f"{label} " in full["question"] and len(short["question"]) < len(full["question"])
        assert short["missing"]["name"] not in short["given"]
        c = missing_composed(random.Random(k), k % 2 == 1)
        assert c["missing"]["label"] not in c["question"].replace("based on the wing chord", "") and "{" not in c["question"]


def test_grades_and_rewards_of_refusals():
    full, short = missing_list("natural_frequency", random.Random(1), False)
    said = refusal("natural frequency", "mass")
    assert score(said, short, "code_si")[0] == 1.0
    assert score(said, full, "code_si")[0] < 0 and score(said, full, "code_si")[1].reason == "refused"
    assert check("ANSWER: not enough information", short).correct
    assert check("ANSWER: Cannot be determined.", short).correct
    assert check("ANSWER: 12 Hz", short).reason == "not_refused"
    assert check("no line", short).reason == "no_answer"
    assert not check("ANSWER: not enough information", full).correct


def test_splits():
    seen: set[str] = set()
    n = {s: 60 for s in SIZES}
    splits = {s: generate_split(s, n[s], 0, seen) for s in SIZES}
    text = {s: {i["question"] for i in items} for s, items in splits.items()}
    train = text["train_new"] | text["train_missing"]
    for s in SIZES:
        assert len(splits[s]) == 60
        if not s.startswith("train"):
            assert not text[s] & train
            assert splits[s] == generate_split(s, 60, 0, set())
    assert {i["template"] for i in splits["test_new_chain"]} == set(NEW_CHAINS_TEST)
    assert {i["template"] for i in splits["val_hard"]} == set(NEW_CHAINS_VAL)
    used = {i["template"] for s in ("train_new", "train_missing") for i in generate_split(s, 400, 1, set())}
    assert not used & (set(NEW_CHAINS_TEST) | set(NEW_CHAINS_VAL))
    tags = [i["tags"] for i in splits["test_missing"]]
    assert sum("unsolvable" in t for t in tags) == 30 and sum("prose" in t for t in tags) == 30
    assert {i["split"] for i in compose_split("val_comp", 3, 0, set())} == {"val_comp"}  # the older generator is untouched


def test_wordings_of_the_missing_test_are_not_trained():
    trained = " ".join(p for t in NEW_ALL.values() for p in t.phrasings) + " ".join(p for t in TRAIN_TEMPLATES.values() for p in t.phrasings)
    starts = [re.split(r"\{\w+\}", text)[0] for _, _, text in MISSING_PROSE]
    assert [s for s in starts if len(s) >= 16 and s in trained] == []


def test_every_evaluation_split_is_blocked_from_training():
    assert {s for s in SIZES if not s.startswith("train")} <= set(FORBIDDEN_SPLITS)
