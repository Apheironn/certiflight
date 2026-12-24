"""Data for the final model of version 2: syllabus topics, chains of them, and questions that lack an input.

    python -m certiflight.dataset_v2 --out data/v2
    python -m certiflight.dataset_v2 --preview 1

Splits
  test_new        new single skills and trained chains, fresh numbers
  test_new_chain  chains that are never trained (every single skill in them is)
  test_missing    pairs of questions with the same numbers, one complete, one without a needed input. Half of the pairs
                  use wordings that never occur in training (`missing_prose`)
  val_new, val_hard, val_missing   the same for choices during development; val_hard has its own untrained chains
  train_new       new single skills and trained chains
  train_missing   questions without a needed input; the answer is "not enough information"

`data/v0` and `data/v1` stay as they are and are used next to this set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__
from .compose import NOUNS, PROBLEMS, _join
from .compose import instantiate as compose_item
from .generate import _qhash, _seed
from .templates import TRAIN_TEMPLATES, instantiate
from .templates.syllabus import NEW_CHAINS_TEST, NEW_CHAINS_VAL, NEW_TRAIN
from .templates.worked import WORKED, missing_input_question
from .units import display_unit

SIZES = {"test_new": 1000, "test_new_chain": 800, "test_missing": 400, "val_new": 500, "val_hard": 300, "val_missing": 200,
         "train_new": 14_000, "train_missing": 1400}

# (template, input left out, question without it). Written by hand; used only in test_missing and val_missing.
MISSING_PROSE: tuple[tuple[str, str, str], ...] = (
    ("level_turn_radius", "phi", "A trainer flies a coordinated level turn at a true airspeed of {V}. What is the radius of the turn?"),
    ("stall_speed", "S", "With its flaps down, an aircraft of mass {m} reaches a maximum lift coefficient of {CLmax}. What is its 1-g stall speed (true airspeed) at {h} on an ISA day?"),
    ("glide_range", "LD", "The only engine of an airplane fails {h} above flat ground. How far can it glide in still air?"),
    ("rocket_delta_v", "mp", "A rocket stage weighs {m0} at ignition and its engine has a specific impulse of {Isp}. What ideal delta-v does it deliver by burnout?"),
    ("rod_elongation", "L", "A round steel rod with a diameter of {d} and a Young's modulus of {E} is pulled with {F}. How much longer does it get?"),
    ("bolt_shear_stress", "d", "A joint with {n} identical bolts in single shear carries {F}. What is the average shear stress in each bolt?"),
    ("thin_wall_hoop_stress", "t", "A cylindrical gas bottle of radius {r} is filled to a gauge pressure of {p}. What hoop stress acts in its thin wall?"),
    ("breguet_jet_range", "mf", "A jet starts its cruise at {m0} and flies at {V} (true airspeed) with L/D = {LD} and a TSFC of {c}. What range does the Breguet equation give?"),
    ("reynolds_number", "c", "A wing moves through the standard atmosphere at {h} with a true airspeed of {V}. What is its chord Reynolds number?"),
    ("thermal_stress", "dT", "A fully restrained aluminium strut (E = {E}, alpha = {alpha}) is heated by the sun. What thermal stress builds up?"),
    ("circular_orbit_speed", "h", "A weather satellite circles the Earth on a circular orbit. How fast does it move? For Earth use mu = 398600 km³/s² and a radius of 6378 km."),
    ("normal_shock_pressure", "M1", "A normal shock forms in a supersonic air stream with a static pressure of {p1}. What is the static pressure behind it? Use gamma = 1.4 for air."),
    ("natural_frequency", "k", "A camera of {m} is mounted on a coil spring. What is the natural frequency of the undamped system, in cycles per second?"),
    ("turbojet_thrust", "Ve", "While flying at {V0}, a turbojet takes in {mdot} of air. The exhaust is fully expanded and the fuel flow can be neglected. What is the net thrust?"),
    ("induced_drag_coefficient", "AR", "A wing with a span efficiency factor of {e} works at a lift coefficient of {CL}. How large is the induced drag coefficient?"),
    ("shaft_shear_stress", "d", "The drive shaft of a propeller is a solid round bar and transmits a torque of {Tq}. What is the largest shear stress in it?"),
    ("choked_mass_flow", "A", "A nozzle is fed with air at a stagnation pressure of {pt} and a stagnation temperature of {Tt}, and its throat is choked. What is the mass flow? Use gamma = 1.4 for air. R = 287 J/(kg·K)."),
    ("center_load_deflection", "L", "A beam rests on simple supports and carries {Pl} at midspan. Its material has E = {E} and the section has I = {I}. How far does it deflect under the load?"),
    ("compressor_exit_temperature", "rp", "Air enters a compressor at a stagnation temperature of {T1}. The compressor has an isentropic efficiency of {eta}. What is the stagnation temperature at the exit? Use gamma = 1.4."),
    ("fuel_air_ratio", "T4", "Air reaches a combustor at {T3}. The fuel has a heating value of {Qr} and burns with an efficiency of {etab}. What fuel-air ratio is needed? Neglect the fuel mass in the energy balance; cp = 1005 J/(kg·K)."),
)
# Composed questions whose wing area, chord or similar can be dropped from the first sentence.
DROPPABLE = {"S": "wing area", "CLmax": "maximum lift coefficient", "c": "wing chord", "m": "mass"}


WITH_OMISSION = sorted(t for t in NEW_TRAIN if WORKED[t].omit)


def unsolvable(item: dict[str, Any], question: str, leave_out: str, label: str, kind: str) -> dict[str, Any]:
    a = item["answer"]
    given = {k: v for k, v in item["given"].items() if k != leave_out}
    return {**item, "question": question, "given": given, "missing": {"name": leave_out, "label": label}, "tags": ["unsolvable", kind],
            "answer": {"value": None, "unit": a["unit"], "unit_display": a["unit_display"], "text": "not enough information", "unsolvable": True}}


def missing_list(tid: str, rng: random.Random, mixed: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    """(complete, incomplete) question in the same list-style wording."""
    t, w = NEW_TRAIN[tid], WORKED[tid]
    item = instantiate(t, rng, mixed)
    leave_out, style = rng.choice(w.omit), rng.randrange(2)
    ask = t.answer_instruction(item["answer"]["unit"])
    full = t.phrasings[-2 + style].format(**{k: g["text"] for k, g in item["given"].items()})
    short = missing_input_question(t, item["given"], leave_out, style)
    return ({**item, "question": f"{full} {ask}", "phrasing": len(t.phrasings) - 2 + style, "tags": ["solvable", "list"]},
            unsolvable(item, f"{short} {ask}", leave_out, w.labels[leave_out], "list"))


def missing_prose(k: int, rng: random.Random, mixed: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    tid, leave_out, text = MISSING_PROSE[k % len(MISSING_PROSE)]
    t = {**TRAIN_TEMPLATES, **NEW_TRAIN}[tid]
    item = instantiate(t, rng, mixed)
    question = text.format(**{n: g["text"] for n, g in item["given"].items()})
    label = WORKED[tid].labels[leave_out] if tid in WORKED else leave_out
    return ({**item, "tags": ["solvable", "prose"]},
            unsolvable(item, f"{question} {t.answer_instruction(item['answer']['unit'])}", leave_out, label, "prose"))


COMPOSED = sorted(i for i, p in PROBLEMS.items() if p.group == "pair_trained" and p.shape is not None and set(DROPPABLE) & p.shape.leaves())


def missing_composed(rng: random.Random, mixed: bool) -> dict[str, Any]:
    """A composed question whose first sentence lacks one property of the aircraft."""
    while True:
        item = compose_item(PROBLEMS[rng.choice(COMPOSED)], rng, mixed)
        first, rest = item["question"].split(". ", 1)
        names = [n for n in NOUNS if n in item["given"] and NOUNS[n].format(**{n: item["given"][n]["text"]}) in first]
        # the mass of a gliding or climbing aircraft may cancel, so only the wing data and the stall mass are dropped
        options = [n for n in names if n in DROPPABLE and (n != "m" or "S" in names)]
        if len(names) < 2 or not options:
            continue
        leave_out = rng.choice(options)
        kind = first.split(" has ")[0]
        left = _join([NOUNS[n].format(**{n: item["given"][n]["text"]}) for n in names if n != leave_out])
        return unsolvable(item, f"{kind} has {left}. {rest}", leave_out, DROPPABLE[leave_out], "composed")


def _solvable(templates: dict[str, Any]) -> Callable[[str, int, random.Random], list[dict[str, Any]]]:
    ids = sorted(templates)
    return lambda split, k, rng: [instantiate(templates[ids[k % len(ids)]], rng, mixed_units=rng.random() < 0.5)]


def _pairs(split: str, k: int, rng: random.Random) -> list[dict[str, Any]]:
    mixed = rng.random() < 0.5
    pair = missing_prose(k // 2, rng, mixed) if k % 2 else missing_list(rng.choice(WITH_OMISSION), rng, mixed)
    return list(pair)


def _missing_train(split: str, k: int, rng: random.Random) -> list[dict[str, Any]]:
    mixed = rng.random() < 0.5
    return [missing_composed(rng, mixed)] if k % 4 == 3 else [missing_list(WITH_OMISSION[k % len(WITH_OMISSION)], rng, mixed)[1]]


MAKERS = {"test_new": _solvable(NEW_TRAIN), "test_new_chain": _solvable(NEW_CHAINS_TEST), "test_missing": _pairs, "val_new": _solvable(NEW_TRAIN),
          "val_hard": _solvable(NEW_CHAINS_VAL), "val_missing": _pairs, "train_new": _solvable(NEW_TRAIN), "train_missing": _missing_train}


def generate_split(split: str, n: int, seed: int, seen: set[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    k = 0
    while len(items) < n:
        rng = random.Random(_seed(seed, "v2", split, k))
        made = MAKERS[split](split, k, rng)
        k += 1
        hashes = [_qhash(i["question"]) for i in made]
        # a question without inputs (the orbit speed without an altitude) may repeat inside a split, but not between splits
        if seen & set(hashes) and not (split.endswith("missing") and split != "train_missing"):
            continue
        seen.update(hashes)
        items += [{"id": f"{split}-{len(items) + j:06d}", "split": split, **i} for j, i in enumerate(made)]
        if k > 50 * n + 1000:
            raise RuntimeError(f"{split}: too many duplicates")
    if split.startswith("train"):
        random.Random(_seed(seed, "shuffle", split)).shuffle(items)
    return items[:n]


def build(out: Path, seed: int, sizes: dict[str, int]) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    manifest: dict[str, Any] = {"generator_version": __version__, "seed": seed, "splits": {}}
    for split in SIZES:  # test sets first, so they do not depend on the size of the training splits
        items = generate_split(split, sizes[split], seed, seen)
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {
            "file": path.name, "n": len(items), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "per_template": dict(sorted(Counter(i["template"] for i in items).items())),
            "per_family": dict(sorted(Counter(i["family"] for i in items).items())),
            "tags": dict(Counter(t for i in items for t in i["tags"])),
        }
        print(f"{split:15s} {len(items):6d} items -> {path}", file=sys.stderr)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/v2"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", type=int, default=SIZES["train_new"])
    ap.add_argument("--train-missing", type=int, default=SIZES["train_missing"])
    ap.add_argument("--preview", type=int, default=0, metavar="N", help="print N questions of every kind and exit")
    args = ap.parse_args(argv)
    if args.preview:
        for split in ("train_new", "val_hard", "train_missing", "test_missing"):
            for it in generate_split(split, args.preview, args.seed, set()):
                unit = display_unit(it["answer"]["unit"]) if it["answer"].get("unsolvable") else ""
                print(f"[{it['template']}] {it['question']}\n  -> {it['answer']['text']}{' (' + unit + ')' if unit else ''}")
        return
    build(args.out, args.seed, {**SIZES, "train_new": args.train, "train_missing": args.train_missing})


if __name__ == "__main__":
    main()
