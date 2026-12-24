"""All version 2 templates: topics of the GATE 2026 Aerospace syllabus (written from the syllabus, not from exam questions)."""

from __future__ import annotations

from . import syl_aero, syl_chains, syl_flight, syl_propulsion, syl_space, syl_structures
from .base import Template


def _by_id(templates: list[Template]) -> dict[str, Template]:
    return {t.id: t for t in templates}


NEW_SINGLE = _by_id([t for m in (syl_flight, syl_space, syl_aero, syl_structures, syl_propulsion) for t in m.TEMPLATES])
NEW_CHAINS_TRAIN = _by_id(syl_chains.CHAINS_TRAIN)
NEW_CHAINS_VAL = _by_id(syl_chains.CHAINS_VAL)
NEW_CHAINS_TEST = _by_id(syl_chains.CHAINS_TEST)
NEW_TRAIN = {**NEW_SINGLE, **NEW_CHAINS_TRAIN}
NEW_ALL = {**NEW_TRAIN, **NEW_CHAINS_VAL, **NEW_CHAINS_TEST}
