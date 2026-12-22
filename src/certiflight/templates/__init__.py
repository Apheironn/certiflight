"""Template registry.

TRAIN_TEMPLATES feed train / val / test_id. HELDOUT_TEMPLATES feed test_ood only.
"""

from __future__ import annotations

from . import aerodynamics, atmosphere, heldout, performance, propulsion, structures
from .base import Param, SamplingError, Template, instantiate, solve_from_given

TRAIN_TEMPLATES: dict[str, Template] = {
    t.id: t
    for mod in (atmosphere, aerodynamics, performance, structures, propulsion)
    for t in mod.TEMPLATES
}
HELDOUT_TEMPLATES: dict[str, Template] = {t.id: t for t in heldout.TEMPLATES}
ALL_TEMPLATES: dict[str, Template] = {**TRAIN_TEMPLATES, **HELDOUT_TEMPLATES}

assert not set(TRAIN_TEMPLATES) & set(HELDOUT_TEMPLATES), "template id clash"

__all__ = [
    "ALL_TEMPLATES",
    "HELDOUT_TEMPLATES",
    "TRAIN_TEMPLATES",
    "Param",
    "SamplingError",
    "Template",
    "instantiate",
    "solve_from_given",
]
