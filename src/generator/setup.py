"""
The defect generator with the settings of the dataset in use.

The generator itself (generator/defects.py) is the same for every dataset.
What differs is what it is told about the picture: the colour range of the
surface the print sits on, and roughly how many lines of print to expect.
For Tapal these are the generator's defaults. Another dataset gives its own
under "generator" in datasets/<name>.json; any field of GeneratorConfig can
be set there.
"""
from __future__ import annotations

from typing import Optional

from config import PROFILE
from generator.defects import DefectGenerator, GeneratorConfig


def new_generator(seed: Optional[int] = None) -> DefectGenerator:
    settings = PROFILE.get("generator")
    return DefectGenerator(seed=seed, cfg=GeneratorConfig(**settings) if settings else None)
