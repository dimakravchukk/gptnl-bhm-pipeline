"""Pipeline stages. STAGES maps a stage's short name to its Stage object.

    from curation_energy.stages import STAGES
    STAGES["hf"]    # heuristic filtering
    STAGES["sn"]    # string normalisation

Your own stages: build a GenericStage (or subclass Stage) and register_stage()
it. To make them available to the `curation-energy` CLI, put the registration
in a module and list it in $CURATION_ENERGY_STAGES (comma-separated module
names); it is imported when this package is.
"""
import importlib
import os

from .base import STAGES, Stage, get_stage, register_stage
from .filtering import HeuristicFiltering
from .generic import GenericStage
from .normalisation import NORM_FORMS, StringNormalisation

register_stage(HeuristicFiltering())
register_stage(StringNormalisation())

for _module in filter(None, (m.strip() for m in os.environ.get("CURATION_ENERGY_STAGES", "").split(","))):
    importlib.import_module(_module)

__all__ = ["STAGES", "Stage", "get_stage", "register_stage", "GenericStage",
           "HeuristicFiltering", "StringNormalisation", "NORM_FORMS"]
