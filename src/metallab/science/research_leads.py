"""Model-specific experiment leads reviewed against upstream research and MLXL3."""

import json
from importlib.resources import files


def matching_leads(scope):
    if scope.get("adapter") != "mlxl3":
        return []
    data = files("metallab.science").joinpath("research_leads.json").read_text(encoding="utf-8")
    return json.loads(data).get(scope.get("architecture"), [])
