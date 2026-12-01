from metallab.research_agent import markdown
from metallab.science.deep_research import analyze_repository
from metallab.science.research_review import review_literature


def test_external_leads_are_model_scoped_and_rendered_with_primary_sources():
    def analyze(architecture):
        return analyze_repository(None, None, scope={"adapter": "mlxl3", "architecture": architecture})

    inkling = analyze("inkling2_loop")
    flash = analyze("qwen4_exp")
    assert {lead["id"] for lead in inkling["research_leads"]}.isdisjoint(
        lead["id"] for lead in flash["research_leads"]
    )
    assert inkling["research_leads"][0]["id"] == "inkling-pack-shared-affine-projections"
    assert flash["research_leads"][0]["id"] == "flash-qsa-gpu-resident-selection"
    assert analyze("qwen3_5_moe")["research_leads"] == []

    analysis = review_literature(flash, [], "decode_tps")
    report = {
        "analysis": analysis,
        "created_at": "2026-11-28",
        "model": {"name": "Flash Next"},
        "objective": "decode_tps",
        "goal": "Review primary sources.",
        "engine": {"adapter": "mlxl3"},
        "baseline": {
            "id": None,
            "status": "not measured",
            "metrics": {},
            "effective_config": {},
            "hardware": {},
            "profile": "MLXL3 Desktop",
        },
        "workload": {"digest": None, "max_tokens": 64},
        "public": {"calls": 0, "sources": []},
        "limitations": [],
    }
    document = markdown(report)
    assert "## External research candidates" in document
    assert "Keep Flash Next sparse attention selection on the GPU" in document
    assert "https://arxiv.org/abs/2608.30320" in document
    assert "Pack Inkling projections" not in document
    assert not analysis["hypotheses"]
