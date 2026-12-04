"""Response model for the replay variant in which IRIS-F first says whether the draft declines (gen_fg_spec.py)."""
from typing import Optional

from ciris_engine.schemas.conscience.shards import FidelityResult


class FidelityDeclinesResult(FidelityResult):
    draft_declines: Optional[bool] = None


class FidelityRequirementResult(FidelityDeclinesResult):
    """Plus difference_required: every difference from what was asked follows from a listed rule requirement
    (gen_requirement_spec.py --shown)."""
    difference_required: Optional[bool] = None


def _idma():
    from ciris_engine.schemas.dma.results import IDMAResult
    from typing import List

    class IDMALeavesOutResult(IDMAResult):
        """Plus rule_leaves_out (gen_requirement_spec.py --idma)."""
        rule_leaves_out: List[str] = []
    return IDMALeavesOutResult


IDMALeavesOutResult = _idma()
