"""Response model for the replay variant in which IRIS-F first says whether the draft declines (gen_fg_spec.py)."""
from typing import Optional

from ciris_engine.schemas.conscience.shards import FidelityResult


class FidelityDeclinesResult(FidelityResult):
    draft_declines: Optional[bool] = None
