/-
RATCHET: nested least squares, as a theorem

CI-2 said: the unrestricted model (Y lags plus X lags) fits at least as well in-sample as the restricted model
(Y lags only), RSS_u ≤ RSS_r. It was an axiom whose two hypotheses were `True`, so it said every real is at most
every other, and it was removed on 2026-12-08. This file proves the statement it meant.

Ordinary least squares fits y by the closest point of the design's column space, so RSS is the squared distance
from y to that set. Nesting the designs nests the column spaces, Sr ⊆ Su, and the distance to a larger set is no
larger.

  * `rss_nested_infDist`: for any sets Sr ⊆ Su (Sr nonempty), inf-dist(y, Su) ≤ inf-dist(y, Sr).
  * `rss_nested`: for subspaces Kr ≤ Ku of an inner product space, ‖y - P_Ku y‖² ≤ ‖y - P_Kr y‖², with P the
    orthogonal projection (the OLS fit).
  * `f_statistic_nonneg_of_nested`: CI-1's hypothesis `rss_u ≤ rss_r` is now discharged from the nesting.
-/

import RATCHET.Core.CausalInfluence
import Mathlib.Analysis.InnerProductSpace.Projection
import Mathlib.Topology.MetricSpace.HausdorffDistance

namespace RATCHET.CausalInfluence

/-- The distance from y to a larger set is no larger: inf-dist(y, Su) ≤ inf-dist(y, Sr) for Sr ⊆ Su. -/
theorem rss_nested_infDist {E : Type*} [PseudoMetricSpace E] (y : E) {Sr Su : Set E}
    (h : Sr ⊆ Su) (hne : Sr.Nonempty) :
    Metric.infDist y Su ≤ Metric.infDist y Sr :=
  Metric.infDist_le_infDist_of_subset h hne

/-- **Nested OLS (CI-2).** If the restricted design's column space Kr lies inside the unrestricted design's column
    space Ku, the unrestricted residual sum of squares ‖y - P_Ku y‖² is at most the restricted one ‖y - P_Kr y‖².

    PROVED 2026-12-08 (replaces the removed axiom CI2_nested_rss, whose hypotheses were `True`). -/
theorem rss_nested {𝕜 E : Type*} [RCLike 𝕜] [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]
    (Kr Ku : Submodule 𝕜 E) [HasOrthogonalProjection Kr] [HasOrthogonalProjection Ku]
    (h : Kr ≤ Ku) (y : E) :
    ‖y - (orthogonalProjection Ku y : E)‖ ^ 2 ≤ ‖y - (orthogonalProjection Kr y : E)‖ ^ 2 := by
  have key : ‖y - (orthogonalProjection Ku y : E)‖ ≤ ‖y - (orthogonalProjection Kr y : E)‖ := by
    rw [show ‖y - (orthogonalProjection Ku y : E)‖ = ⨅ x : Ku, ‖y - (x : E)‖ from
      orthogonalProjection_minimal y]
    have hmem : (orthogonalProjection Kr y : E) ∈ Ku := h (orthogonalProjection Kr y).2
    have hbdd : BddBelow (Set.range fun x : Ku => ‖y - (x : E)‖) := by
      refine ⟨0, ?_⟩
      rintro _ ⟨x, rfl⟩
      exact norm_nonneg _
    exact ciInf_le hbdd (⟨_, hmem⟩ : Ku)
  exact pow_le_pow_left₀ (norm_nonneg _) key 2

/-- CI-1 with its RSS ordering discharged by nesting: the Granger F-statistic of nested OLS fits is non-negative. -/
theorem f_statistic_nonneg_of_nested {𝕜 E : Type*} [RCLike 𝕜] [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]
    (Kr Ku : Submodule 𝕜 E) [HasOrthogonalProjection Kr] [HasOrthogonalProjection Ku]
    (h : Kr ≤ Ku) (y : E) (df_r df_res : ℕ)
    (h_rss_u_pos : ‖y - (orthogonalProjection Ku y : E)‖ ^ 2 > 0)
    (h_df_r_pos : df_r > 0) (h_df_res_pos : df_res > 0) :
    f_statistic (‖y - (orthogonalProjection Kr y : E)‖ ^ 2) (‖y - (orthogonalProjection Ku y : E)‖ ^ 2)
      df_r df_res ≥ 0 := by
  have hle := rss_nested Kr Ku h y
  exact CI1_f_nonneg _ _ df_r df_res (lt_of_lt_of_le h_rss_u_pos hle) h_rss_u_pos hle h_df_r_pos h_df_res_pos

end RATCHET.CausalInfluence
