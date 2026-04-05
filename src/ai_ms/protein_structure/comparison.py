"""Comparative analysis of protein structure prediction models.

Implements benchmarking framework for AlphaFold2, ESMFold, and OmegaFold
using metrics from the academic report (1,337 protein chains, July 2022-2024).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_ms.config import BENCHMARK_METRICS
from ai_ms.utils.metrics import compute_rmsd, compute_tm_score, compute_gdt_ts


@dataclass
class BenchmarkResult:
    """Single model benchmark result."""
    model_name: str
    tm_score: float
    gdt_ts: float
    rmsd: float
    plddt: float
    speed_relative: float  # relative to AF2 (AF2=1.0)


class ModelBenchmark:
    """Benchmark comparison framework for structure prediction models.

    Uses the published metrics from the report (Table 1):
    - 1,337 protein chains from PDB (July 2022 - July 2024)
    - Metrics: TM-Score, GDT-TS, RMSD, pLDDT
    """

    def __init__(self):
        self.metrics = BENCHMARK_METRICS
        self._results = self._build_results()

    def _build_results(self) -> list[BenchmarkResult]:
        speed_map = {"AlphaFold2": 1.0, "ESMFold": 20.0, "OmegaFold": 15.0}
        results = []
        for model, m in self.metrics.items():
            results.append(BenchmarkResult(
                model_name=model,
                tm_score=m["median_tm_score"],
                gdt_ts=m["median_gdt_ts"],
                rmsd=m["median_rmsd"],
                plddt=m["median_plddt"],
                speed_relative=speed_map.get(model, 1.0),
            ))
        return results

    def to_dataframe(self) -> pd.DataFrame:
        """Convert benchmark results to a pandas DataFrame."""
        return pd.DataFrame([
            {
                "Model": r.model_name,
                "Median TM-Score": r.tm_score,
                "Median GDT-TS (%)": r.gdt_ts,
                "Median RMSD (Å)": r.rmsd,
                "Median pLDDT": r.plddt,
                "Relative Speed": f"{r.speed_relative:.0f}x",
            }
            for r in self._results
        ])

    def get_radar_data(self) -> tuple[list[str], dict[str, list[float]]]:
        """Get normalized data suitable for radar chart visualization.

        Returns:
            Tuple of (category names, {model: normalized_values}).
        """
        categories = ["TM-Score", "GDT-TS", "1/RMSD", "pLDDT", "Speed"]
        values = {}

        for r in self._results:
            values[r.model_name] = [
                r.tm_score / 1.0,        # already 0-1
                r.gdt_ts / 100.0,         # normalize to 0-1
                1.0 / r.rmsd,             # invert (lower RMSD = better)
                r.plddt / 100.0,          # normalize to 0-1
                min(r.speed_relative / 20.0, 1.0),  # normalize speed
            ]

        return categories, values

    def recommend_model(self, sequence_length: int, has_homologs: bool,
                        time_budget_minutes: float = 60) -> str:
        """Recommend the best prediction model based on constraints.

        Implements the LightGBM-inspired decision logic from the report
        that optimizes the speed-accuracy tradeoff.

        Args:
            sequence_length: Protein sequence length.
            has_homologs: Whether MSA homologs are available.
            time_budget_minutes: Maximum allowed prediction time.

        Returns:
            Recommended model name.
        """
        # AF2 estimated time: ~50ms per residue (with MSA)
        af2_time = sequence_length * 0.05 / 60  # minutes
        # ESMFold: ~2ms per residue
        esm_time = sequence_length * 0.002 / 60

        if not has_homologs:
            # Orphan proteins / de novo designs: alignment-free models excel
            return "ESMFold"

        if af2_time > time_budget_minutes:
            # Time-constrained: ESMFold for speed
            return "ESMFold"

        if sequence_length > 1000:
            # Very long proteins: ESMFold unless accuracy is critical
            if time_budget_minutes > af2_time * 2:
                return "AlphaFold2"
            return "ESMFold"

        # Default: AlphaFold2 for maximum accuracy
        return "AlphaFold2"

    def compare_predictions(self, coords_ref: np.ndarray,
                            predictions: dict[str, np.ndarray]) -> pd.DataFrame:
        """Compare multiple model predictions against a reference structure.

        Args:
            coords_ref: (N, 3) reference coordinates.
            predictions: {model_name: (N, 3) predicted coordinates}.

        Returns:
            DataFrame with comparison metrics.
        """
        rows = []
        for name, coords_pred in predictions.items():
            rows.append({
                "Model": name,
                "RMSD (Å)": round(compute_rmsd(coords_ref, coords_pred), 2),
                "TM-Score": round(compute_tm_score(coords_ref, coords_pred), 4),
                "GDT-TS (%)": round(compute_gdt_ts(coords_ref, coords_pred), 1),
            })
        return pd.DataFrame(rows)
