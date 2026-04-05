"""Remyelination targets for therapeutic intervention in MS.

Defines key molecular targets that inhibit remyelination and could
be addressed through de novo protein design:
- Tfii-i (Gtf2i): Blocks Mbp/Sox10 expression
- CEMIP: Degrades hyaluronan, blocks OPC maturation
- ESI1: Small molecule activator of remyelination
- Clemastine: Muscarinic M1 receptor antagonist
"""

from dataclasses import dataclass

from ai_ms.config import REMYELINATION_TARGETS


@dataclass
class TherapeuticTarget:
    """A molecular target for remyelination therapy."""
    name: str
    gene: str
    mechanism: str
    therapeutic_strategy: str
    druggability: str
    target_type: str  # "protein", "enzyme", "receptor", "small_molecule"
    priority: str  # "high", "medium", "low"


TARGETS = [
    TherapeuticTarget(
        name="Tfii-i",
        gene="Gtf2i",
        mechanism="Transcriptional repressor that blocks Mbp and Sox10 gene expression, "
                  "acting as a natural brake on myelination",
        therapeutic_strategy="Design nanobody/inhibitor to block Tfii-i binding to "
                             "Mbp/Sox10 promoter regions",
        druggability="Moderate - transcription factor, challenging but feasible with nanobodies",
        target_type="protein",
        priority="high",
    ),
    TherapeuticTarget(
        name="CEMIP",
        gene="CEMIP",
        mechanism="Degrades hyaluronan in extracellular matrix, preventing "
                  "oligodendrocyte progenitor cell (OPC) maturation",
        therapeutic_strategy="Design enzyme inhibitor or nanobody to block CEMIP "
                             "hyaluronidase activity",
        druggability="High - enzyme with defined active site",
        target_type="enzyme",
        priority="high",
    ),
    TherapeuticTarget(
        name="Muscarinic M1 Receptor",
        gene="CHRM1",
        mechanism="M1 muscarinic receptor activation inhibits OPC differentiation",
        therapeutic_strategy="M1 antagonist (Clemastine fumarate) promotes OPC "
                             "differentiation - TRAP-MS clinical trial",
        druggability="High - GPCR with known pharmacology",
        target_type="receptor",
        priority="medium",
    ),
    TherapeuticTarget(
        name="ESI1 Pathway",
        gene="N/A",
        mechanism="Modulates gene silencing machinery to activate myelin-producing "
                  "gene programs",
        therapeutic_strategy="Small molecule (ESI1) reversed MS symptoms in mouse models "
                             "by reactivating myelination genes",
        druggability="Under investigation - small molecule approach",
        target_type="small_molecule",
        priority="medium",
    ),
]


def get_all_targets() -> list[TherapeuticTarget]:
    """Return all remyelination therapeutic targets."""
    return TARGETS


def get_high_priority_targets() -> list[TherapeuticTarget]:
    """Return high-priority targets suitable for de novo protein design."""
    return [t for t in TARGETS if t.priority == "high"]


def summarize_targets() -> list[dict]:
    """Summarize all targets as dictionaries for reporting."""
    return [
        {
            "name": t.name,
            "gene": t.gene,
            "mechanism": t.mechanism,
            "strategy": t.therapeutic_strategy,
            "druggability": t.druggability,
            "type": t.target_type,
            "priority": t.priority,
        }
        for t in TARGETS
    ]
