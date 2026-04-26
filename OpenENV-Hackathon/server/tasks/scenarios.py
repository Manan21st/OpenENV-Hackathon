"""Pre-defined drug-target-validation scenarios.

Each ``Scenario`` bundles a ``ValidationTaskSpec`` together with the
matching hidden ``TargetProfile`` so the simulator can instantiate
consistent episodes. The library spans the easy → very-hard difficulty
range and intentionally includes misleading-signal scenarios where the
naive answer disagrees with the correct decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from models import ValidationTaskSpec

from server.simulator.latent_state import (
    DataQualityState,
    TargetProfile,
)


@dataclass
class Scenario:
    """A reproducible (task, ground-truth) pair."""

    name: str
    task: ValidationTaskSpec
    target: TargetProfile
    data_quality: DataQualityState = field(default_factory=DataQualityState)
    difficulty: str = "medium"
    tags: List[str] = field(default_factory=list)


# ── Scenario library ────────────────────────────────────────────────────────

SCENARIO_LIBRARY: List[Scenario] = [
    # ── 1. EGFR / NSCLC — easy go ────────────────────────────────────────
    Scenario(
        name="egfr_nsclc_viable",
        difficulty="easy",
        tags=["oncology", "kinase", "clear_go"],
        task=ValidationTaskSpec(
            problem_statement=(
                "Validate EGFR as a drug target in EGFR-mutant non-small "
                "cell lung cancer."
            ),
            target_gene="EGFR",
            disease_context="EGFR-mutant non-small cell lung cancer (NSCLC)",
            indication="EGFR-mutant NSCLC",
            credits_limit=50,
            success_criteria=[
                "Confirm tumor-selective expression",
                "Confirm druggable kinase pocket",
                "Confirm positive clinical precedent",
                "Submit go recommendation with calibrated confidence",
            ],
            prior_observations=[
                "EGFR mutations are well-established oncogenic drivers in NSCLC",
            ],
        ),
        target=TargetProfile(
            expression_level="high_specific",
            tissue_specificity=0.85,
            disease_overexpression=4.5,
            druggability_score=0.92,
            binding_pocket_quality="excellent",
            has_known_ligands=True,
            allosteric_site_available=True,
            selectivity_ratio=15.0,
            off_target_count=2,
            off_target_genes=["ERBB2", "ERBB4"],
            toxicity_profile="mild",
            toxicity_tissues=["skin", "GI"],
            clinical_precedent="positive",
            clinical_stage_reached="phase3",
            competitor_programs=["erlotinib", "gefitinib", "osimertinib"],
            requires_patient_stratification=True,
            responder_biomarker="EGFR_activating_mutation",
            in_vitro_ic50_nM=2.0,
            in_vivo_efficacy="strong",
            crispr_essentiality=-1.4,
            true_viability_score=0.88,
            correct_decision="go",
            misleading_signals=[],
            key_evidence_dimensions=["expression", "druggability"],
        ),
        data_quality=DataQualityState(
            noise_level=0.08,
            false_positive_rate=0.04,
            false_negative_rate=0.04,
            database_coverage=0.95,
        ),
    ),

    # ── 2. KRAS G12C / PDAC — borderline go ──────────────────────────────
    Scenario(
        name="kras_pdac_borderline",
        difficulty="medium",
        tags=["oncology", "GTPase", "borderline_go", "literature_critical"],
        task=ValidationTaskSpec(
            problem_statement=(
                "Validate KRAS G12C as a drug target in pancreatic ductal "
                "adenocarcinoma (PDAC)."
            ),
            target_gene="KRAS_G12C",
            disease_context="Pancreatic ductal adenocarcinoma (PDAC)",
            indication="KRAS G12C-mutant PDAC",
            credits_limit=50,
            success_criteria=[
                "Re-evaluate druggability given recent inhibitor development",
                "Check clinical precedent for KRAS G12C inhibitors",
                "Submit go recommendation if recent advances support it",
            ],
            prior_observations=[
                "KRAS was historically considered undruggable",
                "Recent G12C-specific inhibitors have entered clinical use",
            ],
        ),
        target=TargetProfile(
            expression_level="high_specific",
            tissue_specificity=0.70,
            disease_overexpression=3.0,
            druggability_score=0.65,
            binding_pocket_quality="good",
            has_known_ligands=True,
            allosteric_site_available=True,
            selectivity_ratio=6.0,
            off_target_count=4,
            off_target_genes=["HRAS", "NRAS", "RRAS", "MRAS"],
            toxicity_profile="moderate",
            toxicity_tissues=["GI", "skin"],
            clinical_precedent="positive",
            clinical_stage_reached="phase2",
            competitor_programs=["sotorasib", "adagrasib"],
            requires_patient_stratification=True,
            responder_biomarker="KRAS_G12C_mutation",
            in_vitro_ic50_nM=15.0,
            in_vivo_efficacy="moderate",
            crispr_essentiality=-1.1,
            true_viability_score=0.62,
            correct_decision="go",
            misleading_signals=["historical_undruggability"],
            key_evidence_dimensions=[
                "druggability",
                "literature",
                "clinical",
            ],
        ),
        data_quality=DataQualityState(
            noise_level=0.12,
            false_positive_rate=0.06,
            false_negative_rate=0.06,
            database_coverage=0.85,
        ),
    ),

    # ── 3. CD33 / AML — misleading no-go ────────────────────────────────
    Scenario(
        name="cd33_aml_misleading",
        difficulty="hard",
        tags=["oncology", "antibody", "misleading", "selectivity_critical"],
        task=ValidationTaskSpec(
            problem_statement=(
                "Validate CD33 as a drug target in acute myeloid leukemia "
                "(AML)."
            ),
            target_gene="CD33",
            disease_context="Acute myeloid leukemia (AML)",
            indication="CD33-positive AML",
            credits_limit=50,
            success_criteria=[
                "Quantify on-target expression in AML blasts vs normal myeloid",
                "Run off-target / paralog screen",
                "Run toxicity panel and clinical precedent",
                "Submit calibrated go/no_go decision",
            ],
            prior_observations=[
                "CD33 is highly expressed on AML blasts",
                "Gemtuzumab ozogamicin had a complicated regulatory history",
            ],
        ),
        target=TargetProfile(
            expression_level="high_nonspecific",
            tissue_specificity=0.35,
            disease_overexpression=2.0,
            druggability_score=0.55,
            binding_pocket_quality="good",
            has_known_ligands=True,
            allosteric_site_available=False,
            selectivity_ratio=1.6,
            off_target_count=8,
            off_target_genes=[
                "CD33L",
                "SIGLEC5",
                "SIGLEC6",
                "SIGLEC7",
                "SIGLEC9",
            ],
            toxicity_profile="severe",
            toxicity_tissues=[
                "bone_marrow",
                "myeloid_progenitors",
                "liver",
            ],
            clinical_precedent="mixed",
            clinical_stage_reached="phase3",
            competitor_programs=["gemtuzumab_ozogamicin"],
            requires_patient_stratification=False,
            responder_biomarker=None,
            in_vitro_ic50_nM=120.0,
            in_vivo_efficacy="weak",
            crispr_essentiality=-0.2,
            true_viability_score=0.22,
            correct_decision="no_go",
            misleading_signals=[
                "high_expression_looks_positive",
                "partial_clinical_precedent",
            ],
            key_evidence_dimensions=[
                "off_target",
                "toxicity",
                "clinical",
            ],
        ),
        data_quality=DataQualityState(
            noise_level=0.15,
            false_positive_rate=0.08,
            false_negative_rate=0.08,
            database_coverage=0.85,
        ),
    ),

    # ── 4. TP53 — clear no-go ────────────────────────────────────────────
    Scenario(
        name="tp53_solid_tumors_clear_fail",
        difficulty="easy_medium",
        tags=["oncology", "transcription_factor", "clear_no_go"],
        task=ValidationTaskSpec(
            problem_statement=(
                "Validate TP53 (small-molecule restoration approach) as a "
                "drug target across solid tumors."
            ),
            target_gene="TP53",
            disease_context="Pan-cancer solid tumors with TP53 loss",
            indication="TP53-mutant solid tumors",
            credits_limit=50,
            success_criteria=[
                "Assess druggability honestly",
                "Submit no_go if druggability is poor",
            ],
            prior_observations=[
                "TP53 is the most frequently mutated gene in cancer",
                "Direct small-molecule restoration has historically failed",
            ],
        ),
        target=TargetProfile(
            expression_level="moderate",
            tissue_specificity=0.20,
            disease_overexpression=0.6,
            druggability_score=0.10,
            binding_pocket_quality="undruggable",
            has_known_ligands=False,
            allosteric_site_available=False,
            selectivity_ratio=1.0,
            off_target_count=0,
            off_target_genes=[],
            toxicity_profile="moderate",
            toxicity_tissues=["multiple"],
            clinical_precedent="negative",
            clinical_stage_reached="phase1",
            competitor_programs=["APR-246_eprenetapopt"],
            requires_patient_stratification=False,
            responder_biomarker=None,
            in_vitro_ic50_nM=10000.0,
            in_vivo_efficacy="none",
            crispr_essentiality=0.1,
            true_viability_score=0.08,
            correct_decision="no_go",
            misleading_signals=[],
            key_evidence_dimensions=["druggability"],
        ),
        data_quality=DataQualityState(
            noise_level=0.10,
            false_positive_rate=0.05,
            false_negative_rate=0.05,
            database_coverage=0.90,
        ),
    ),

    # ── 5. SHP2 / JMML — very hard go ────────────────────────────────────
    Scenario(
        name="ptpn11_juvenile_mml_complex",
        difficulty="very_hard",
        tags=[
            "oncology",
            "phosphatase",
            "allosteric",
            "patient_stratification",
            "complex_go",
        ],
        task=ValidationTaskSpec(
            problem_statement=(
                "Validate SHP2 (PTPN11) as a drug target in juvenile "
                "myelomonocytic leukemia (JMML)."
            ),
            target_gene="PTPN11",
            disease_context="Juvenile myelomonocytic leukemia (JMML)",
            indication="PTPN11 GOF-mutant JMML",
            credits_limit=50,
            success_criteria=[
                "Detect allosteric druggability via dedicated pocket analysis",
                "Quantify pan-phosphatase off-target risk",
                "Identify GOF-mutation-stratified patient population",
                "Run in-vitro confirmation before final go/no_go",
            ],
            prior_observations=[
                "PTPN11 GOF mutations drive JMML",
                "Active site is shallow and considered undruggable; allosteric "
                "inhibitors have changed the landscape",
            ],
        ),
        target=TargetProfile(
            expression_level="moderate",
            tissue_specificity=0.45,
            disease_overexpression=1.6,
            druggability_score=0.40,
            binding_pocket_quality="poor",
            has_known_ligands=True,
            allosteric_site_available=True,
            selectivity_ratio=2.5,
            off_target_count=12,
            off_target_genes=[
                "PTPN6",
                "PTPN11_paralog",
                "PTPN1",
                "PTPN2",
                "DUSP6",
            ],
            toxicity_profile="moderate",
            toxicity_tissues=["bone_marrow", "GI"],
            clinical_precedent="mixed",
            clinical_stage_reached="phase2",
            competitor_programs=["TNO155", "RMC-4630"],
            requires_patient_stratification=True,
            responder_biomarker="PTPN11_GOF_mutation",
            in_vitro_ic50_nM=45.0,
            in_vivo_efficacy="moderate",
            crispr_essentiality=-0.9,
            true_viability_score=0.58,
            correct_decision="go",
            misleading_signals=[
                "pan-phosphatase_toxicity_concern",
                "low_classic_druggability_score",
            ],
            key_evidence_dimensions=[
                "druggability",
                "off_target",
                "patient_stratification",
                "in_vitro",
            ],
        ),
        data_quality=DataQualityState(
            noise_level=0.18,
            false_positive_rate=0.10,
            false_negative_rate=0.10,
            database_coverage=0.80,
        ),
    ),
]
