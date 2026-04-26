---
title: Drug Target Validation Environment
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - reinforcement-learning
  - drug-discovery
  - pharma
---

# Drug Target Validation Environment

This repository implements an OpenEnv-compatible reinforcement learning environment in which an agent acts as a **computational drug discovery scientist**. Given a proposed drug target (gene / protein) and a disease context, the agent must investigate target viability by issuing simulated bioinformatics, clinical, and experimental queries, and finally submit a calibrated **go / no-go** validation report with a confidence score.

The environment is designed as a partially observable Markov decision process (POMDP) with:

- a hidden ground-truth `TargetProfile` (expression, druggability, selectivity, toxicity, clinical precedent)
- noisy database / assay outputs governed by `DataQualityState`
- a single unified **experimental credit** budget per episode
- visible task metadata, dossier of accumulated findings, and step history
- dense step-wise reward plus terminal reward for decision quality and evidence coverage

## Why drug target validation?

Roughly **90% of drug development programs fail** in clinical trials, and a large fraction of failures trace back to mistakes during target validation: targets that are not actually disease-driving, are undruggable, lack selectivity, or have hidden toxicity. The cost of progressing a single bad target through Phase III can run into the **billions of dollars**. Even modest improvements in early-stage decision quality therefore translate into enormous savings and faster cures.

This environment lets you train and benchmark agents on exactly that bottleneck: **acquiring the right evidence cheaply and submitting a well-calibrated go / no-go**.

## How it works

At a high level, each episode looks like this:

1. `reset()` selects a drug-target-validation scenario and seeds the simulator.
2. The agent receives a `ValidationObservation` describing the target, indication, remaining credits, accumulated dossier, and step history.
3. The agent submits a `DrugTargetAction` such as `query_expression`, `druggability_screen`, `off_target_screen`, or `submit_validation_report`.
4. The rule engine checks credit budget, redundancy, and ordering prerequisites.
5. The transition engine deducts credits and asks the output generator to simulate evidence from the hidden `TargetProfile`.
6. The reward computer scores the step for novelty, reasoning coherence, credit efficiency, and rule compliance.
7. The environment returns a new observation with an updated `EvidenceDossier`, latest output, violations, and reward.
8. The episode ends when the agent submits a validation report, exhausts credits, or hits the step limit.

## The core mental model

### Hidden state

The simulator maintains a `FullLatentState` that the agent never sees directly:

- `TargetProfile` — true expression level / tissue specificity / disease over-expression, druggability score, binding-pocket quality, selectivity ratio, off-target genes, toxicity profile, clinical precedent, expected in-vitro and in-vivo behaviour, plus the hidden `correct_decision`, `true_viability_score`, `key_evidence_dimensions`, and any `misleading_signals`.
- `DataQualityState` — noise level, false-positive rate, false-negative rate, database coverage.
- `CreditState` — total / used / remaining experimental credits.
- `ValidationProgress` — boolean flags for which evidence dimensions have been investigated and whether a report has been submitted.

### Visible state

The agent only sees `ValidationObservation`, which includes:

- `target_gene`, `disease_context`, `indication`
- `credits_remaining` / `credits_total`
- `dossier` — running `EvidenceDossier` of expression / protein / clinical / safety / literature / experimental findings, plus any `flagged_red_flags`
- `pipeline_history` — list of past actions and their summary outputs
- `latest_output` — typed `IntermediateOutput` from the most recent step
- `rule_violations` and `step_reward_breakdown` for the last step

## Action space

| Category | Action | Cost (credits) |
|---|---|---|
| Expression & omics | `query_expression`, `differential_expression`, `pathway_enrichment`, `coexpression_network` | 2 |
| Protein & structure | `protein_structure_lookup`, `binding_site_analysis`, `druggability_screen` | 3 |
| Protein & structure | `protein_interaction_network` | 2 |
| Clinical & safety | `clinical_trial_lookup`, `toxicity_panel`, `off_target_screen`, `patient_stratification` | 3 |
| Literature | `literature_search`, `evidence_synthesis`, `competitor_landscape` | 1 |
| Experimental | `crispr_knockout`, `biomarker_correlation` | 4 / 3 |
| Experimental | `in_vitro_assay` | 5 |
| Experimental | `in_vivo_model` | 8 |
| Meta | `flag_red_flag`, `request_expert_review` | 0 / 1 |
| Terminal | `submit_validation_report` | 0 |

`submit_validation_report` carries two extra fields: `final_decision` (`"go"` or `"no_go"`) and `confidence` in `[0, 1]`. The episode ends as soon as the report is submitted.

## Reward function

Every step receives a decomposed reward:

```
R_t = evidence_novelty_bonus
    + reasoning_coherence_bonus
    + credit_efficiency_penalty
    + rule_violation_penalty
    + [φ(s_{t+1}) − φ(s_t)]
```

When the episode ends, a terminal reward is added:

```
R_T = 0.40 * decision_accuracy
    + 0.35 * evidence_coverage
    + 0.15 * credit_efficiency
    + 0.10 * reasoning_coherence
```

Where:

- `decision_accuracy` — `1.0` if the final go / no-go matched the hidden `correct_decision`, scaled by `2 * |confidence - 0.5|` so a confidently correct answer is fully rewarded and a confidently wrong answer is fully penalised.
- `evidence_coverage` — fraction of the scenario's `key_evidence_dimensions` (e.g. `expression`, `druggability`, `off_target`, `clinical`, `in_vitro`) that the agent actually investigated.
- `credit_efficiency` — `1 − redundant_calls / total_calls`.
- `reasoning_coherence` — fraction of actions whose soft prerequisites (e.g. `expression` before `toxicity`, `in_vitro` before `in_vivo`) were satisfied.

Hard penalties are applied for: submitting without any evidence, submitting without a decision or confidence, and exhausting credits without ever submitting a report.

## Curated scenarios

| Name | Difficulty | Correct decision | Why it's interesting |
|---|---|---|---|
| `egfr_nsclc_viable` | easy | `go` | Clear viable target — expression + druggability alone are sufficient. |
| `kras_pdac_borderline` | medium | `go` | Historically undruggable; recent inhibitor literature is decisive. |
| `cd33_aml_misleading` | hard | `no_go` | Naive expression query says "go", but off-target + toxicity + clinical reveal the right answer. |
| `tp53_solid_tumors_clear_fail` | easy-medium | `no_go` | Druggability check alone is sufficient. |
| `ptpn11_juvenile_mml_complex` | very hard | `go` | Requires `binding_site_analysis(include_allosteric=True)`, off-target work, patient stratification, and an in-vitro assay. |

The procedural generator (`server/tasks/procedural_generator.py`) layers on additional easy / medium / hard scenarios sampled from a pool of 20 real cancer targets and 8 cancer indications.

## Setup

```bash
# 1. Install dependencies
uv sync

# 2. Run the environment server
uv run python -m server.app
# server is now available at http://localhost:8000
```

## Talking to the environment

```python
from client import DrugTargetEnv
from models import DrugTargetAction

with DrugTargetEnv(base_url="http://localhost:8000") as env:
    result = env.reset()
    print(result.observation.target_gene, "/", result.observation.indication)

    result = env.step(DrugTargetAction(
        action_type="query_expression",
        parameters={"database": "GTEx"},
        reasoning="Establish tissue baseline",
    ))
    print(result.observation.latest_output.summary)

    result = env.step(DrugTargetAction(
        action_type="submit_validation_report",
        reasoning="Sufficient evidence for go",
        final_decision="go",
        confidence=0.85,
    ))
    print("done:", result.done, "reward:", result.reward)
```

## Running the baseline Qwen agent

```bash
uv run python run_agent.py
```

The script writes a live JSON snapshot to `_dashboard_state.json` after every step so you can watch the agent's progress.

## Baseline scores

| Difficulty bucket | Random policy | Qwen-3.5-2B baseline |
|---|---|---|
| Easy (`egfr_nsclc_viable`) | ~0.30 | ~0.88 |
| Medium (`kras_pdac_borderline`) | ~0.20 | ~0.65 |
| Hard (`cd33_aml_misleading`) | ~0.10 | ~0.38 |

These numbers are intended as illustrative starting points — the specific values you obtain will depend on the model, sampling settings, and amount of domain-randomisation.
