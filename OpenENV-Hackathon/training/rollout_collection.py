"""Collect drug-target-validation trajectories with direct env access."""

from __future__ import annotations

import argparse
import random
import uuid
from pathlib import Path
from typing import Dict, List, Sequence

from models import ActionType, DrugTargetAction, ValidationObservation
from server.hackathon_environment import DrugTargetEnvironment
from training.evaluation import EvaluationSuite
from training.trajectory import Trajectory, TrajectoryDataset


HEURISTIC_SEQUENCE: List[ActionType] = [
    ActionType.QUERY_EXPRESSION,
    ActionType.DRUGGABILITY_SCREEN,
    ActionType.OFF_TARGET_SCREEN,
    ActionType.TOXICITY_PANEL,
    ActionType.CLINICAL_TRIAL_LOOKUP,
    ActionType.LITERATURE_SEARCH,
    ActionType.SUBMIT_VALIDATION_REPORT,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run rollout episodes and persist trajectories."
    )
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes.")
    parser.add_argument(
        "--policy",
        choices=["random", "heuristic"],
        default="heuristic",
        help="Policy to use for rollouts.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional hard cutoff per episode (defaults to env limit).",
    )
    parser.add_argument(
        "--output-dir",
        default="training/rollouts",
        help="Directory for JSON trajectory outputs.",
    )
    parser.add_argument(
        "--scenario-name",
        default=None,
        help="Optional scenario name (defaults to a random pick per episode).",
    )
    parser.add_argument("--seed", type=int, default=None, help="RNG seed.")
    return parser.parse_args()


def heuristic_next_action(
    history: Sequence[ActionType],
    step_index: int,
) -> ActionType:
    seen = set(history)
    for action in HEURISTIC_SEQUENCE:
        if action not in seen:
            return action
    return ActionType.SUBMIT_VALIDATION_REPORT


def pick_action(
    policy: str,
    step_index: int,
    history: Sequence[ActionType],
) -> ActionType:
    if policy == "random":
        return random.choice(list(ActionType))
    return heuristic_next_action(history, step_index)


def _heuristic_decision(obs: ValidationObservation) -> tuple[str, float]:
    decision = "no_go"
    confidence = 0.55

    drug = (obs.dossier.protein_findings or {}).get(
        ActionType.DRUGGABILITY_SCREEN.value, {}
    )
    score = drug.get("druggability_score") if isinstance(drug, dict) else None
    if isinstance(score, (int, float)):
        if score >= 0.55:
            decision = "go"
            confidence = float(min(0.9, 0.55 + score * 0.4))
        else:
            decision = "no_go"
            confidence = float(min(0.9, 0.55 + (1.0 - score) * 0.4))

    clinical = (obs.dossier.clinical_findings or {}).get(
        ActionType.CLINICAL_TRIAL_LOOKUP.value, {}
    )
    precedent = clinical.get("clinical_precedent") if isinstance(clinical, dict) else None
    if precedent == "negative":
        decision = "no_go"
        confidence = max(confidence, 0.7)
    elif precedent == "positive":
        decision = "go"
        confidence = max(confidence, 0.7)

    return decision, round(confidence, 3)


def build_drug_target_action(
    action_type: ActionType,
    obs: ValidationObservation,
) -> DrugTargetAction:
    parameters: Dict[str, object] = {}
    final_decision = None
    confidence = None
    reasoning = f"Advance the investigation with {action_type.value}."

    if action_type == ActionType.QUERY_EXPRESSION:
        parameters = {"database": "GTEx"}
    elif action_type == ActionType.DIFFERENTIAL_EXPRESSION:
        parameters = {"cohort": "TCGA"}
    elif action_type == ActionType.PATHWAY_ENRICHMENT:
        parameters = {"library": "Reactome"}
    elif action_type == ActionType.COEXPRESSION_NETWORK:
        parameters = {"source": "ARCHS4"}
    elif action_type == ActionType.PROTEIN_STRUCTURE_LOOKUP:
        parameters = {"method": "AlphaFold"}
    elif action_type == ActionType.BINDING_SITE_ANALYSIS:
        parameters = {"include_allosteric": True}
    elif action_type == ActionType.PROTEIN_INTERACTION_NETWORK:
        parameters = {"source": "STRING"}
    elif action_type == ActionType.DRUGGABILITY_SCREEN:
        parameters = {"source": "ChEMBL"}
    elif action_type == ActionType.CLINICAL_TRIAL_LOOKUP:
        parameters = {"source": "ClinicalTrials_gov"}
    elif action_type == ActionType.TOXICITY_PANEL:
        parameters = {"source": "ToxCast"}
    elif action_type == ActionType.OFF_TARGET_SCREEN:
        parameters = {"source": "SafetyPanel"}
    elif action_type == ActionType.PATIENT_STRATIFICATION:
        parameters = {"source": "ClinVar"}
    elif action_type == ActionType.LITERATURE_SEARCH:
        parameters = {"query": f"{obs.target_gene} {obs.indication}".strip()}
    elif action_type == ActionType.COMPETITOR_LANDSCAPE:
        parameters = {"source": "DrugBank"}
    elif action_type == ActionType.IN_VITRO_ASSAY:
        parameters = {"panel": "InVitroPanel"}
    elif action_type == ActionType.IN_VIVO_MODEL:
        parameters = {"model": "MouseModel"}
    elif action_type == ActionType.CRISPR_KNOCKOUT:
        parameters = {"panel": "DepMap"}
    elif action_type == ActionType.BIOMARKER_CORRELATION:
        parameters = {"source": "BiomarkerPanel"}
    elif action_type == ActionType.FLAG_RED_FLAG:
        parameters = {"note": "potential concern noted by the agent"}
    elif action_type == ActionType.REQUEST_EXPERT_REVIEW:
        parameters = {"focus": "current_dossier"}
    elif action_type == ActionType.SUBMIT_VALIDATION_REPORT:
        final_decision, confidence = _heuristic_decision(obs)
        reasoning = (
            f"Submit {final_decision} with confidence {confidence:.2f} "
            "based on the dossier."
        )

    return DrugTargetAction(
        action_type=action_type,
        parameters=parameters,
        reasoning=reasoning,
        final_decision=final_decision,
        confidence=confidence,
    )


def run_episode(
    env: DrugTargetEnvironment,
    episode_id: str,
    policy: str,
    max_steps: int | None = None,
) -> Trajectory:
    obs = env.reset()
    traj = Trajectory(
        episode_id=episode_id,
        task={
            "target_gene": obs.target_gene,
            "indication": obs.indication,
            "disease_context": obs.disease_context,
            "credits_total": obs.credits_total,
        },
        metadata={
            "policy": policy,
        },
    )

    done = obs.done
    step_num = 0
    while not done:
        if max_steps is not None and step_num >= max_steps:
            break

        history = [
            ActionType(rec["action_type"]) for rec in obs.pipeline_history
        ]
        action_type = pick_action(policy, step_num, history)
        action = build_drug_target_action(action_type=action_type, obs=obs)

        obs = env.step(action)
        reward = obs.reward
        done = obs.done
        step_num += 1

        traj.add_step(
            action=action,
            observation=obs,
            reward=reward,
            done=done,
            reward_breakdown=obs.step_reward_breakdown,
        )

        print(
            f"  step={obs.step_index:02d} "
            f"action={action_type.value:>28} "
            f"reward={reward:+.3f}"
        )

    return traj


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = DrugTargetEnvironment(scenario_name=args.scenario_name)
    trajectories: List[Trajectory] = []

    print(
        f"Starting rollout collection: episodes={args.episodes}, policy={args.policy}"
    )
    for ep in range(args.episodes):
        print(f"Episode {ep + 1}/{args.episodes}")
        traj = run_episode(
            env=env,
            episode_id=str(uuid.uuid4()),
            policy=args.policy,
            max_steps=args.max_steps,
        )
        traj.save(out_dir / f"{traj.episode_id}.json")
        trajectories.append(traj)

    dataset = TrajectoryDataset(trajectories)
    stats = EvaluationSuite.online_metrics(trajectories)

    print("\nRun complete.")
    print(f"Saved trajectories to: {out_dir}")
    print("Online metrics:")
    for metric in stats:
        print(f"  - {metric.name}: {metric.value:.4f}")

    print(f"Summary: {dataset.summary()}")


if __name__ == "__main__":
    main()
