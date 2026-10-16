"""
Game Payoff Matrix Evaluator
============================
Constructs the complete empirical payoff table across defense experts
(single models and ensembles) and attack vectors (Clean, PGD, APGD, MIM, AE-SAGA).
"""

import itertools
import numpy as np
import torch
from typing import Dict, List

from configs.default_config import DEFAULT_CONFIG
from .aggregator import EnsembleExpert
from .solver import solve_minimax_game
from attacks.attack_suite import (
    generate_pgd_adversarial,
    generate_apgd_adversarial,
    generate_mim_adversarial,
    generate_ae_saga_adversarial
)
from datasets.utils import get_auc, patchify, label_patch


def evaluate_defense_under_attack(defense_model: torch.nn.Module,
                                  data_loader,
                                  attack_name: str,
                                  attack_models: List[torch.nn.Module],
                                  epsilon: float = DEFAULT_CONFIG["epsilon_test"],
                                  steps: int = DEFAULT_CONFIG["step_test"],
                                  mode: str = DEFAULT_CONFIG["mode"],
                                  device: str = DEFAULT_CONFIG["device"],
                                  top_k: int = DEFAULT_CONFIG["top_k_patch"],
                                  objective: str = "detection",
                                  attack_weights: List[float] = None) -> Dict[str, float]:
    """
    Evaluates a specific defense model against a specific attack vector across a DataLoader.
    """
    defense_model.eval()
    for m in attack_models:
        m.eval()

    # Force 'both' mode during game evaluation to ensure image_auroc is always computed
    original_mode = getattr(defense_model, 'mode', mode)
    if hasattr(defense_model, 'set_mode'):
        defense_model.set_mode("both")
    eval_mode = "both"

    total_samples = 0
    correct_samples = 0
    test_scores = []
    test_labels = []
    test_masks = []

    for batch in data_loader:
        clean_images = batch[0].to(device)
        labels = batch[1].to(device)
        masks = batch[2].to(device)
        bs = clean_images.size(0)

        # Compute patch-level masks for patch-guided attacks
        if masks.dim() == 3:
            mask_4d = masks.unsqueeze(1)
        else:
            mask_4d = masks
        patch_size = getattr(defense_model, "patch_size", DEFAULT_CONFIG.get("patch_size", 14))
        patch_masks = label_patch(patchify(mask_4d, patch_size=patch_size)).to(device)

        # Generate adversarial perturbed images based on attack_name
        if attack_name == "Clean":
            images_in = clean_images
        elif attack_name == "PGD_Linf":
            images_in = generate_pgd_adversarial(
                objective=objective,
                model=attack_models[0],
                images=clean_images,
                labels=labels,
                masks=patch_masks,
                epsilon=epsilon,
                steps=steps,
                mode=mode,
                norm="linf"
            )
        elif attack_name == "APGD_Linf":
            images_in = generate_apgd_adversarial(
                objective=objective,
                model=attack_models[0],
                images=clean_images,
                labels=labels,
                masks=patch_masks,
                epsilon=epsilon,
                n_iter=steps,
                norm="linf",
                mode=mode
            )
        elif attack_name == "MIM":
            images_in = generate_mim_adversarial(
                objective=objective,
                model=attack_models[0],
                images=clean_images,
                labels=labels,
                masks=patch_masks,
                epsilon=epsilon,
                steps=steps,
                mode=mode
            )
        elif attack_name == "AE_SAGA":
            images_in = generate_ae_saga_adversarial(
                objective=objective,
                models=attack_models,
                weights=attack_weights,
                images=clean_images,
                labels=labels,
                masks=patch_masks,
                epsilon=epsilon,
                steps=steps,
                mode=mode
            )
        else:
            raise ValueError(f"Unknown attack: {attack_name}")

        with torch.no_grad():
            outputs = defense_model(images_in)

            if eval_mode == "image":
                logits = outputs
                preds = logits.argmax(dim=-1)
                correct_samples += (preds == labels).sum().item()
                total_samples += bs

            elif eval_mode == "patch":
                patch_scores = outputs
                test_scores.append(patch_scores.cpu())
                test_labels.append(labels.cpu())
                test_masks.append(masks.cpu())

            else:  # 'both'
                logits, patch_scores = outputs
                preds = logits.argmax(dim=-1)
                correct_samples += (preds == labels).sum().item()
                total_samples += bs
                test_scores.append(patch_scores.cpu())
                test_labels.append(labels.cpu())
                test_masks.append(masks.cpu())

    results = {}
    if eval_mode in ["image", "both"]:
        results["accuracy"] = float(correct_samples / total_samples if total_samples > 0 else 0.0)

    if eval_mode in ["patch", "both"] and len(test_scores) > 0:
        patches_per_side = getattr(defense_model, "patches_per_side", 16)
        img_auc, pix_auc = get_auc(test_scores, test_labels, test_masks,
                                   patches_per_side=patches_per_side, top_k=top_k)
        results["image_auroc"] = float(img_auc)
        results["pixel_auroc"] = float(pix_auc)

    # Restore original mode
    if hasattr(defense_model, 'set_mode'):
        defense_model.set_mode(original_mode)

    return results


def run_game_theoretic_evaluation(defense_experts: Dict[str, torch.nn.Module],
                                  test_loader,
                                  epsilon: float = DEFAULT_CONFIG["epsilon_test"],
                                  steps: int = DEFAULT_CONFIG["step_test"],
                                  game_n: int = DEFAULT_CONFIG["game_n"],
                                  mode: str = DEFAULT_CONFIG["mode"],
                                  aggregation: str = DEFAULT_CONFIG["aggregation"],
                                  device: str = DEFAULT_CONFIG["device"]) -> Dict:
    """
    Evaluates all defense models and their combinations against all attack vectors,
    builds the payoff matrix, and solves for the minimax equilibrium.
    """
    # ─── 1. Build Defense Strategy Set (Single models + Ensembles) ───
    defense_strategies = {}
    for name, exp in defense_experts.items():
        defense_strategies[name] = exp

    if game_n >= 2 and len(defense_experts) >= 2:
        for r in range(2, min(game_n + 1, len(defense_experts) + 1)):
            for comb in itertools.combinations(defense_experts.keys(), r):
                ens_name = "+".join(comb)
                ens_models = [defense_experts[k] for k in comb]
                defense_strategies[ens_name] = EnsembleExpert(
                    experts=ens_models,
                    name=ens_name,
                    aggregation=aggregation,
                    mode=mode
                )

    # ─── 2. Define Attack Strategies ───
    # Primary attacks evaluated
    attack_types = ["Clean", "PGD_Linf", "APGD_Linf", "MIM", "AE_SAGA"]
    attack_names = []
    # For attacks that target single models, craft against each defense expert
    for a in attack_types:
        if a in ["Clean", "AE_SAGA"]:
            attack_names.append(a)
        else:
            # White-box against every defense strategy, including ensembles (adaptive attacker).
            for strat_name in defense_strategies.keys():
                attack_names.append(f"{a}[{strat_name}]")

    def_list = list(defense_strategies.keys())
    payoff_matrix = np.zeros((len(def_list), len(attack_names)))

    print("\n" + "=" * 75)
    print("EVALUATING GAME-THEORETIC PAYOFF MATRIX")
    print(f"Defenses ({len(def_list)}): {def_list}")
    print(f"Attacks ({len(attack_names)}): {attack_names}")
    print("=" * 75)

    primary_metric_key = "image_auroc"

    for i, def_name in enumerate(def_list):
        defense_model = defense_strategies[def_name]
        print(f"\n[Defense: {def_name}]")

        for j, att_name in enumerate(attack_names):
            # Resolve target model for attack crafting
            if "[" in att_name:
                base_att, target_def = att_name.split("[")
                target_def = target_def.rstrip("]")
                att_models = [defense_strategies[target_def]]
            elif att_name == "AE_SAGA":
                base_att = "AE_SAGA"
                att_models = list(defense_experts.values())
            else:
                base_att = "Clean"
                att_models = list(defense_experts.values())

            eval_res = evaluate_defense_under_attack(
                defense_model=defense_model,
                data_loader=test_loader,
                attack_name=base_att,
                attack_models=att_models,
                epsilon=epsilon,
                steps=steps,
                mode=mode,
                device=device
            )

            val = eval_res.get(primary_metric_key, 0.0)
            payoff_matrix[i, j] = val
            print(f"  vs. {att_name:<25}: {primary_metric_key} = {val * 100:.2f}%")

    # ─── 3. Solve Minimax Equilibrium ───
    game_solution = solve_minimax_game(
        payoff_matrix=payoff_matrix,
        defense_names=def_list,
        attack_names=attack_names
    )

    # ─── 4. Expectation-over-strategy attacker: attack the p*-weighted mixture, add column, re-solve ───
    p_star = [game_solution["defender_distribution"][d] for d in def_list]
    eot_col = np.zeros((len(def_list), 1))
    for i, def_name in enumerate(def_list):
        res = evaluate_defense_under_attack(
            defense_model=defense_strategies[def_name], data_loader=test_loader, attack_name="AE_SAGA",
            attack_models=[defense_strategies[d] for d in def_list], epsilon=epsilon, steps=steps,
            mode=mode, device=device, attack_weights=p_star)
        eot_col[i, 0] = res.get(primary_metric_key, 0.0)
        print(f"  [{def_name}] vs. EOT[p*]: {primary_metric_key} = {eot_col[i, 0] * 100:.2f}%")
    payoff_matrix = np.concatenate([payoff_matrix, eot_col], axis=1)
    attack_names = attack_names + ["EOT[p*]"]
    game_solution = solve_minimax_game(payoff_matrix=payoff_matrix, defense_names=def_list, attack_names=attack_names)

    print("\n" + "=" * 75)
    print("GAME-THEORETIC MINIMAX SOLUTION")
    print("=" * 75)
    print(f"Guaranteed Robust Payoff (v*): {game_solution['game_value'] * 100:.2f}%")
    print(f"Uniform Defense Payoff:        {game_solution['uniform_value'] * 100:.2f}%")
    print(f"Game Advantage:               +{game_solution['game_advantage'] * 100:.2f}%")
    print("\nOptimal Defender Strategy (p*):")
    for name, p in game_solution["defender_distribution"].items():
        if p > 0.001:
            print(f"  • {name:<30}: {p * 100:.2f}%")

    print("\nWorst-Case Attacker Strategy (q*):")
    for name, q in game_solution["attacker_distribution"].items():
        if q > 0.001:
            print(f"  • {name:<30}: {q * 100:.2f}%")
    print("=" * 75)

    return game_solution
