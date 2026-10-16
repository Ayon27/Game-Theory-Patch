"""
Comprehensive Pipeline Test Suite
=================================
Verifies dataset transformations, model forward/backward passes,
loss alignment, attack perturbation generation, and minimax game solving.
"""

import sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.utils import patchify, label_patch, get_auc
from datasets.pseudo_anomaly import AnomalyGenerator
from models.wideresnet import build_wrn_model, build_ramp_model
from models.dino_patchguard import build_dino_model
from models.model_wrapper import get_model, ExpertWrapper
from training.losses import UnifiedLoss, trades_loss, SmoothCrossEntropyLoss, ramp_loss
from training.train_adversarial import get_parameter_groups
from attacks.attack_suite import (
    PatchAttackLoss,
    generate_pgd_adversarial,
    generate_apgd_adversarial,
    generate_mim_adversarial,
    generate_ae_saga_adversarial
)
from game_theory.solver import solve_minimax_game
from game_theory.aggregator import EnsembleExpert


def test_dm_improves_at_trades():
    print("Testing DM-Improves-AT Components (TRADES Loss, Smooth CE, Parameter Groups)...")
    # 1. Smooth Cross-Entropy
    smooth_ce = SmoothCrossEntropyLoss(label_smoothing=0.1)
    dummy_logits = torch.randn(4, 2, requires_grad=True)
    dummy_targets = torch.tensor([0, 1, 0, 1])
    sc_loss = smooth_ce(dummy_logits, dummy_targets)
    assert sc_loss.item() > 0, "Smooth CE loss must be positive"
    sc_loss.backward()
    assert dummy_logits.grad is not None, "Gradient must flow through Smooth CE"

    # 2. TRADES Loss (Image + Patch + KL consistency)
    model = build_wrn_model(num_classes=2, depth=16, width=2, patches_per_side=16, mode="both", pretrained=False, device="cpu")
    x_natural = torch.clamp(torch.randn(2, 3, 224, 224), 0.0, 1.0)
    y = torch.tensor([0, 1])
    masks = torch.zeros(2, 256)
    masks[1, :10] = 1.0

    total_loss, metrics = trades_loss(
        model=model,
        x_natural=x_natural,
        y=y,
        masks=masks,
        step_size=2.0 / 255.0,
        epsilon=8.0 / 255.0,
        perturb_steps=2,
        beta=5.0,
        label_smoothing=0.1,
        mode="both"
    )
    assert total_loss.item() > 0, "TRADES loss must be positive"
    assert "clean_loss" in metrics and "robust_loss" in metrics
    total_loss.backward()

    # 3. Parameter Groups (decay vs 0-decay)
    param_groups = get_parameter_groups(model, weight_decay=5e-4)
    assert len(param_groups) == 2, "Expected 2 parameter groups"
    assert param_groups[0]["weight_decay"] == 5e-4
    assert param_groups[1]["weight_decay"] == 0.0
    print("  -> DM-Improves-AT TRADES PASSED.")


def test_datasets_and_spatial_utils():
    print("Testing Datasets & Spatial Utilities...")
    dummy_img = torch.randn(2, 3, 224, 224)
    dummy_mask = torch.zeros(2, 1, 224, 224)
    dummy_mask[0, 0, 10:40, 10:40] = 1.0  # Anomaly in first sample

    # 1. Patchify
    patches = patchify(dummy_mask, patch_size=14)
    assert patches.shape == (2, 256, 1, 14, 14), f"Unexpected patch shape: {patches.shape}"

    # 2. Label Patch
    patch_labels = label_patch(patches)
    assert patch_labels.shape == (2, 256), f"Unexpected patch labels shape: {patch_labels.shape}"
    assert patch_labels[0].sum() > 0, "Expected anomalous patches in sample 0"
    assert patch_labels[1].sum() == 0, "Expected zero anomalous patches in sample 1"

    # 3. AUROC metric
    dummy_scores = [torch.randn(2, 256)]
    dummy_labels = [torch.tensor([1, 0])]
    dummy_masks = [dummy_mask]
    img_auc, pix_auc = get_auc(dummy_scores, dummy_labels, dummy_masks, patches_per_side=16)
    assert 0.0 <= img_auc <= 1.0, f"Invalid Image AUROC: {img_auc}"
    assert 0.0 <= pix_auc <= 1.0, f"Invalid Pixel AUROC: {pix_auc}"

    # 4. Anomaly Generator
    gen = AnomalyGenerator(dataset_name="visa", class_name="candle")
    fg_mask = torch.ones(2, 224, 224)
    aug_imgs, aug_masks = gen(dummy_img, fg_mask)
    assert aug_imgs.shape == (2, 3, 224, 224), f"Unexpected aug_imgs shape: {aug_imgs.shape}"
    assert aug_masks.shape == (2, 1, 224, 224), f"Unexpected aug_masks shape: {aug_masks.shape}"
    print("  -> Datasets & Spatial Utilities PASSED.")


def test_models_forward_and_backward():
    print("Testing Models (Diffusion, RAMP, DINO)...")
    dummy_input = torch.randn(2, 3, 224, 224, requires_grad=True)

    # 1. WRN Model
    wrn_model = build_wrn_model(num_classes=2, depth=16, width=2, patches_per_side=16, mode="both", pretrained=False, device="cpu")
    logits, patch_scores = wrn_model(dummy_input)
    assert logits.shape == (2, 2), f"Unexpected logits shape: {logits.shape}"
    assert patch_scores.shape == (2, 256), f"Unexpected patch scores shape: {patch_scores.shape}"

    wrn_model.set_mode("image")
    assert wrn_model(dummy_input).shape == (2, 2)
    wrn_model.set_mode("patch")
    assert wrn_model(dummy_input).shape == (2, 256)

    # Verify backward gradient flow
    wrn_model.set_mode("both")
    loss = logits.sum() + patch_scores.sum()
    loss.backward()
    assert dummy_input.grad is not None, "Gradient did not flow to dummy input!"
    dummy_input.grad.zero_()

    # 2. RAMP Model
    ramp_model = build_ramp_model(num_classes=2, depth=16, width=2, patches_per_side=16, mode="both", pretrained=False, device="cpu")
    r_logits, r_scores = ramp_model(dummy_input)
    assert r_logits.shape == (2, 2)
    assert r_scores.shape == (2, 256)

    # 3. DINO Model & Attention Regularization
    dino_model = build_dino_model(image_size=224, mode="both", device="cpu")
    d_logits, d_scores = dino_model(dummy_input, use_reg=True)
    assert d_logits.shape == (2, 2)
    assert d_scores.shape == (2, 256)
    reg_loss = dino_model.get_attention_regularization_loss()
    assert isinstance(reg_loss, torch.Tensor)
    assert reg_loss.item() >= 0.0, "Attention regularization penalty must be non-negative"

    # 4. ExpertWrapper & Model Factory
    wrapper = get_model(model_name="wrn", training_type="standard", mode="both", image_size=224, pretrained=False, device="cpu")
    w_logits, w_scores = wrapper(dummy_input)
    assert w_logits.shape == (2, 2)
    assert w_scores.shape == (2, 256)

    # 5. DINO ExpertWrapper Regularization Delegation
    dino_wrapper = get_model(model_name="dino", mode="both", image_size=224, device="cpu")
    dino_wrapper(dummy_input, use_reg=True)
    d_reg = dino_wrapper.get_attention_regularization_loss()
    assert d_reg.item() >= 0.0
    print("  -> Models Forward, Backward & Attention Reg PASSED.")


def test_loss_alignment():
    print("Testing Loss Alignment across Formulations...")
    dummy_logits = torch.randn(2, 2, requires_grad=True)
    dummy_patch_scores = torch.randn(2, 256, requires_grad=True)
    dummy_labels = torch.tensor([0, 1])
    dummy_patch_masks = torch.zeros(2, 256)
    dummy_patch_masks[1, :20] = 1.0

    # Image loss
    u_loss_img = UnifiedLoss(mode="image")
    loss_img = u_loss_img(dummy_logits, image_labels=dummy_labels)
    assert loss_img.item() > 0, "Image loss must be positive"

    # Patch loss
    u_loss_patch = UnifiedLoss(mode="patch")
    loss_patch = u_loss_patch(dummy_patch_scores, patch_masks=dummy_patch_masks)
    assert loss_patch.item() > 0, "Patch loss must be positive"

    # Both loss
    u_loss_both = UnifiedLoss(mode="both")
    loss_both = u_loss_both((dummy_logits, dummy_patch_scores), dummy_labels, dummy_patch_masks)
    assert loss_both.item() > 0

    # Attack loss
    p_att_loss = PatchAttackLoss()
    indiv_loss, total_loss = p_att_loss(dummy_patch_scores, dummy_patch_masks)
    assert indiv_loss.shape == (2,)
    assert total_loss.item() != 0
    print("  -> Loss Alignment PASSED.")


def test_attacks():
    print("Testing Adversarial Attacks (PGD, MIM, APGD, AE-SAGA)...")
    model = build_wrn_model(num_classes=2, depth=16, width=2, patches_per_side=16, mode="both", pretrained=False, device="cpu")
    images = torch.clamp(torch.randn(2, 3, 224, 224), 0.0, 1.0)
    labels = torch.tensor([0, 1])
    masks = torch.zeros(2, 256)

    # 1. PGD
    adv_pgd = generate_pgd_adversarial(model, images, labels=labels, masks=masks, epsilon=8/255, steps=2, mode="both")
    assert adv_pgd.shape == images.shape
    assert (adv_pgd - images).abs().max() <= (8/255 + 1e-5), "PGD perturbation exceeded epsilon"

    # 2. MIM
    adv_mim = generate_mim_adversarial(model, images, labels=labels, masks=masks, epsilon=8/255, steps=2, mode="both")
    assert adv_mim.shape == images.shape
    assert (adv_mim - images).abs().max() <= (8/255 + 1e-5), "MIM perturbation exceeded epsilon"

    # 3. APGD
    adv_apgd = generate_apgd_adversarial(model, images, labels=labels, masks=masks, epsilon=8/255, n_iter=5, mode="both")
    assert adv_apgd.shape == images.shape
    assert (adv_apgd - images).abs().max() <= (8/255 + 1e-5), "APGD perturbation exceeded epsilon"

    # 4. AE-SAGA on ensemble
    model2 = build_ramp_model(num_classes=2, depth=16, width=2, patches_per_side=16, mode="both", pretrained=False, device="cpu")
    adv_ae = generate_ae_saga_adversarial([model, model2], images, labels=labels, masks=masks, epsilon=8/255, steps=2, mode="both")
    assert adv_ae.shape == images.shape
    assert (adv_ae - images).abs().max() <= (8/255 + 1e-5), "AE-SAGA perturbation exceeded epsilon"
    print("  -> Adversarial Attacks PASSED.")


def test_game_theory_minimax_solver():
    print("Testing Game-Theoretic Minimax Solver...")
    # Synthetic payoff table (3 defenses x 4 attacks)
    # Payoffs in [0, 1] representing accuracy / AUROC
    payoff_matrix = np.array([
        [0.90, 0.20, 0.70, 0.40],  # Defense 1 (e.g. WRN)
        [0.85, 0.75, 0.25, 0.45],  # Defense 2 (e.g. RAMP)
        [0.88, 0.55, 0.55, 0.60],  # Defense 3 (e.g. Ensemble)
    ])
    def_names = ["WRN", "RAMP", "Ensemble"]
    att_names = ["Clean", "PGD_Linf", "APGD_Linf", "AE_SAGA"]

    sol = solve_minimax_game(payoff_matrix, def_names, att_names)

    v_star = sol["game_value"]
    p_star = list(sol["defender_distribution"].values())
    q_star = list(sol["attacker_distribution"].values())

    assert 0.0 <= v_star <= 1.0, f"Game value out of bounds: {v_star}"
    assert abs(sum(p_star) - 1.0) < 1e-4, f"p* does not sum to 1: {sum(p_star)}"
    assert abs(sum(q_star) - 1.0) < 1e-4, f"q* does not sum to 1: {sum(q_star)}"
    assert sol["game_advantage"] >= -1e-6, f"Minimax advantage cannot be negative: {sol['game_advantage']}"

    # Verify EnsembleExpert
    m1 = build_wrn_model(num_classes=2, depth=16, width=2, patches_per_side=16, mode="both", pretrained=False, device="cpu")
    m2 = build_ramp_model(num_classes=2, depth=16, width=2, patches_per_side=16, mode="both", pretrained=False, device="cpu")
    ens = EnsembleExpert([m1, m2], name="WRN+RAMP", aggregation="softmax_avg", mode="both")
    dummy_x = torch.randn(2, 3, 224, 224)
    ens_logits, ens_scores = ens(dummy_x)
    assert ens_logits.shape == (2, 2)
    assert ens_scores.shape == (2, 256)
    print("  -> Game-Theoretic Minimax Solver PASSED.")


def test_evaluate_dataloader_percentage_scale():
    print("Testing evaluate_dataloader percentage scaling...")
    model = build_wrn_model(num_classes=2, depth=16, width=2, patches_per_side=16, mode="both", pretrained=False, device="cpu")
    wrapper = ExpertWrapper(model=model, model_name="wrn", mode="both", device="cpu")

    dummy_imgs = torch.clamp(torch.randn(10, 3, 224, 224), 0.0, 1.0)
    dummy_labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    dummy_masks = torch.zeros(10, 256)
    dummy_masks[1, :10] = 1.0
    dummy_masks[3, :10] = 1.0
    dummy_dataset = torch.utils.data.TensorDataset(dummy_imgs, dummy_labels, dummy_masks)
    loader = torch.utils.data.DataLoader(dummy_dataset, batch_size=5)

    metrics = wrapper.evaluate_dataloader(loader, top_k=3, patches_per_side=16)

    for key in ["accuracy", "normal_acc", "anomaly_acc", "precision", "recall", "f1", "image_auroc", "pixel_auroc"]:
        assert key in metrics, f"Metric '{key}' missing from evaluate_dataloader output"
        val = metrics[key]
        assert 0.0 <= val <= 100.0, f"Metric '{key}' value {val} is outside [0.0, 100.0]"

    formatted_acc = f"{metrics.get('accuracy', 0.0):.2f}%"
    assert float(formatted_acc.rstrip('%')) <= 100.0, f"Formatted accuracy exceeds 100%: {formatted_acc}"
    print("  -> evaluate_dataloader percentage scaling PASSED.")


def test_fixes_regression():
    """Regression tests for the bugs fixed on branch fix/loss-eval."""
    print("Testing fix regressions (reg gradient, objectives, APGD, Bernoulli KL, strict load)...")
    import os
    import tempfile
    from training.losses import bernoulli_kl_logits
    from attacks.attack_suite import attack_objective
    from models.model_utils import load_model_weights

    torch.manual_seed(0)
    # 1. Bernoulli KL is exactly zero at equal logits, positive otherwise
    s = torch.randn(4, 256) * 8
    assert bernoulli_kl_logits(s, s).abs().max().item() == 0.0
    assert bernoulli_kl_logits(s, s + 1.0).min().item() >= 0.0

    # 2. Attention regularizer reaches the backbone through trades_loss
    dino = build_dino_model(image_size=224, mode="both", pretrained=False, device="cpu")
    x = torch.rand(2, 3, 224, 224)
    y = torch.tensor([0, 1])
    m = torch.zeros(2, 256); m[1, :8] = 1.0
    qkv = dino.feature_extractor.pretrained_model.blocks[11].attn.qkv.weight
    grads = []
    for alpha in (0.0, 1.0):
        dino.zero_grad()
        loss, met = trades_loss(dino, x, y, m, perturb_steps=1, beta=1.0, use_reg=True, reg_alpha=alpha,
                                reg_type="kl_uniform", inner_obj="kl+threat", lambda_score=1.0)
        loss.backward()
        grads.append(qkv.grad.clone())
    assert met["reg_loss"] > 0, "attention regularizer inactive"
    assert not torch.allclose(grads[0], grads[1]), "reg_alpha does not change the backbone gradient"

    # 3. Robust loss is ~0 at eps=0 in eval mode (no dropout)
    dino.eval()
    _, met0 = trades_loss(dino, x, y, m, epsilon=0.0, perturb_steps=1, beta=1.0, use_reg=False)
    assert met0["robust_loss"] < 1e-5, met0["robust_loss"]

    # 4. Objectives are per-sample, and APGD runs at the default iteration count
    out = dino(x)
    for obj in ("detection", "flip", "head", "detection+flip"):
        assert attack_objective(out, y, m, obj).shape == (2,), obj
    adv = generate_apgd_adversarial(dino, x, y, m, epsilon=8 / 255, n_iter=40, mode="both", objective="detection")
    assert (adv - x).abs().max() <= 8 / 255 + 1e-5
    with torch.no_grad():
        l0 = attack_objective(dino(x), y, m, "detection")
        l1 = attack_objective(dino(adv), y, m, "detection")
    assert (l1 >= l0 - 1e-4).all(), "APGD decreased the objective"

    # 5. Strict loading rejects mismatched state dicts
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "bad.pth")
        sd = dino.state_dict(); sd.pop("image_head.weight")
        torch.save(sd, p)
        try:
            load_model_weights(build_dino_model(pretrained=False, device="cpu"), p, strict=True)
            raise AssertionError("strict load should have failed")
        except RuntimeError:
            pass
    print("  -> Fix regressions PASSED.")


def test_dino_ramp_loss():
    print("Testing DINO-RAMP Loss Components (Multi-Norm APGD/PGD, Max-Loss, Robust KL, Logit Pairing)...")
    dino_wrapper = get_model(model_name="dino", training_type="ramp", mode="both", image_size=224, pretrained=False, device="cpu")
    assert dino_wrapper.model_name == "DINO-RAMP", f"Expected model_name 'DINO-RAMP', got '{dino_wrapper.model_name}'"

    x_natural = torch.clamp(torch.randn(2, 3, 224, 224), 0.0, 1.0)
    y = torch.tensor([0, 1])
    masks = torch.zeros(2, 256)
    masks[1, :10] = 1.0

    total_loss, metrics = ramp_loss(
        model=dino_wrapper,
        x_natural=x_natural,
        y=y,
        masks=masks,
        source_norm="linf",
        target_norm="l1",
        epsilon_source=8.0 / 255.0,
        epsilon_target=255.0,
        step_train=2,
        beta=6.0,
        lambda_lp=1.5,
        inner_obj="ce",
        attack_method="pgd",
        label_smoothing=0.1,
        pos_weight=3.0,
        mode="both",
        use_reg=True,
        reg_alpha=1.0,
        reg_type="kl_uniform",
    )
    assert total_loss.item() > 0, "RAMP loss must be positive"
    assert "loss_total" in metrics and "lp_loss" in metrics and "robust_loss" in metrics
    total_loss.backward()
    grad_found = any(p.grad is not None for p in dino_wrapper.parameters())
    assert grad_found, "Gradient must flow through RAMP loss to DINO parameters"
    print("  -> DINO-RAMP Loss & Multi-Task Pairing PASSED.")



if __name__ == "__main__":
    print("\n=======================================================")
    print("RUNNING REFACTORED PIPELINE VERIFICATION TESTS")
    print("=======================================================\n")
    test_datasets_and_spatial_utils()
    test_models_forward_and_backward()
    test_evaluate_dataloader_percentage_scale()
    test_loss_alignment()
    test_dm_improves_at_trades()
    test_attacks()
    test_game_theory_minimax_solver()
    test_fixes_regression()
    test_dino_ramp_loss()
    print("\n=======================================================")
    print("ALL VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("=======================================================\n")
