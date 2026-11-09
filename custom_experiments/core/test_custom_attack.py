import seed
import sys
import os
import argparse
import torch
from torchvision.utils import save_image

# Add patchguard and attacks to path so we can import from them
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'patchguard'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'attacks'))

from patchguard import PatchGuard
from utils import get_dataloader, load_model, patchify, label_patch, get_auc

from pgd_l0_patchguard import pgd_l0_attack_patchguard
from apgd_l1_patchguard import apgd_l1_attack_patchguard
from apgd_l2_patchguard import apgd_l2_attack_patchguard
from apgd_linf_patchguard import apgd_linf_attack_patchguard

# <repo>/custom_experiments/saved_samples (was a hardcoded Project_Patch path)
SAVED_SAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_samples")

def test_custom_attack(model, test_loader, device, args):
    model.eval()

    test_scores = []
    test_labels = []
    test_masks = []
    saved_count = 0

    base_save_dir = SAVED_SAMPLES_DIR
    if getattr(args, 'save_exp_name', ''):
        base_save_dir = os.path.join(base_save_dir, args.save_exp_name)
    
    # Determine the attack spec string for saving directory
    if args.attack_type == "PGD_L0":
        attack_spec = f"PGD_L0_sparsity_{args.sparsity}_steps_{args.num_steps_l0}"
    elif args.attack_type == "APGD_L1":
        attack_spec = f"APGD_L1_eps_{args.epsilon_l1}_niter_{args.n_iter_l1}"
    elif args.attack_type == "APGD_L2":
        attack_spec = f"APGD_L2_eps_{args.epsilon_l2}_niter_{args.n_iter_l2}"
    elif args.attack_type == "APGD_Linf":
        attack_spec = f"APGD_Linf_eps_{args.epsilon_linf}_niter_{args.n_iter_linf}"
    else:
        attack_spec = f"{args.attack_type}_unknown"

    save_dir = os.path.join(
        base_save_dir,
        args.class_name,
        attack_spec
    )
    os.makedirs(save_dir, exist_ok=True)

    with torch.no_grad():
        for batch in test_loader:
            clean_images = batch[0].clone()
            images, labels = batch[0].to(device), batch[1].to(device)
            masks_pixel = batch[2].to(device)

            # Convert pixel masks to patch masks for attack loss
            patch_masks = label_patch(patchify(masks_pixel, model.patch_size)).to(device)

            with torch.set_grad_enabled(True):
                if args.attack_type == "PGD_L0":
                    adv_images = pgd_l0_attack_patchguard(
                        model=model, images=images, masks=patch_masks, 
                        sparsity=args.sparsity, num_steps=args.num_steps_l0, 
                        step_size=args.step_size_l0, n_restarts=args.n_restarts, device=device
                    )
                elif args.attack_type == "APGD_L1":
                    adv_images = apgd_l1_attack_patchguard(
                        model=model, images=images, masks=patch_masks, 
                        epsilon=args.epsilon_l1, n_iter=args.n_iter_l1, 
                        n_restarts=args.n_restarts, device=device
                    )
                elif args.attack_type == "APGD_L2":
                    n_restarts_l2 = args.n_restarts_l2 if args.n_restarts_l2 is not None else args.n_restarts
                    adv_images = apgd_l2_attack_patchguard(
                        model=model, images=images, masks=patch_masks, 
                        epsilon=args.epsilon_l2, n_iter=args.n_iter_l2, 
                        n_restarts=n_restarts_l2, device=device
                    )
                elif args.attack_type == "APGD_Linf":
                    adv_images = apgd_linf_attack_patchguard(
                        model=model, images=images, masks=patch_masks, 
                        epsilon=args.epsilon_linf / 255.0, n_iter=args.n_iter_linf, 
                        n_restarts=args.n_restarts_linf, device=device
                    )
                else:
                    raise ValueError(f"Unknown attack_type: {args.attack_type}")

            # Save the first 10 adversarial samples
            batch_size = images.shape[0]
            for i in range(batch_size):
                if saved_count >= 10:
                    break

                idx = saved_count
                
                # 1. Save original clean image
                save_image(clean_images[i], os.path.join(save_dir, f"sample_{idx}_clean.png"))
                
                # 2. Save adversarial perturbed image
                save_image(adv_images[i].cpu(), os.path.join(save_dir, f"sample_{idx}_adv.png"))
                
                # 3. Save ground-truth mask
                save_image(masks_pixel[i].cpu(), os.path.join(save_dir, f"sample_{idx}_mask.png"))
                
                # 4. Save normalized absolute difference (perturbation heatmap)
                diff = torch.abs(adv_images[i].cpu() - clean_images[i])
                if diff.max() > 0:
                    diff = diff / diff.max()
                save_image(diff, os.path.join(save_dir, f"sample_{idx}_diff.png"))

                saved_count += 1

            # Get scores on adversarial images
            scores = model(adv_images)
            test_scores.append(scores.cpu())
            test_labels.append(labels.cpu())
            test_masks.append(masks_pixel.cpu())

    image_auc, pixel_auc = get_auc(
        test_scores, test_labels, test_masks,
        model.patches_per_side, args.smoothing_sigma, args.smoothing_radius, args.top_k
    )

    return image_auc, pixel_auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_exp_name", type=str, default="", help="Experiment name to organize saved samples")
    parser.add_argument("--attack_type", type=str, required=True, choices=["PGD_L0", "APGD_L1", "APGD_L2", "APGD_Linf"])
    parser.add_argument("--class_name", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="visa")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    
    # Model/Data args
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--test_batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--smoothing_sigma", type=int, default=6)
    parser.add_argument("--smoothing_radius", type=int, default=7)
    
    # Feature extractor config
    parser.add_argument("--hf_path", type=str, default='vit_small_patch14_dinov2.lvd142m')
    parser.add_argument("--feature_layers", type=int, nargs='+', default=[12])
    parser.add_argument("--reg_layers", type=int, nargs='+', default=[6, 9, 12])
    parser.add_argument("--hidden_dim", type=int, default=2048)
    parser.add_argument("--dsc_layers", type=int, default=1)
    parser.add_argument("--dsc_heads", type=int, default=4)
    
    # Attack Hyperparameters
    parser.add_argument("--sparsity", type=float, default=20.0)
    parser.add_argument("--num_steps_l0", type=int, default=30)
    parser.add_argument("--step_size_l0", type=float, default=20.0)
    
    parser.add_argument("--epsilon_l1", type=float, default=2000.0)
    parser.add_argument("--n_iter_l1", type=int, default=500)
    
    parser.add_argument("--epsilon_l2", type=float, default=3.0)
    parser.add_argument("--n_iter_l2", type=int, default=200)
    parser.add_argument("--n_restarts_l2", type=int, default=None)
    
    parser.add_argument("--epsilon_linf", type=float, default=8.0)
    parser.add_argument("--n_iter_linf", type=int, default=200)
    parser.add_argument("--n_restarts_linf", type=int, default=1)
    
    parser.add_argument("--n_restarts", type=int, default=1)
    
    args = parser.parse_args()

    device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    model = PatchGuard(args, device).to(device)
    
    ckpt_path = os.path.join(args.checkpoint_dir, f"patchguard_{args.dataset}_{args.class_name}.pth")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found at {ckpt_path}")
        return

    load_model(model, ckpt_path)
    
    _, test_loader = get_dataloader(
        args.image_size, args.dataset_dir, args.dataset, args.class_name,
        args.train_batch_size, args.test_batch_size, args.num_workers, args.seed
    )

    image_auc, pixel_auc = test_custom_attack(model, test_loader, device, args)
    
    print("=" * 30)
    print("ADVERSARIAL EVALUATION RESULT")
    print("=" * 30)
    print(f"| Image-level AUC | {image_auc:.4f} |")
    print(f"| Pixel-level AUC | {pixel_auc:.4f} |")

if __name__ == "__main__":
    main()
