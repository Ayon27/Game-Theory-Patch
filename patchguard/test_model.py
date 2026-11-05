import seed
import os
import torch

from patchguard import PatchGuard
from utils import get_dataloader, load_model, patchify, label_patch, get_auc, display_results
from attack import pgd_attack

# <repo>/custom_experiments/saved_samples (was a hardcoded Project_Patch path)
SAVED_SAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "custom_experiments", "saved_samples")


def test(model, test_loader, device, args, adv_test, epsilon=8/255, steps=10):
    model.eval()

    test_scores = []
    test_labels = []
    test_masks = []

    saved_count = 0

    with torch.no_grad():
        for batch in test_loader:
            clean_images = batch[0].clone()
            images, labels = batch[0].to(device), batch[1].to(device)
            if adv_test:
                masks = label_patch(patchify(batch[2], model.patch_size)).to(device)
                with torch.set_grad_enabled(True):
                    if args.attack_type == "PGD":
                        images = pgd_attack(model, images, masks, epsilon, steps)
                
                # Save the first 10 adversarial samples
                if saved_count < 10:
                    from torchvision.utils import save_image

                    # Organize directory path:
                    # custom_experiments/saved_samples/[<save_exp_name>]/<class_name>/<attack_type>_eps_<epsilon>_steps_<steps>/
                    base_save_dir = SAVED_SAMPLES_DIR
                    if getattr(args, 'save_exp_name', ''):
                        base_save_dir = os.path.join(base_save_dir, args.save_exp_name)
                    
                    save_dir = os.path.join(
                        base_save_dir,
                        args.class_name,
                        f"{args.attack_type}_eps_{epsilon:.4f}_steps_{steps}"
                    )
                    os.makedirs(save_dir, exist_ok=True)

                    batch_size = images.shape[0]
                    for i in range(batch_size):
                        if saved_count >= 10:
                            break

                        idx = saved_count
                        # 1. Save original clean image
                        save_image(clean_images[i], os.path.join(save_dir, f"sample_{idx}_clean.png"))
                        
                        # 2. Save adversarial perturbed image
                        save_image(images[i].cpu(), os.path.join(save_dir, f"sample_{idx}_adv.png"))
                        
                        # 3. Save ground-truth mask
                        save_image(batch[2][i], os.path.join(save_dir, f"sample_{idx}_mask.png"))
                        
                        # 4. Save normalized absolute difference (perturbation heatmap)
                        diff = torch.abs(images[i].cpu() - clean_images[i])
                        if diff.max() > 0:
                            diff = diff / diff.max()
                        save_image(diff, os.path.join(save_dir, f"sample_{idx}_diff.png"))

                        saved_count += 1

            masks = batch[2].to(device)
            scores = model(images)

            test_scores.append(scores.cpu())
            test_labels.append(labels.cpu())
            test_masks.append(masks.cpu())

    image_auc, pixel_auc = get_auc(test_scores, test_labels, test_masks, model.patches_per_side, args.smoothing_sigma, args.smoothing_radius, args.top_k)

    return image_auc, pixel_auc

def run_test(args):
    device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    model = PatchGuard(args, device).to(device)
    load_model(model, args.checkpoint_dir+f"patchguard_{args.dataset}_{args.class_name}.pth")
    _, test_loader = get_dataloader(args.image_size, args.dataset_dir, args.dataset, args.class_name, args.train_batch_size, args.test_batch_size, args.num_workers, args.seed)

    image_auc, pixel_auc = test(model, test_loader, device, args, False)
    display_results({"Image-level AUC":image_auc, "Pixel-level AUC":pixel_auc}, "Clean Performance")

    if args.adv_test:
        epsilons = args.epsilon_test
        step = args.step_test

        for epsilon in epsilons:
            image_auc, pixel_auc = test(model, test_loader, device, args, True, epsilon, step)
            display_results({"Image-level AUC":image_auc, "Pixel-level AUC":pixel_auc}, f"{args.attack_type} attack (eps={epsilon}, step={step})")
