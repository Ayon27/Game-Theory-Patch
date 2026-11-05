import os
import sys

# Add core to path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'core'))
import seed
import re
import matplotlib.pyplot as plt
from config import LOGS_DIR

def main():
    # Written by training/train_clean_model.py (per dataset, under custom_experiments/logs/<dataset>/)
    log_file = os.path.join(LOGS_DIR, "train_model1.log")
    out_dir = LOGS_DIR
    
    if not os.path.exists(log_file):
        print(f"Log file {log_file} not found.")
        return
        
    with open(log_file, "r") as f:
        content = f.read()
        
    # Split content by classes
    classes_data = content.split("Training Class: ")
    
    for class_data in classes_data[1:]:
        lines = class_data.split("\n")
        if not lines:
            continue
        class_name = lines[0].strip()
        
        epochs = []
        losses = []
        
        for line in lines[1:]:
            match = re.search(r"Epoch (\d+)/\d+ - Loss: ([0-9.e-]+)", line)
            if match:
                epochs.append(int(match.group(1)))
                loss_val = match.group(2)
                try:
                    losses.append(float(loss_val))
                except ValueError:
                    pass
                    
        if epochs and losses:
            min_len = min(len(epochs), len(losses))
            epochs = epochs[:min_len]
            losses = losses[:min_len]
            
            plt.figure(figsize=(10, 5))
            plt.plot(epochs, losses, label="Training Loss (BCE)", color="royalblue", linewidth=2)
            plt.title(f"Training Loss Curve: {class_name}", fontsize=14)
            plt.xlabel("Epochs", fontsize=12)
            plt.ylabel("Loss", fontsize=12)
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.legend(fontsize=12)
            
            plot_path = os.path.join(out_dir, f"loss_plot_{class_name}.png")
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Plot saved for {class_name} to {plot_path}")

if __name__ == "__main__":
    main()
