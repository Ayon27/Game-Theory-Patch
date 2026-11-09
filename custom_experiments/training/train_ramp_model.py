"""
Backward-compatibility wrapper for train_ramp_model.py.
Calls train_adv_model.py with --method ramp.
"""
import sys
import subprocess

if __name__ == "__main__":
    cmd = [sys.executable, "training/train_adv_model.py", "--method", "ramp"] + sys.argv[1:]
    sys.exit(subprocess.call(cmd))
