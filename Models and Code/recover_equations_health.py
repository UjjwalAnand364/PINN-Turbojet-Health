import pandas as pd
import numpy as np
import glob
import os

# Point this at the CompressorHealth_final run folder that was already created
RUN_DIR_GLOB = "D:/MTech/Sem3/Hackathon/Outputs/pysr_runs/TurbineHealth_final"  
# If you used the plain original script (no run_name), instead point directly at
# the LAST folder created before you hit Ctrl+C, e.g.:
# RUN_DIR = "D:/MTech/Sem3/Hackathon/outputs/20260715_XXXXXX_XXXXXX"

candidates = glob.glob(RUN_DIR_GLOB)
if not candidates:
    raise FileNotFoundError("Update RUN_DIR_GLOB / RUN_DIR to point at the correct folder")
run_dir = sorted(candidates)[-1]
print(f"Using run folder: {run_dir}")

hof_path = os.path.join(run_dir, "hall_of_fame.csv")
eqs = pd.read_csv(hof_path)
eqs.columns = [c.strip() for c in eqs.columns]
print(eqs)

# Pick equation manually once you see the printed Pareto front --
# choose the complexity you want to report (e.g. the one CV pointed to,
# or eyeball the elbow of the loss-vs-complexity curve).
CHOSEN_COMPLEXITY = 13  # <-- set this after inspecting the printed table above

if CHOSEN_COMPLEXITY is None:
    raise ValueError("Set CHOSEN_COMPLEXITY after inspecting the printed equations above")

row = eqs[eqs['Complexity'] == CHOSEN_COMPLEXITY].iloc[0]
print(f"\nChosen equation (complexity={CHOSEN_COMPLEXITY}):")
print(row['Equation'])
print(f"Loss: {row['Loss']}")

with open(
    "D:/MTech/Sem3/Hackathon/Outputs/model2_TurbineHealth_FinalEqn.txt",
    "w"
) as f:
    f.write("Target: CompressorHealth\n")
    f.write(f"Complexity: {CHOSEN_COMPLEXITY}\n")
    f.write(f"Loss: {row['Loss']:.8f}\n\n")

    f.write("Equation:\n")
    f.write(str(row["Equation"]))

print("\nSaved -> model2_CompressorHealth_equation.txt")