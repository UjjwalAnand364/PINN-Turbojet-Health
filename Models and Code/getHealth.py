import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Input / Output
# ---------------------------------------------------------------------

INPUT_FILE = "Testing.csv"
OUTPUT_FILE = "Testing_HealthPredictions.csv"

# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

# ---------------------------------------------------------------------
# Engineered features
# ---------------------------------------------------------------------

T2_over_Tamb = df["T2_K"] / df["Tamb_K"]
P2_over_Pamb = df["P2_Pa"] / df["Pamb_Pa"]
dT_turb = df["T3_K"] - df["T4_K"]

# ---------------------------------------------------------------------
# Compressor Health
#
# Hc = sqrt(P3 / (Pamb*(T2/Tamb)^3) - 0.1310744)
# ---------------------------------------------------------------------

inside = (
    df["P3_Pa"]
    / (df["Pamb_Pa"] * (T2_over_Tamb ** 3))
    - 0.1310744
)

inside = np.maximum(inside, 0.0)

compressor_health = np.sqrt(inside)

# ---------------------------------------------------------------------
# Combustor Health
#
# Hb = 0.9416813
#      -3.9935172*(P2/Pamb)*((dT_turb-sqrt(P4))/P4)
# ---------------------------------------------------------------------

combustor_health = (
    0.9416813
    - 3.9935172
    * P2_over_Pamb
    * ((dT_turb - np.sqrt(df["P4_Pa"])) / df["P4_Pa"])
)

# ---------------------------------------------------------------------
# Turbine Health
#
# Ht = 0.82963884
#      + (0.08387974*P4)
#        /(Pamb*(T2/Tamb + FuelFlow*Mach))
# ---------------------------------------------------------------------

turbine_health = (
    0.82963884
    + (
        0.08387974
        * df["P4_Pa"]
    )
    / (
        df["Pamb_Pa"]
        * (
            T2_over_Tamb
            + df["FuelFlow_kg_s"] * df["Mach"]
        )
    )
)

# ---------------------------------------------------------------------
# Clip to physical range
# ---------------------------------------------------------------------

compressor_health = np.clip(compressor_health, 0.0, 1.0)
combustor_health = np.clip(combustor_health, 0.0, 1.0)
turbine_health = np.clip(turbine_health, 0.0, 1.0)

# ---------------------------------------------------------------------
# Overall Health
# ---------------------------------------------------------------------

overall_health = (
    0.4 * compressor_health
    + 0.3 * combustor_health
    + 0.3 * turbine_health
)

# ---------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------

out = pd.DataFrame({
    "EngineID": df["EngineID"],
    "Cycle": df["Cycle"],
    "CompressorHealth": compressor_health,
    "CombustorHealth": combustor_health,
    "TurbineHealth": turbine_health,
    "OverallHealth": overall_health,
})

out.to_csv(OUTPUT_FILE, index=False)

print(f"Saved predictions to '{OUTPUT_FILE}'")

print("\nFirst five predictions:")
print(out.head())