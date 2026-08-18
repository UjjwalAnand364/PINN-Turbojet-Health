"""
Model 2 (v3): Symbolic regression (PySR) for subsystem health estimation.

Input: 12 raw sensor/flight columns + engineered physics-similarity features
       (no Model 1 outputs, no EngineID/Cycle as model inputs).
Output: one closed-form formula per target, fit independently:
        CompressorHealth, CombustorHealth, TurbineHealth
OverallHealth = 0.4*Comp + 0.3*Comb + 0.3*Turb (fixed weights, verified exact -- NOT refit).

Changes vs v2:
  1. GroupKFold-by-EngineID leakage concern checked directly against the data:
     CompressorHealth is strictly monotonically decreasing within every EngineID's
     30 cycles (verified) -- confirms EngineID = one continuous degradation
     trajectory, not a reused ID. GroupKFold(EngineID) is sufficient; no change needed.
  2. Renamed 'corrected_flow_param' -> 'corrected_speed_param' (no mass-flow term
     is present, so "flow" was the wrong physical name).
  3. Hard R^2 >= 0.98 cutoff replaced with a penalized score = R^2 - ALPHA*complexity,
     picked per fold from the full Pareto front instead of a cliff threshold.
  4. Sanity check upgraded from marginal corr(feature, target) to a perturbation
     analysis: nudge each variable involved in the equation by +/-5% (holding others
     fixed at each sample's actual values) and measure the resulting change in the
     equation's own output -- tests the fitted formula's real behavior, not a proxy.
  5. Final published equation is no longer "best fold's equation". CV is used only to
     pick a target complexity (the complexity level with the best average penalized
     score across folds); PySR is then refit once on the FULL dataset at/near that
     complexity to produce the equation that's actually reported.
  6. Added 'abs' to unary operators (PySR commonly wants sqrt(abs(x)) rather than
     being blocked from sqrt of a possibly-negative expression).
  7. Added dT_comb = T3-T2 (combustor temperature rise) and dT_turb = T3-T4 (turbine
     temperature drop / work-related) as engineered features -- physically stronger
     signals than ratios alone.

Requires: pip install pysr --break-system-packages   (also needs Julia; PySR installs it on first run)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from pysr import PySRRegressor

RAW_FEATURES = ['Altitude_m', 'Mach', 'Tamb_K', 'Pamb_Pa', 'RPM_rev_min', 'FuelFlow_kg_s',
                'P2_Pa', 'T2_K', 'P3_Pa', 'T3_K', 'P4_Pa', 'T4_K']

HEALTH_TARGETS = ['CompressorHealth', 'CombustorHealth', 'TurbineHealth']

RANDOM_STATE = 0
N_FOLDS = 5
ALPHA_COMPLEXITY_PENALTY = 0.01   # score = R^2 - ALPHA*complexity
PERTURB_FRACTION = 0.05           # +/-5% perturbation for the sanity check

BOUND_PENALTY_LOSS = """
function bound_penalty_loss(prediction, target)
    if !isfinite(prediction)
        return 1e6
    end
    err = (prediction - target)^2
    penalty = 10.0 * (max(0.0, prediction - 1.0)^2 + max(0.0, -prediction)^2)
    return err + penalty
end
"""


def load_full_dataset():
    train = pd.read_csv('D:/MTech/Sem3/Hackathon/Datasets/train.csv')
    test = pd.read_csv('D:/MTech/Sem3/Hackathon/Datasets/test.csv')
    gt = pd.read_csv('D:/MTech/Sem3/Hackathon/Datasets/ground_truth.csv')
    sensors = pd.concat([train, test], ignore_index=True)
    return sensors.merge(gt, on=['EngineID', 'Cycle'])


def add_engineered_features(df):
    """Physics-similarity features -- plain arithmetic on raw inputs only."""
    df = df.copy()
    df['P2_over_Pamb'] = df['P2_Pa'] / df['Pamb_Pa']
    df['P3_over_P2'] = df['P3_Pa'] / df['P2_Pa']
    df['P4_over_P3'] = df['P4_Pa'] / df['P3_Pa']
    df['T2_over_Tamb'] = df['T2_K'] / df['Tamb_K']
    df['T3_over_T2'] = df['T3_K'] / df['T2_K']
    df['T4_over_T3'] = df['T4_K'] / df['T3_K']
    df['dP_comp'] = df['P2_Pa'] - df['Pamb_Pa']
    df['dP_comb'] = df['P3_Pa'] - df['P2_Pa']
    df['dP_turb'] = df['P4_Pa'] - df['P3_Pa']
    df['dT_comb'] = df['T3_K'] - df['T2_K']    # combustor temperature rise
    df['dT_turb'] = df['T3_K'] - df['T4_K']    # turbine temperature drop (work-related)
    df['FuelFlow_over_RPM'] = df['FuelFlow_kg_s'] / df['RPM_rev_min']
    df['RPM_over_sqrtTamb'] = df['RPM_rev_min'] / np.sqrt(df['Tamb_K'])
    df['corrected_speed_param'] = (df['RPM_rev_min'] * np.sqrt(df['Tamb_K'])) / df['Pamb_Pa']
    return df


ENGINEERED_FEATURES = RAW_FEATURES + [
    'P2_over_Pamb', 'P3_over_P2', 'P4_over_P3',
    'T2_over_Tamb', 'T3_over_T2', 'T4_over_T3',
    'dP_comp', 'dP_comb', 'dP_turb',
    'dT_comb', 'dT_turb',
    'FuelFlow_over_RPM', 'RPM_over_sqrtTamb', 'corrected_speed_param',
]


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot


def make_pysr_model(seed, run_name):
    return PySRRegressor(
        niterations=1000,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "log", "abs"],
        maxsize=14,
        elementwise_loss=BOUND_PENALTY_LOSS,
        random_state=seed,
        deterministic=True,      # <-- makes random_state actually meaningful
        parallelism="serial",    # <-- eliminates the concurrent hall_of_fame.csv writers
        procs=0,
        progress=True,
        output_directory="D:/MTech/Sem3/Hackathon/Outputs/pysr_runs",
        run_id=run_name,
    )


def best_complexity_by_score(model, X_val, y_val, alpha=ALPHA_COMPLEXITY_PENALTY):
    """Scan the full Pareto front; return (complexity, r2, score) of the
    equation maximizing R^2 - alpha*complexity."""
    eqs = model.equations_.reset_index(drop=True)   # guarantee 0..n-1 positions
    best = None
    for pos, row in eqs.iterrows():                 # pos is the valid positional index
        y_pred = model.predict(X_val, index=pos)     # <-- use pos, not row['complexity']
        if not np.all(np.isfinite(y_pred)):
            continue
        r2 = r2_score(y_val, y_pred)
        score = r2 - alpha * row['complexity']
        if best is None or score > best['score']:
            best = {'complexity': row['complexity'], 'r2': r2, 'score': score}
    return best


def run_cv_pick_complexity(X, y, groups, target_name):
    print(f"\n{'='*60}\nCV for {target_name} (GroupKFold by EngineID) -- picking complexity\n{'='*60}")
    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_picks = []

    for fold_i, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        print(f"\n--- Fold {fold_i+1}/{N_FOLDS} ---")
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = make_pysr_model(seed=RANDOM_STATE + fold_i, run_name=f"{target_name}_fold{fold_i}")
        model.fit(X_tr, y_tr, variable_names=ENGINEERED_FEATURES)

        pick = best_complexity_by_score(model, X_val, y_val)
        print(f"Fold {fold_i+1}: complexity={pick['complexity']}  "
              f"R^2={pick['r2']:.4f}  score={pick['score']:.4f}")
        fold_picks.append(pick)

    complexities = [p['complexity'] for p in fold_picks]
    target_complexity = int(np.median(complexities))
    avg_r2 = np.mean([p['r2'] for p in fold_picks])
    print(f"\n{target_name}: chosen target complexity = {target_complexity} "
          f"(median across folds), avg held-out R^2 at picked complexities = {avg_r2:.4f}")
    return target_complexity, fold_picks


def refit_final_equation(X, y, target_complexity, target_name):
    print(f"\nRefitting {target_name} on full dataset at target complexity {target_complexity}...")
    model = make_pysr_model(seed=RANDOM_STATE + 999, run_name=f"{target_name}_final")
    model.fit(X, y, variable_names=ENGINEERED_FEATURES)

    eqs = model.equations_.reset_index(drop=True)
    eqs['dist'] = (eqs['complexity'] - target_complexity).abs()
    chosen_pos = eqs['dist'].idxmin()          # positional index of the closest match
    complexity = eqs.loc[chosen_pos, 'complexity']

    y_pred = model.predict(X, index=chosen_pos)   # <-- use chosen_pos, not complexity
    r2_full = r2_score(y, y_pred)
    print(f"Final equation for {target_name}: complexity={complexity}, full-data R^2={r2_full:.4f}")
    return model, chosen_pos, complexity, r2_full


def perturbation_sanity_check(model, pos, X, feature_names, perturb_frac=PERTURB_FRACTION):
    eq_str = str(model.sympy(index=pos))
    involved = [f for f in feature_names if f in eq_str]

    base_pred = model.predict(X, index=pos)
    rows = []
    for feat in involved:
        idx = feature_names.index(feat)
        X_up = X.copy()
        X_dn = X.copy()
        X_up[:, idx] = X[:, idx] * (1 + perturb_frac)
        X_dn[:, idx] = X[:, idx] * (1 - perturb_frac)

        pred_up = model.predict(X_up, index=pos)
        pred_dn = model.predict(X_dn, index=pos)

        mean_delta_up = np.nanmean(pred_up - base_pred)
        mean_delta_dn = np.nanmean(pred_dn - base_pred)
        direction = 'increases' if mean_delta_up > 0 else 'decreases'

        rows.append({
            'feature': feat,
            f'mean_delta_at_+{int(perturb_frac*100)}%': mean_delta_up,
            f'mean_delta_at_-{int(perturb_frac*100)}%': mean_delta_dn,
            'health_direction_when_feature_increases': direction,
        })
    return pd.DataFrame(rows)


def main():
    merged = load_full_dataset()
    merged = add_engineered_features(merged)

    X = merged[ENGINEERED_FEATURES].values
    groups = merged['EngineID'].values

    final_models = {}
    sanity_tables = {}

    for target in HEALTH_TARGETS:
        y = merged[target].values

        target_complexity, fold_picks = run_cv_pick_complexity(X, y, groups, target)
        model, chosen_pos, complexity, r2_full = refit_final_equation(X, y, target_complexity, target)
        final_models[target] = {'model': model, 'pos': chosen_pos, 'complexity': complexity, 'r2_full': r2_full}

        sanity_df = perturbation_sanity_check(model, chosen_pos, X, ENGINEERED_FEATURES)
        sanity_tables[target] = sanity_df
        print(f"\nPerturbation sanity check for {target}:")
        print(sanity_df.to_string(index=False))

        sympy_expr = model.sympy(index=chosen_pos)
        latex_expr = model.latex(index=chosen_pos)
        with open(f'D:/MTech/Sem3/Hackathon/Outputs/model2_{target}_equation.txt', 'w') as f:
            f.write(f"Target: {target}\n")
            f.write(f"Complexity: {complexity}\n")
            f.write(f"Full-data R^2: {r2_full:.4f}\n\n")
            f.write("SymPy form:\n")
            f.write(str(sympy_expr) + "\n\n")
            f.write("LaTeX form:\n")
            f.write(str(latex_expr) + "\n\n")
            f.write("Perturbation sanity check:\n")
            f.write(sanity_df.to_string(index=False) + "\n\n")
            f.write("Pareto front (all candidate equations):\n")
            f.write(model.equations_.to_string() + "\n")

    print(f"\n{'='*60}\nSummary\n{'='*60}")
    for target, info in final_models.items():
        print(f"{target:20s} complexity={info['complexity']}  full-data R^2={info['r2_full']:.4f}")

    full_preds = {}
    for target in HEALTH_TARGETS:
        info = final_models[target]
        full_preds[target] = info['model'].predict(X, index=info['pos'])

    overall_pred = (0.4 * full_preds['CompressorHealth']
                     + 0.3 * full_preds['CombustorHealth']
                     + 0.3 * full_preds['TurbineHealth'])
    overall_true = merged['OverallHealth'].values
    overall_mae = np.mean(np.abs(overall_pred - overall_true))
    print(f"\n{'OverallHealth (derived, fixed weights)':40s} MAE={overall_mae:.5f}")

    out = merged[['EngineID', 'Cycle']].copy()
    for target in HEALTH_TARGETS:
        out[f'{target}_pred'] = full_preds[target]
        out[f'{target}_true'] = merged[target].values
    out['OverallHealth_pred'] = overall_pred
    out['OverallHealth_true'] = overall_true
    out.to_csv('D:/MTech/Sem3/Hackathon/Outputs/model2_predictions2.csv', index=False)
    print("\nSaved -> model2_predictions2.csv")
    print("Saved per-target equation files -> model2_<target>_equation.txt")


if __name__ == '__main__':
    main()