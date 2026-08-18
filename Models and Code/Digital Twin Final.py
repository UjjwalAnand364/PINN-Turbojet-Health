import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

GAMMA = 1.4
R_AIR = 287.0
CP = 1005.0
CP_GAS = 1148.0
LHV_FUEL = 43_000_000.0
FUEL_AIR_RATIO_ASSUMED = 0.02


ETA_C_NOMINAL = 0.84
ETA_B_NOMINAL = 0.98
ETA_T_NOMINAL = 0.88

FEATURES = ['Altitude_m', 'Mach', 'Tamb_K', 'Pamb_Pa', 'RPM_rev_min', 'FuelFlow_kg_s',
            'P2_Pa', 'T2_K', 'P3_Pa', 'T3_K', 'P4_Pa', 'T4_K']
DATA_TARGETS = ['Thrust_N', 'TSFC_g_N_s']
LATENT_OUTPUTS = ['eta_c', 'eta_b', 'eta_t', 'mdot_air']

N_ENSEMBLE = 8
MAX_EPOCHS = 5000
PATIENCE = 100
LR = 1e-3
VAL_FRACTION_ENGINES = 0.2
LOG_EVERY = 200
EMA_DECAY = 0.99
EMA_WARMUP_EPOCHS = 250

LAMBDA_COMP = 1.0
LAMBDA_COMB = 1.0
LAMBDA_TURB = 1.0
LAMBDA_THRUST = 1.0
LAMBDA_TSFC = 1.0
LAMBDA_PRIOR = 0.01


def load_split(sensor_csv, gt_csv):
    sensors = pd.read_csv(sensor_csv)
    gt = pd.read_csv(gt_csv)
    return sensors.merge(gt, on=['EngineID', 'Cycle'])


def group_split_by_engine(df, val_fraction, seed=0):
    gss = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(gss.split(df, groups=df['EngineID']))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def compressor_residual(Tamb, Pamb, P2, T2_meas, eta_c):
    T2_ideal = Tamb * (P2 / Pamb) ** ((GAMMA - 1) / GAMMA)
    T2_relation = Tamb + (T2_ideal - Tamb) / eta_c
    return (T2_meas - T2_relation) / Tamb


def combustor_residual(fuel_flow, T2_meas, T3_meas, eta_b, mdot_air):
    energy_in = fuel_flow * LHV_FUEL * eta_b
    enthalpy_rise = mdot_air * CP_GAS * (T3_meas - T2_meas)
    denom = torch.clamp(torch.abs(energy_in) + 1e3, min=1e3)
    return (energy_in - enthalpy_rise) / denom


def turbine_residual(P3, P4, T3_meas, T4_meas, eta_t):
  # eta_t = (T3-T4)/(T3-T4s)  =>  T4 = T3 - eta_t*(T3-T4s); T4_ideal plays the role of T4s.
    T4_ideal = T3_meas * (P4 / torch.clamp(P3, min=1e-3)) ** ((GAMMA - 1) / GAMMA)
    T4_relation = T3_meas - eta_t * (T3_meas - T4_ideal)
    return (T4_meas - T4_relation) / T3_meas


def thrust_residual(mdot_air, Pamb, P4, T4_meas, mach, Tamb, thrust_pred):
    V_inlet = mach * torch.sqrt(GAMMA * R_AIR * Tamb)
    V_exit = torch.sqrt(torch.clamp(
        2 * CP_GAS * T4_meas * (1 - (Pamb / torch.clamp(P4, min=1e-3)) ** ((GAMMA - 1) / GAMMA)),
        min=0.0))
    ideal_thrust = mdot_air * (V_exit - V_inlet)
    denom = torch.clamp(torch.abs(ideal_thrust) + 1e2, min=1e2)
    return (thrust_pred - ideal_thrust) / denom


def tsfc_residual(fuel_flow, thrust_pred, tsfc_pred):


    thrust_safe = torch.clamp(thrust_pred, min=100.0)
    tsfc_relation = (fuel_flow * 1000.0) / thrust_safe
    denom = torch.clamp(torch.abs(tsfc_relation) + 1e-4, min=1e-4)
    return (tsfc_pred - tsfc_relation) / denom


class PINN(nn.Module):
    def __init__(self, in_dim=12, hidden=64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.performance_head = nn.Linear(hidden, 2)
        self.latent_head = nn.Linear(hidden, 4)  # eta_c, eta_b, eta_t, mdot_air

    def forward(self, x):
        h = self.shared(x)
        perf = self.performance_head(h)
        latent_raw = self.latent_head(h)

        thrust = perf[:, 0]
        tsfc = perf[:, 1]
        eta_c = 0.5 + 0.5 * torch.sigmoid(latent_raw[:, 0])
        eta_b = 0.5 + 0.5 * torch.sigmoid(latent_raw[:, 1])
        eta_t = 0.5 + 0.5 * torch.sigmoid(latent_raw[:, 2])
        mdot_air = F.softplus(latent_raw[:, 3])
        return thrust, tsfc, eta_c, eta_b, eta_t, mdot_air


def compute_raw_residuals(x_raw, thrust, tsfc, eta_c, eta_b, eta_t, mdot_air):
    Altitude, Mach, Tamb, Pamb, RPM, FuelFlow, P2, T2, P3, T3, P4, T4 = \
        [x_raw[:, i] for i in range(12)]

    r_comp = compressor_residual(Tamb, Pamb, P2, T2, eta_c)
    r_comb = combustor_residual(FuelFlow, T2, T3, eta_b, mdot_air)
    r_turb = turbine_residual(P3, P4, T3, T4, eta_t)
    r_thrust = thrust_residual(mdot_air, Pamb, P4, T4, Mach, Tamb, thrust)
    r_tsfc = tsfc_residual(FuelFlow, thrust, tsfc)

    return dict(r_comp=r_comp, r_comb=r_comb, r_turb=r_turb,
                r_thrust=r_thrust, r_tsfc=r_tsfc)


def latent_prior_loss(eta_c, eta_b, eta_t, mdot_air, mdot_nominal):
    return (torch.mean((eta_c - ETA_C_NOMINAL) ** 2)
            + torch.mean((eta_b - ETA_B_NOMINAL) ** 2)
            + torch.mean((eta_t - ETA_T_NOMINAL) ** 2)
            + torch.mean(((mdot_air - mdot_nominal) / mdot_nominal) ** 2))


def compute_total_loss(model, X_scaled_t, X_raw_t, y_scaler, y_data_scaled_t,
                        residual_ema, mdot_nominal, verbose=False, update_ema=True):
    thrust_s, tsfc_s, eta_c, eta_b, eta_t, mdot_air = model(X_scaled_t)

    scale = torch.tensor(y_scaler.scale_, dtype=torch.float32)
    mean = torch.tensor(y_scaler.mean_, dtype=torch.float32)
    thrust = thrust_s * scale[0] + mean[0]
    tsfc = tsfc_s * scale[1] + mean[1]

    residuals = compute_raw_residuals(X_raw_t, thrust, tsfc, eta_c, eta_b, eta_t, mdot_air)

    physics_loss = 0.0
    lambdas = dict(r_comp=LAMBDA_COMP, r_comb=LAMBDA_COMB, r_turb=LAMBDA_TURB,
                    r_thrust=LAMBDA_THRUST, r_tsfc=LAMBDA_TSFC)
    per_term_rms = {}
    for name, r in residuals.items():
        rms = torch.sqrt(torch.mean(r ** 2) + 1e-12).item()
        per_term_rms[name] = rms
        if update_ema:
            residual_ema[name] = EMA_DECAY * residual_ema[name] + (1 - EMA_DECAY) * rms
        norm_scale = max(residual_ema[name], 1e-6)
        normalized = r / norm_scale
        physics_loss = physics_loss + lambdas[name] * torch.mean(normalized ** 2)

    prior_loss = latent_prior_loss(eta_c, eta_b, eta_t, mdot_air, mdot_nominal)
    physics_loss = physics_loss + LAMBDA_PRIOR * prior_loss

    pred_data_scaled = torch.stack([thrust_s, tsfc_s], dim=1)
    data_loss = torch.mean((pred_data_scaled - y_data_scaled_t) ** 2)

    if verbose:
        print(f"    data_loss={data_loss.item():.5f}  physics_loss={physics_loss.item():.5f}  "
              f"prior_loss={prior_loss.item():.5f}")
        print(f"    residual RMS: " + "  ".join(f"{k}={v:.4f}" for k, v in per_term_rms.items()))
        print(f"    EMA scales:   " + "  ".join(f"{k}={v:.4f}" for k, v in residual_ema.items()))

    return data_loss, physics_loss, per_term_rms


def train_single_model(X_tr, y_tr, X_tr_raw, X_val, y_val, X_val_raw, y_scaler,
                        mdot_nominal, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n = X_tr.shape[0]
    boot_idx = np.random.choice(n, n, replace=True)

    X_t = torch.tensor(X_tr[boot_idx], dtype=torch.float32)
    y_t = torch.tensor(y_tr[boot_idx], dtype=torch.float32)
    X_raw_t = torch.tensor(X_tr_raw[boot_idx], dtype=torch.float32)

    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)
    X_val_raw_t = torch.tensor(X_val_raw, dtype=torch.float32)

    model = PINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)


    with torch.no_grad():
        thrust_s, tsfc_s, eta_c, eta_b, eta_t, mdot_air = model(X_t)
        scale = torch.tensor(y_scaler.scale_, dtype=torch.float32)
        mean = torch.tensor(y_scaler.mean_, dtype=torch.float32)
        thrust0 = thrust_s * scale[0] + mean[0]
        tsfc0 = tsfc_s * scale[1] + mean[1]
        init_residuals = compute_raw_residuals(X_raw_t, thrust0, tsfc0, eta_c, eta_b, eta_t, mdot_air)
        residual_ema = {k: max(torch.sqrt(torch.mean(v ** 2)).item(), 1e-6)
                         for k, v in init_residuals.items()}
    print(f"    initial residual EMA seed: {residual_ema}")

    best_val = float('inf')
    best_state = None
    epochs_since_improve = 0
    history = {'epoch': [], 'train_data_loss': [], 'train_physics_loss': [], 'train_total_loss': [],
               'val_data_loss': [], 'val_physics_loss': [], 'val_total_loss': []}

    for epoch in range(MAX_EPOCHS):
        model.train()
        optimizer.zero_grad()
        verbose = (epoch % LOG_EVERY == 0)
        if verbose:
            print(f"  epoch {epoch}:")
        ema_active = epoch < EMA_WARMUP_EPOCHS
        if verbose and not ema_active:
            print(f"    (EMA frozen after warm-up, epoch {epoch} >= {EMA_WARMUP_EPOCHS})")
        data_loss, physics_loss, _ = compute_total_loss(
            model, X_t, X_raw_t, y_scaler, y_t, residual_ema, mdot_nominal,
            verbose=verbose, update_ema=ema_active)
        loss = data_loss + physics_loss
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_data_loss, val_physics_loss, _ = compute_total_loss(
                model, X_val_t, X_val_raw_t, y_scaler, y_val_t, residual_ema, mdot_nominal,
                verbose=False, update_ema=False)
            val_loss = (val_data_loss + val_physics_loss).item()

        history['epoch'].append(epoch)
        history['train_data_loss'].append(data_loss.item())
        history['train_physics_loss'].append(physics_loss.item())
        history['train_total_loss'].append(data_loss.item() + physics_loss.item())
        history['val_data_loss'].append(val_data_loss.item())
        history['val_physics_loss'].append(val_physics_loss.item())
        history['val_total_loss'].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= PATIENCE:
                print(f"    early stop at epoch {epoch} (best_val={best_val:.5f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def main():
    train_full = load_split('D:/MTech/Sem3/Hackathon/Datasets/train.csv',
                               'D:/MTech/Sem3/Hackathon/Datasets/ground_truth.csv')
    test_merged = load_split('D:/MTech/Sem3/Hackathon/Datasets/test.csv',
                              'D:/MTech/Sem3/Hackathon/Datasets/ground_truth.csv')

    train_merged, val_merged = group_split_by_engine(train_full, VAL_FRACTION_ENGINES, seed=0)

    X_tr_raw = train_merged[FEATURES].values.astype(np.float32)
    y_tr_raw = train_merged[DATA_TARGETS].values.astype(np.float32)
    X_val_raw = val_merged[FEATURES].values.astype(np.float32)
    y_val_raw = val_merged[DATA_TARGETS].values.astype(np.float32)
    X_test_raw = test_merged[FEATURES].values.astype(np.float32)
    y_test_raw = test_merged[DATA_TARGETS].values.astype(np.float32)


    mdot_nominal = float(np.median(X_tr_raw[:, FEATURES.index('FuelFlow_kg_s')])
                          / FUEL_AIR_RATIO_ASSUMED)
    print(f"Data-derived mdot_air prior center: {mdot_nominal:.2f} kg/s "
          f"(median FuelFlow / assumed FAR={FUEL_AIR_RATIO_ASSUMED})")

    x_scaler = StandardScaler().fit(X_tr_raw)
    y_scaler = StandardScaler().fit(y_tr_raw)

    X_tr = x_scaler.transform(X_tr_raw)
    X_val = x_scaler.transform(X_val_raw)
    X_test = x_scaler.transform(X_test_raw)
    y_tr = y_scaler.transform(y_tr_raw)
    y_val = y_scaler.transform(y_val_raw)

    models = []
    histories = []
    for i in range(N_ENSEMBLE):
        print(f"\nTraining ensemble member {i+1}/{N_ENSEMBLE}...")
        m, hist = train_single_model(X_tr, y_tr, X_tr_raw, X_val, y_val, X_val_raw,
                                      y_scaler, mdot_nominal, seed=1000 + i)
        models.append(m)
        histories.append(hist)




    max_len = max(len(h['epoch']) for h in histories)
    loss_keys = ['train_data_loss', 'train_physics_loss', 'train_total_loss',
                 'val_data_loss', 'val_physics_loss', 'val_total_loss']
    avg_history = {'epoch': list(range(max_len))}
    for key in loss_keys:
        avg_history[key] = []
        for e in range(max_len):
            vals = [h[key][e] for h in histories if e < len(h[key])]
            avg_history[key].append(np.mean(vals) if vals else np.nan)
        avg_history[f'{key}_n_members'] = [
            sum(1 for h in histories if e < len(h[key])) for e in range(max_len)
        ]

    pd.DataFrame(avg_history).to_csv('D:/MTech/Sem3/Hackathon/Outputs/model1_loss_history.csv', index=False)
    print("Saved -> model1_loss_history.csv (ensemble-averaged; plot total/data/physics loss vs epoch)")

    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    scale = y_scaler.scale_
    mean = y_scaler.mean_

    all_preds = []
    with torch.no_grad():
        for m in models:
            thrust_s, tsfc_s, eta_c, eta_b, eta_t, mdot_air = m(X_test_t)
            thrust = (thrust_s * scale[0] + mean[0]).numpy()
            tsfc = (tsfc_s * scale[1] + mean[1]).numpy()
            preds = np.stack([thrust, tsfc, eta_c.numpy(), eta_b.numpy(),
                               eta_t.numpy(), mdot_air.numpy()], axis=1)
            all_preds.append(preds)
    all_preds = np.stack(all_preds, axis=0)
    mean_pred = all_preds.mean(axis=0)
    std_pred = all_preds.std(axis=0)

    results = test_merged[['EngineID', 'Cycle']].copy()
    for i, col in enumerate(DATA_TARGETS):
        results[f'{col}_true'] = y_test_raw[:, i]
        results[f'{col}_pred'] = mean_pred[:, i]
        results[f'{col}_std'] = std_pred[:, i]
        results[f'{col}_ci95_lower'] = mean_pred[:, i] - 1.96 * std_pred[:, i]
        results[f'{col}_ci95_upper'] = mean_pred[:, i] + 1.96 * std_pred[:, i]
    for i, col in enumerate(LATENT_OUTPUTS):
        results[f'{col}_pred'] = mean_pred[:, 2 + i]
        results[f'{col}_std'] = std_pred[:, 2 + i]
        denom = np.where(np.abs(mean_pred[:, 2 + i]) > 1e-8, mean_pred[:, 2 + i], 1e-8)
        results[f'{col}_cv'] = std_pred[:, 2 + i] / denom
        results[f'{col}_ci95_lower'] = mean_pred[:, 2 + i] - 1.96 * std_pred[:, 2 + i]
        results[f'{col}_ci95_upper'] = mean_pred[:, 2 + i] + 1.96 * std_pred[:, 2 + i]

    print("\n=== Test-set errors (data targets) ===")
    for col in DATA_TARGETS:
        mae = np.mean(np.abs(results[f'{col}_true'] - results[f'{col}_pred']))
        print(f"{col:15s} MAE = {mae:.4f}")

    print("\n=== Latent physical outputs (mean +/- std, and CV, across ensemble, test set) ===")
    for col in LATENT_OUTPUTS:
        print(f"  {col:10s}: mean={results[f'{col}_pred'].mean():.4f}  "
              f"avg_std={results[f'{col}_std'].mean():.4f}  "
              f"avg_CV={results[f'{col}_cv'].mean():.4f}")

    results.to_csv('D:/MTech/Sem3/Hackathon/Outputs/model1_predictions_final.csv', index=False)
    print("\nSaved -> model1_predictions_final.csv")

    # Save the scalers so the dashboard can translate the data
    joblib.dump(x_scaler, 'D:/MTech/Sem3/Hackathon/Outputs/Weights/x_scaler.pkl')
    joblib.dump(y_scaler, 'D:/MTech/Sem3/Hackathon/Outputs/Weights/y_scaler.pkl')

    # Save the weights for all 8 ensemble members
    for i, m in enumerate(models):
        torch.save(m.state_dict(), f'D:/MTech/Sem3/Hackathon/Outputs/Weights/model_weights_ens_{i}.pth')
    print("Saved models and scalers.")


if __name__ == '__main__':
    main()