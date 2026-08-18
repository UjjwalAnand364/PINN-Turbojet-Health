import streamlit as st
import pandas as pd
import numpy as np
import torch
import plotly.graph_objects as go
import joblib
import os

# 1. Model Architecture
class PINN(torch.nn.Module):
    def __init__(self, in_dim=12, hidden=64):
        super().__init__()
        self.shared = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
        )
        self.performance_head = torch.nn.Linear(hidden, 2)
        self.latent_head = torch.nn.Linear(hidden, 4)

    def forward(self, x):
        h = self.shared(x)
        perf = self.performance_head(h)
        latent_raw = self.latent_head(h)
        return perf[:, 0], perf[:, 1], 0.5 + 0.5 * torch.sigmoid(latent_raw[:, 0]), \
               0.5 + 0.5 * torch.sigmoid(latent_raw[:, 1]), \
               0.5 + 0.5 * torch.sigmoid(latent_raw[:, 2]), \
               torch.nn.functional.softplus(latent_raw[:, 3])

# 2. Inference Engines
@st.cache_resource
def load_assets():
    base_path = 'D:/MTech/Sem3/Hackathon/Outputs/Weights'
    
    x_scaler = joblib.load(os.path.join(base_path, 'x_scaler.pkl'))
    y_scaler = joblib.load(os.path.join(base_path, 'y_scaler.pkl'))
    
    models = []
    for i in range(8):
        model = PINN()
        weights_path = os.path.join(base_path, f'model_weights_ens_{i}.pth')
        model.load_state_dict(torch.load(weights_path))
        model.eval()
        models.append(model)
        
    return models, x_scaler, y_scaler

def run_ensemble_predictions(df, models, x_scaler, y_scaler):
    features = ['Altitude_m', 'Mach', 'Tamb_K', 'Pamb_Pa', 'RPM_rev_min', 'FuelFlow_kg_s', 
                'P2_Pa', 'T2_K', 'P3_Pa', 'T3_K', 'P4_Pa', 'T4_K']
    
    X_raw = df[features].values.astype(np.float32)
    X_scaled = x_scaler.transform(X_raw)
    X_t = torch.tensor(X_scaled, dtype=torch.float32)
    
    all_preds = []
    
    with torch.no_grad():
        for m in models:
            thrust_s, tsfc_s, ec, eb, et, mdot = m(X_t)
            
            scale = y_scaler.scale_
            mean = y_scaler.mean_
            thrust_raw = (thrust_s.numpy() * scale[0]) + mean[0]
            tsfc_raw = (tsfc_s.numpy() * scale[1]) + mean[1]
            
            # Stack all 5 outputs
            preds = np.stack([thrust_raw, tsfc_raw, ec.numpy(), eb.numpy(), et.numpy()], axis=1)
            all_preds.append(preds)
            
    all_preds = np.stack(all_preds, axis=0)
    mean_pred = all_preds.mean(axis=0)
    std_pred = all_preds.std(axis=0)
    
    # Thrust
    df['Pred_Thrust'] = mean_pred[:, 0]
    df['Thrust_CI_Upper'] = mean_pred[:, 0] + (1.96 * std_pred[:, 0])
    df['Thrust_CI_Lower'] = mean_pred[:, 0] - (1.96 * std_pred[:, 0])
    
    # TSFC
    df['Pred_TSFC'] = mean_pred[:, 1]
    df['TSFC_CI_Upper'] = mean_pred[:, 1] + (1.96 * std_pred[:, 1])
    df['TSFC_CI_Lower'] = mean_pred[:, 1] - (1.96 * std_pred[:, 1])

    # Efficiencies
    df['Pred_eta_c'] = mean_pred[:, 2]
    df['eta_c_CI_Upper'] = mean_pred[:, 2] + (1.96 * std_pred[:, 2])
    df['eta_c_CI_Lower'] = mean_pred[:, 2] - (1.96 * std_pred[:, 2])
    
    df['Pred_eta_b'] = mean_pred[:, 3]
    df['eta_b_CI_Upper'] = mean_pred[:, 3] + (1.96 * std_pred[:, 3])
    df['eta_b_CI_Lower'] = mean_pred[:, 3] - (1.96 * std_pred[:, 3])
    
    df['Pred_eta_t'] = mean_pred[:, 4]
    df['eta_t_CI_Upper'] = mean_pred[:, 4] + (1.96 * std_pred[:, 4])
    df['eta_t_CI_Lower'] = mean_pred[:, 4] - (1.96 * std_pred[:, 4])

    return df

def calculate_analytical_healths(df):
    
    T2_over_Tamb = df["T2_K"] / df["Tamb_K"]
    P2_over_Pamb = df["P2_Pa"] / df["Pamb_Pa"]
    dT_turb = df["T3_K"] - df["T4_K"]

    # Compressor Health
    inside = (df["P3_Pa"] / (df["Pamb_Pa"] * (T2_over_Tamb ** 3)) - 0.1310744)
    inside = np.maximum(inside, 0.0)
    compressor_health = np.sqrt(inside)

    # Combustor Health
    combustor_health = (
        0.9416813 
        - 3.9935172 * P2_over_Pamb * ((dT_turb - np.sqrt(df["P4_Pa"])) / df["P4_Pa"])
    )

    # Turbine Health
    turbine_health = (
        0.82963884 
        + (0.08387974 * df["P4_Pa"]) / (df["Pamb_Pa"] * (T2_over_Tamb + df["FuelFlow_kg_s"] * df["Mach"]))
    )

    # Clip and assign specifically to Health columns (Hc, Hb, Ht)
    df['Calc_Hc'] = np.clip(compressor_health, 0.0, 1.0)
    df['Calc_Hb'] = np.clip(combustor_health, 0.0, 1.0)
    df['Calc_Ht'] = np.clip(turbine_health, 0.0, 1.0)
    
    # Overall Health
    df['Calc_OverallHealth'] = (0.4 * df['Calc_Hc']) + (0.3 * df['Calc_Hb']) + (0.3 * df['Calc_Ht'])
    
    return df

# 3. Plotting Helpers
def plot_metric(df, true_col, pred_col, upper_col, lower_col, title, y_range=None):
    fig = go.Figure()
    
    # Only plot true ground truth if the column exists and wasn't manually passed as 'None'
    if true_col and true_col in df.columns:
        fig.add_trace(go.Scatter(x=df['Cycle'], y=df[true_col], mode='lines', name='True Value', line=dict(color='black', dash='dash')))
    
    fig.add_trace(go.Scatter(x=df['Cycle'], y=df[pred_col], mode='lines', name='Prediction', line=dict(color='blue')))
    
    if upper_col and lower_col:
        fig.add_trace(go.Scatter(x=df['Cycle'], y=df[upper_col], line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=df['Cycle'], y=df[lower_col], fill='tonexty', fillcolor='rgba(0,0,255,0.2)', line=dict(width=0), name='95% CI'))
    
    fig.update_layout(title=title, xaxis_title="Cycle", template="plotly_white")
    if y_range:
        fig.update_yaxes(range=y_range)
        
    return fig

# 4. Main UI
def main():
    st.set_page_config(layout="wide")
    st.title("Turbojet Digital Twin: Inference Dashboard")

    try:
        models, x_scaler, y_scaler = load_assets()
        st.sidebar.success("Models and Scalers Loaded Successfully.")
    except Exception as e:
        st.sidebar.error(f"Asset missing: {e}. Run training script to generate .pkl and .pth files.")
        return

    uploaded_file = st.file_uploader("Upload testing.csv", type=["csv"])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        df = df.sort_values(by=['EngineID', 'Cycle']).reset_index(drop=True)
        
        selected_engine = st.selectbox("Select Engine to Visualize:", df['EngineID'].unique())
        engine_df = df[df['EngineID'] == selected_engine].copy()

        # Run models and formulas
        results_df = run_ensemble_predictions(engine_df, models, x_scaler, y_scaler)
        results_df = calculate_analytical_healths(results_df)
        
        st.header(f"Analysis for Engine {selected_engine}")
        st.divider()
        
        # Section 1: Performance
        st.subheader("1. Engine Performance Predictions")
        st.plotly_chart(plot_metric(results_df, 'Thrust_N', 'Pred_Thrust', 'Thrust_CI_Upper', 'Thrust_CI_Lower', 'Thrust Prediction vs Ground Truth'), use_container_width=True)
        st.plotly_chart(plot_metric(results_df, 'TSFC_g_N_s', 'Pred_TSFC', 'TSFC_CI_Upper', 'TSFC_CI_Lower', 'TSFC Prediction vs Ground Truth'), use_container_width=True)
        
        st.divider()


        # Section 2: Efficiencies
        st.subheader("2. Component Efficiencies (PINN Inferred)")
        st.plotly_chart(plot_metric(results_df, None, 'Pred_eta_c', 'eta_c_CI_Upper', 'eta_c_CI_Lower', 'Compressor Efficiency (η_c)'), use_container_width=True)
        st.plotly_chart(plot_metric(results_df, None, 'Pred_eta_b', 'eta_b_CI_Upper', 'eta_b_CI_Lower', 'Combustor Efficiency (η_b)'), use_container_width=True)
        st.plotly_chart(plot_metric(results_df, None, 'Pred_eta_t', 'eta_t_CI_Upper', 'eta_t_CI_Lower', 'Turbine Efficiency (η_t)'), use_container_width=True)
        
        st.divider()


        # Section 3: Health Indices
        st.subheader("3. Component Health Indices (Analytical)")

        # Compressor Health
        st.plotly_chart(plot_metric(results_df, 'CompressorHealth', 'Calc_Hc', None, None, 'Compressor Health Index (Hc)'), use_container_width=True)
        st.markdown(f"> **Compressor (Hc) Stats over {len(results_df)} cycles:** Variance = `{results_df['Calc_Hc'].var():.6f}` | Standard Deviation = `{results_df['Calc_Hc'].std():.6f}`")
        st.divider()

        # Combustor Health
        st.plotly_chart(plot_metric(results_df, 'CombustorHealth', 'Calc_Hb', None, None, 'Combustor Health Index (Hb)'), use_container_width=True)
        st.markdown(f"> **Combustor (Hb) Stats over {len(results_df)} cycles:** Variance = `{results_df['Calc_Hb'].var():.6f}` | Standard Deviation = `{results_df['Calc_Hb'].std():.6f}`")
        st.divider()

        # Turbine Health
        st.plotly_chart(plot_metric(results_df, 'TurbineHealth', 'Calc_Ht', None, None, 'Turbine Health Index (Ht)'), use_container_width=True)
        st.markdown(f"> **Turbine (Ht) Stats over {len(results_df)} cycles:** Variance = `{results_df['Calc_Ht'].var():.6f}` | Standard Deviation = `{results_df['Calc_Ht'].std():.6f}`")
        st.divider()

        # Overall Health
        st.plotly_chart(plot_metric(results_df, 'OverallHealth', 'Calc_OverallHealth', None, None, 'Overall Health Index'), use_container_width=True)
        st.markdown(f"> **Overall Health Stats over {len(results_df)} cycles:** Variance = `{results_df['Calc_OverallHealth'].var():.6f}` | Standard Deviation = `{results_df['Calc_OverallHealth'].std():.6f}`")
if __name__ == "__main__":
    main()