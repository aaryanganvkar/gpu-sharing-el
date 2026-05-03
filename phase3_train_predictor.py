"""
phase3_train_predictor.py  (LSTM version)
==========================================
Trains a two-stage thermal throttle predictor:

  Stage 1 — Newton's law physics model (no training needed)
             Predicts peak temperature from current GPU state + job profile.

  Stage 2 — LSTM correction model (replaces Ridge regression)
             Takes a SEQUENCE of the last SEQ_LEN job transitions as input.
             Learns thermal history patterns Ridge can't capture:
               - Accumulated heat from consecutive heavy jobs
               - How long the GPU has been running hot
               - Cooling trajectory after light jobs

Architecture:
  Input:  (batch, SEQ_LEN, N_FEATURES)  — sequence of job transitions
  LSTM:   hidden_size=64, num_layers=2, dropout=0.2
  Head 1: Linear(64 -> 1)  — predicts residual vs physics (regression)
  Head 2: Linear(64 -> 1) + Sigmoid  — predicts throttle probability (classification)

Targets:
  - actual_peak_temp  (via residual over physics prediction)
  - did_throttle      (binary)

Run AFTER phase3_generate_training_data.py -> training_data.csv

Outputs:
  - lstm_model.pt          (full model weights)
  - predictor_scaler.pkl   (feature scaler — same format as before)
  - predictor_config.json  (physics params + model config)
  - prediction_eval.txt    (evaluation report)

Requirements:
  pip install torch scikit-learn numpy joblib
"""

import json
import math
import csv
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, accuracy_score

# ── Config ────────────────────────────────────────────────────────────────────
SEQ_LEN      = 10    # how many past transitions the LSTM sees at once
HIDDEN_SIZE  = 64    # LSTM hidden units — keep small for 500 samples
NUM_LAYERS   = 2     # stacked LSTM layers
DROPOUT      = 0.2   # dropout between LSTM layers (regularisation)
EPOCHS       = 150
LR           = 1e-3
BATCH_SIZE   = 32
PATIENCE     = 20    # early stopping patience

# Loss weighting: regression and classification trained jointly
LAMBDA_REG   = 1.0   # weight on regression loss (MSE on residual)
LAMBDA_CLS   = 0.5   # weight on classification loss (BCE on throttle)

# ── Load GPU config ───────────────────────────────────────────────────────────
with open("gpu_tau.json") as f:
    tau_data = json.load(f)

TAU        = tau_data["tau_s"]
T_MAX      = tau_data["T_max_c"]
AMBIENT    = tau_data["ambient_c"]
POWER_CAP  = tau_data["power_cap_w"]
GPU_NAME   = tau_data["gpu_name"]

print(f"GPU: {GPU_NAME}")
print(f"tau={TAU}s  T_max={T_MAX}C  power_cap={POWER_CAP}W\n")


# ── Physics model (Stage 1 — unchanged) ──────────────────────────────────────
def T_eq_from_power(power_w):
    return AMBIENT + (power_w / POWER_CAP) * (T_MAX - AMBIENT)


def physics_predict_peak(start_temp, power_w, duration_s, dt=0.5):
    T_eq = T_eq_from_power(power_w)
    T, peak, t = start_temp, start_temp, 0.0
    while t < duration_s:
        T    = T_eq + (T - T_eq) * math.exp(-dt / TAU)
        peak = max(peak, T)
        t   += dt
    return round(peak, 2)


def physics_eta(start_temp, power_w, dt=0.5):
    T_eq = T_eq_from_power(power_w)
    if T_eq < T_MAX:
        return float("inf")
    T, t = start_temp, 0.0
    while t < 300:
        T = T_eq + (T - T_eq) * math.exp(-dt / TAU)
        t += dt
        if T >= T_MAX:
            return t
    return float("inf")


# ── Load and build feature sequences ─────────────────────────────────────────
print("Loading training_data.csv...")

rows = []
with open("training_data.csv", newline="") as f:
    rows = list(csv.DictReader(f))

print(f"  Total rows: {len(rows)}")
if len(rows) < SEQ_LEN + 10:
    raise ValueError(
        f"Need at least {SEQ_LEN + 10} rows, got {len(rows)}. "
        f"Re-run phase3_generate_training_data.py."
    )

# Build flat feature vectors (one per row)
# These are identical to the Ridge version — scaler format unchanged
FEATURE_NAMES = [
    "gpu_temp_at_start",
    "prev_job_power_w",
    "next_job_power_w",
    "next_job_duration_s",
    "T_eq_next",
    "delta_T_eq",
    "physics_pred_peak",
]

X_flat  = []
y_peak  = []
y_throt = []

for row in rows:
    phys_peak = float(row["physics_pred_peak"])
    X_flat.append([
        float(row["gpu_temp_at_start"]),
        float(row["prev_job_power_w"]),
        float(row["next_job_power_w"]),
        float(row["next_job_duration_s"]),
        float(row["T_eq_next"]),
        float(row["delta_T_eq"]),
        phys_peak,
    ])
    y_peak.append(float(row["actual_peak_temp"]))
    y_throt.append(int(row["did_throttle"]))

X_flat  = np.array(X_flat,  dtype=np.float32)
y_peak  = np.array(y_peak,  dtype=np.float32)
y_throt = np.array(y_throt, dtype=np.float32)

print(f"  Peak temp — mean={y_peak.mean():.1f}C  std={y_peak.std():.1f}C")
print(f"  Throttle  — {int(y_throt.sum())} positive / {len(y_throt)} total")

# Physics residual — LSTM predicts this, not the raw peak
# This removes the bulk of the signal that physics already captures,
# leaving the LSTM to learn the history-dependent corrections
y_residual = y_peak - X_flat[:, 6]  # col 6 = physics_pred_peak
print(f"  Residual  — mean={y_residual.mean():.2f}C  std={y_residual.std():.2f}C\n")

# Fit scaler on flat features (saved for inference)
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X_flat)

# Build sequences: each sample is SEQ_LEN consecutive rows
# X_seq[i] = rows[i : i+SEQ_LEN]   (shape: SEQ_LEN x N_FEATURES)
# y_res[i]  = residual of row[i+SEQ_LEN]  (the next transition to predict)
# y_cls[i]  = did_throttle of row[i+SEQ_LEN]
X_seq = []
y_res = []
y_cls = []

for i in range(len(X_scaled) - SEQ_LEN):
    X_seq.append(X_scaled[i : i + SEQ_LEN])   # history window
    y_res.append(y_residual[i + SEQ_LEN])      # what we're predicting
    y_cls.append(y_throt[i + SEQ_LEN])

X_seq = np.array(X_seq, dtype=np.float32)  # (N, SEQ_LEN, n_features)
y_res = np.array(y_res, dtype=np.float32)
y_cls = np.array(y_cls, dtype=np.float32)

n_samples, n_features = X_seq.shape[0], X_seq.shape[2]
print(f"Sequence dataset: {n_samples} samples  "
      f"seq_len={SEQ_LEN}  features={n_features}")


# ── Train/val split (time-ordered — no shuffle) ───────────────────────────────
split    = int(0.8 * n_samples)
X_tr, X_val = X_seq[:split],  X_seq[split:]
yr_tr, yr_val = y_res[:split], y_res[split:]
yc_tr, yc_val = y_cls[:split], y_cls[split:]

print(f"  Train: {len(X_tr)}  Val: {len(X_val)}\n")


# ── Dataset ───────────────────────────────────────────────────────────────────
class TransitionDataset(Dataset):
    def __init__(self, X, y_reg, y_cls):
        self.X     = torch.from_numpy(X)
        self.y_reg = torch.from_numpy(y_reg).unsqueeze(1)
        self.y_cls = torch.from_numpy(y_cls).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_reg[idx], self.y_cls[idx]


train_loader = DataLoader(
    TransitionDataset(X_tr, yr_tr, yc_tr),
    batch_size=BATCH_SIZE, shuffle=True,
)
val_loader = DataLoader(
    TransitionDataset(X_val, yr_val, yc_val),
    batch_size=BATCH_SIZE, shuffle=False,
)


# ── LSTM model ────────────────────────────────────────────────────────────────
class ThermalLSTM(nn.Module):
    """
    Two-headed LSTM for thermal prediction.

    Takes a sequence of job transition feature vectors and outputs:
      - residual_pred: correction to add to the physics peak prediction
      - throttle_prob: probability that the next job will cause throttling
    """
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            dropout     = dropout if num_layers > 1 else 0.0,
            batch_first = True,
        )
        self.dropout    = nn.Dropout(dropout)
        # Regression head: predicts physics residual
        self.reg_head   = nn.Linear(hidden_size, 1)
        # Classification head: predicts throttle probability
        self.cls_head   = nn.Sequential(
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        # Take only the last timestep's hidden state
        last   = self.dropout(out[:, -1, :])
        return self.reg_head(last), self.cls_head(last)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")

model = ThermalLSTM(
    input_size  = n_features,
    hidden_size = HIDDEN_SIZE,
    num_layers  = NUM_LAYERS,
    dropout     = DROPOUT,
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_params:,}\n")

optimizer  = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=10, verbose=True
)
mse_loss   = nn.MSELoss()
bce_loss   = nn.BCELoss()


# ── Training loop ─────────────────────────────────────────────────────────────
print("=" * 55)
print("Training LSTM...")
print(f"  Epochs:      {EPOCHS}  (early stop patience={PATIENCE})")
print(f"  Batch size:  {BATCH_SIZE}")
print(f"  LR:          {LR}")
print(f"  Loss:        {LAMBDA_REG}*MSE(residual) + {LAMBDA_CLS}*BCE(throttle)")
print("=" * 55)

best_val_loss  = float("inf")
best_epoch     = 0
patience_count = 0
history        = []

for epoch in range(1, EPOCHS + 1):
    # ── Train ──
    model.train()
    train_loss = 0.0
    for X_b, yr_b, yc_b in train_loader:
        X_b  = X_b.to(device)
        yr_b = yr_b.to(device)
        yc_b = yc_b.to(device)

        optimizer.zero_grad()
        pred_res, pred_cls = model(X_b)
        loss = LAMBDA_REG * mse_loss(pred_res, yr_b) + \
               LAMBDA_CLS * bce_loss(pred_cls, yc_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item() * len(X_b)
    train_loss /= len(train_loader.dataset)

    # ── Validate ──
    model.eval()
    val_loss  = 0.0
    val_res_preds, val_res_true = [], []
    val_cls_preds, val_cls_true = [], []

    with torch.no_grad():
        for X_b, yr_b, yc_b in val_loader:
            X_b  = X_b.to(device)
            yr_b = yr_b.to(device)
            yc_b = yc_b.to(device)

            pred_res, pred_cls = model(X_b)
            loss = LAMBDA_REG * mse_loss(pred_res, yr_b) + \
                   LAMBDA_CLS * bce_loss(pred_cls, yc_b)
            val_loss += loss.item() * len(X_b)

            val_res_preds.extend(pred_res.cpu().numpy().flatten())
            val_res_true.extend(yr_b.cpu().numpy().flatten())
            val_cls_preds.extend((pred_cls.cpu().numpy().flatten() > 0.5).astype(int))
            val_cls_true.extend(yc_b.cpu().numpy().flatten().astype(int))

    val_loss /= len(val_loader.dataset)
    scheduler.step(val_loss)

    # Metrics
    val_res_mae = mean_absolute_error(val_res_true, val_res_preds)
    val_cls_acc = accuracy_score(val_cls_true, val_cls_preds) if len(set(val_cls_true)) > 1 else float("nan")

    history.append({
        "epoch": epoch, "train_loss": train_loss,
        "val_loss": val_loss, "val_mae": val_res_mae,
    })

    if epoch % 10 == 0 or epoch == 1:
        print(f"  Epoch {epoch:>4}/{EPOCHS}  "
              f"train={train_loss:.4f}  val={val_loss:.4f}  "
              f"MAE={val_res_mae:.3f}C  "
              f"cls_acc={val_cls_acc:.1%}" if not math.isnan(val_cls_acc)
              else f"  Epoch {epoch:>4}/{EPOCHS}  "
                   f"train={train_loss:.4f}  val={val_loss:.4f}  "
                   f"MAE={val_res_mae:.3f}C")

    # Early stopping + save best
    if val_loss < best_val_loss:
        best_val_loss  = val_loss
        best_epoch     = epoch
        patience_count = 0
        torch.save(model.state_dict(), "lstm_model.pt")
    else:
        patience_count += 1
        if patience_count >= PATIENCE:
            print(f"\n  Early stop at epoch {epoch} (best was epoch {best_epoch})")
            break

print(f"\nBest val loss: {best_val_loss:.4f}  at epoch {best_epoch}")


# ── Final evaluation (load best checkpoint) ───────────────────────────────────
print("\nEvaluating best model on validation set...")
model.load_state_dict(torch.load("lstm_model.pt", map_location=device))
model.eval()

all_res_pred, all_res_true = [], []
all_cls_pred, all_cls_true = [], []
all_phys_pred               = []

with torch.no_grad():
    for X_b, yr_b, yc_b in val_loader:
        pred_res, pred_cls = model(X_b.to(device))
        all_res_pred.extend(pred_res.cpu().numpy().flatten())
        all_res_true.extend(yr_b.numpy().flatten())
        all_cls_pred.extend((pred_cls.cpu().numpy().flatten() > 0.5).astype(int))
        all_cls_true.extend(yc_b.numpy().flatten().astype(int))

# Reconstruct actual peak predictions
# val_phys_peak = physics peak for each val sample (last step of sequence)
val_phys_peaks = X_flat[split + SEQ_LEN:, 6]   # col 6 = physics_pred_peak
n_eval = min(len(all_res_pred), len(val_phys_peaks))

actual_peaks   = np.array(all_res_true[:n_eval]) + val_phys_peaks[:n_eval]
lstm_peaks     = np.array(all_res_pred[:n_eval]) + val_phys_peaks[:n_eval]
phys_only      = val_phys_peaks[:n_eval]
actual_raw     = y_peak[split + SEQ_LEN : split + SEQ_LEN + n_eval]

phys_mae  = mean_absolute_error(actual_raw, phys_only)
lstm_mae  = mean_absolute_error(actual_raw, lstm_peaks)
improvement = (phys_mae - lstm_mae) / phys_mae * 100

cls_acc = accuracy_score(all_cls_true[:n_eval], all_cls_pred[:n_eval]) \
          if len(set(all_cls_true[:n_eval])) > 1 else float("nan")

print(f"\n  {'Metric':<30} {'Physics only':>14} {'Physics+LSTM':>14}")
print(f"  {'-'*30} {'-'*14} {'-'*14}")
print(f"  {'Peak temp MAE (C)':<30} {phys_mae:>13.3f}C {lstm_mae:>13.3f}C")
print(f"  {'Improvement':<30} {'—':>14} {improvement:>+13.1f}%")
if not math.isnan(cls_acc):
    print(f"  {'Throttle accuracy':<30} {'—':>14} {cls_acc:>13.1%}")


# ── Save ──────────────────────────────────────────────────────────────────────
joblib.dump(scaler, "predictor_scaler.pkl")

config = {
    "gpu_name":        GPU_NAME,
    "tau_s":           TAU,
    "T_max_c":         T_MAX,
    "ambient_c":       AMBIENT,
    "power_cap_w":     POWER_CAP,
    "model_type":      "lstm",
    "seq_len":         SEQ_LEN,
    "hidden_size":     HIDDEN_SIZE,
    "num_layers":      NUM_LAYERS,
    "n_features":      n_features,
    "physics_mae_c":   round(float(phys_mae), 3),
    "lstm_mae_c":      round(float(lstm_mae), 3),
    "best_epoch":      best_epoch,
    "features":        FEATURE_NAMES,
    "target_regression":     "residual_vs_physics_peak",
    "target_classification": "did_throttle",
}

with open("predictor_config.json", "w") as f:
    json.dump(config, f, indent=2)

eval_lines = [
    f"GPU: {GPU_NAME}",
    f"Model: LSTM  hidden={HIDDEN_SIZE}  layers={NUM_LAYERS}  seq_len={SEQ_LEN}",
    f"Training samples: {len(X_tr)}  Val samples: {len(X_val)}",
    f"Best epoch: {best_epoch} / {EPOCHS}",
    f"",
    f"Physics-only MAE:  {phys_mae:.3f}C",
    f"Physics+LSTM MAE:  {lstm_mae:.3f}C",
    f"Improvement:       {improvement:+.1f}%",
    f"Throttle accuracy: {cls_acc:.1%}" if not math.isnan(cls_acc) else "Throttle accuracy: N/A (no events in val set)",
]
with open("prediction_eval.txt", "w") as f:
    f.write("\n".join(eval_lines))

print(f"\nSaved:")
print(f"  lstm_model.pt        — LSTM weights")
print(f"  predictor_scaler.pkl — feature scaler")
print(f"  predictor_config.json")
print(f"  prediction_eval.txt")
print(f"\nRun phase3_live_predictor.py next.")
