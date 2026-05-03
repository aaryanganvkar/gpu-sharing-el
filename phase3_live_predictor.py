"""
phase3_live_predictor.py  (LSTM — datacenter mode)
====================================================
Simulates datacenter-style GPU usage: jobs run back-to-back with no idle
gaps. Heavy jobs run 30-60s so real thermal buildup occurs.

ETA method:
  Exponential moving average (EMA) of dT/dt — stable, noise-resistant.
  When GPU is warming:  ETA = headroom / ema_rate
  When LSTM peak > T_MAX: also runs Newton simulation, takes the minimum.

Migration placeholder:
  Logs details and continues — no exit(). In Phase 6 this becomes
  actual checkpoint + CPU handoff.

Run AFTER phase3_train_predictor.py
"""

import pynvml
import torch
import torch.nn as nn
import threading
import time
import math
import json
import random
import collections
import joblib
import numpy as np

from interceptor import JobInterceptor


# ── LSTM definition (must match training) ─────────────────────────────────────
class ThermalLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout  = nn.Dropout(dropout)
        self.reg_head = nn.Linear(hidden_size, 1)
        self.cls_head = nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid())

    def forward(self, x):
        out, _ = self.lstm(x)
        last   = self.dropout(out[:, -1, :])
        return self.reg_head(last), self.cls_head(last)


# ── Load config and model ─────────────────────────────────────────────────────
with open("predictor_config.json") as f:
    cfg = json.load(f)

TAU        = cfg["tau_s"]
T_MAX      = cfg["T_max_c"]
AMBIENT    = cfg["ambient_c"]
POWER_CAP  = cfg["power_cap_w"]
GPU_NAME   = cfg["gpu_name"]
SEQ_LEN    = cfg["seq_len"]
HIDDEN     = cfg["hidden_size"]
N_LAYERS   = cfg["num_layers"]
N_FEATURES = cfg["n_features"]

MIGRATE_ETA_THRESHOLD = 30   # trigger migration when ETA <= this

scaler       = joblib.load("predictor_scaler.pkl")
infer_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lstm_model   = ThermalLSTM(N_FEATURES, HIDDEN, N_LAYERS, dropout=0.0).to(infer_device)
lstm_model.load_state_dict(torch.load("lstm_model.pt", map_location=infer_device))
lstm_model.eval()

print(f"Loaded LSTM — GPU: {GPU_NAME}")
print(f"  seq_len={SEQ_LEN}  hidden={HIDDEN}  layers={N_LAYERS}")
print(f"  Physics MAE: {cfg['physics_mae_c']}C  LSTM MAE: {cfg['lstm_mae_c']}C\n")


# ── GPU reader ────────────────────────────────────────────────────────────────
GPU_INDEX = 0
pynvml.nvmlInit()
handle   = pynvml.nvmlDeviceGetHandleByIndex(GPU_INDEX)
cuda_dev = torch.device(f"cuda:{GPU_INDEX}")


def read_gpu():
    temp  = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
    util  = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
    try:
        flags     = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
        throttled = bool(flags & pynvml.nvmlClocksThrottleReasonSwThermalSlowdown)
    except Exception:
        throttled = False
    clk = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
    return {"temp": temp, "power": round(power, 1), "util": util,
            "throttled": throttled, "clock_mhz": clk}


# ── Physics helpers ───────────────────────────────────────────────────────────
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


# ── EMA-based temperature tracking ───────────────────────────────────────────
# Alpha=0.2: weights recent readings heavily, suppresses 1°C sensor noise
EMA_ALPHA  = 0.2
ema_temp   = None   # EMA of temperature itself
ema_rate   = 0.0    # EMA of dT/dt (°C/s)

# Separate EMA for LSTM combined_peak to prevent ETA flickering
PEAK_ALPHA = 0.25
ema_peak   = None


def update_ema(current_temp: float) -> float:
    """Update EMA tracker, return smoothed dT/dt in °C/s."""
    global ema_temp, ema_rate
    if ema_temp is None:
        ema_temp = float(current_temp)
        ema_rate = 0.0
        return 0.0
    new_ema  = EMA_ALPHA * float(current_temp) + (1 - EMA_ALPHA) * ema_temp
    raw_rate = new_ema - ema_temp          # change per second
    ema_rate = EMA_ALPHA * raw_rate + (1 - EMA_ALPHA) * ema_rate
    ema_temp = new_ema
    return ema_rate


def compute_eta(current_temp: float, smoothed_peak: float | None) -> float:
    """
    Compute ETA to T_MAX using two methods, return the minimum finite result.

    Method 1 — EMA rate extrapolation (fires whenever GPU is warming):
        ETA = (T_MAX - current_temp) / ema_rate
        Rate threshold = 0.15°C/s to reject sensor noise.

    Method 2 — Newton simulation (fires when LSTM peak >= T_MAX):
        Simulates T(t) = ema_peak + (T - ema_peak)*exp(-t/tau)
        until T crosses T_MAX.

    Both methods are independent — either can produce a finite ETA.
    """
    if current_temp >= T_MAX:
        return 0.0

    headroom = T_MAX - current_temp
    results  = []

    if ema_rate > 0.15:
        results.append(headroom / ema_rate)

    if smoothed_peak is not None and smoothed_peak >= T_MAX:
        T, t = float(current_temp), 0.0
        while t < 600:
            T  = smoothed_peak + (T - smoothed_peak) * math.exp(-1.0 / TAU)
            t += 1.0
            if T >= T_MAX:
                results.append(t)
                break

    return round(min(results), 1) if results else float("inf")


# ── LSTM prediction ───────────────────────────────────────────────────────────
sequence_window = collections.deque(maxlen=SEQ_LEN)


def build_fv(gpu_temp, prev_power, next_job):
    next_power = next_job.get("power_w", prev_power)
    next_dur   = next_job.get("duration_s") or 30.0
    T_eq_next  = next_job.get("T_eq", T_eq_from_power(next_power))
    delta_T_eq = T_eq_next - gpu_temp
    phys_peak  = physics_predict_peak(gpu_temp, next_power, next_dur)
    return np.array([
        gpu_temp, prev_power, next_power,
        next_dur, T_eq_next, delta_T_eq, phys_peak,
    ], dtype=np.float32)


def predict(gpu_temp, prev_power, next_job):
    global ema_peak

    next_power = next_job.get("power_w", prev_power)
    next_dur   = next_job.get("duration_s") or 30.0
    phys_peak  = physics_predict_peak(gpu_temp, next_power, next_dur)

    fv = build_fv(gpu_temp, prev_power, next_job)
    sequence_window.append(fv)

    window_size = len(sequence_window)
    using_lstm  = window_size >= SEQ_LEN

    if using_lstm:
        seq_np = np.array(list(sequence_window), dtype=np.float32)
        seq_np = scaler.transform(seq_np)
        seq_t  = torch.from_numpy(seq_np).unsqueeze(0).to(infer_device)
        with torch.no_grad():
            pred_res, pred_cls = lstm_model(seq_t)
        correction = float(pred_res.cpu().item())
        throt_prob = float(pred_cls.cpu().item())
        comb_peak  = phys_peak + correction
    else:
        correction = 0.0
        throt_prob = 0.0
        comb_peak  = phys_peak

    # EMA-smooth the combined peak
    if ema_peak is None:
        ema_peak = comb_peak
    else:
        ema_peak = PEAK_ALPHA * comb_peak + (1 - PEAK_ALPHA) * ema_peak

    eta = compute_eta(gpu_temp, ema_peak if using_lstm else None)

    return {
        "phys_peak":   round(phys_peak, 1),
        "comb_peak":   round(comb_peak, 1),
        "ema_peak":    round(ema_peak,  1),
        "correction":  round(correction, 2),
        "throt_prob":  round(throt_prob, 2),
        "eta":         eta,
        "ema_rate":    round(ema_rate, 3),
        "using_lstm":  using_lstm,
        "window_size": window_size,
    }


# ── Migration placeholder ─────────────────────────────────────────────────────
def migrate(gpu_temp, eta, job_label, reason):
    """
    Phase 6 will replace this with: checkpoint → free VRAM → reload on CPU.
    For now: log and continue (no exit).
    """
    print(f"\n{'='*65}")
    print(f"  *** MIGRATE TRIGGERED ***")
    print(f"  Reason:   {reason}")
    print(f"  GPU temp: {gpu_temp}C")
    print(f"  ETA:      {eta:.1f}s until throttle")
    print(f"  Job:      {job_label}")
    print(f"  Action:   [PLACEHOLDER] checkpoint + CPU handoff")
    print(f"{'='*65}\n")


# ── Models ────────────────────────────────────────────────────────────────────
light_model = nn.Sequential(
    nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 256)
).to(cuda_dev)

heavy_model = nn.Sequential(
    nn.Linear(1024, 4096), nn.ReLU(),
    nn.Linear(4096, 4096), nn.ReLU(),
    nn.Linear(4096, 1024),
).to(cuda_dev).half()

conv_model = nn.Sequential(
    nn.Conv2d(3, 64, 3, padding=1),   nn.ReLU(),
    nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
).to(cuda_dev)


class AttentionBlock(nn.Module):
    def forward(self, x):
        return nn.functional.scaled_dot_product_attention(x, x, x)


attn_model = AttentionBlock().to(cuda_dev)

MODEL_MAP = {
    "heavy_mlp":   (heavy_model, lambda: torch.randn(32, 1024, device=cuda_dev).half()),
    "conv_medium": (conv_model,  lambda: torch.randn(8, 3, 112, 112, device=cuda_dev)),
    "light_mlp":   (light_model, lambda: torch.randn(64, 256, device=cuda_dev)),
    "attention":   (attn_model,  lambda: torch.randn(4, 32, 64, device=cuda_dev)),
}


# ── Single persistent worker thread — no gaps between jobs ───────────────────
current_model = [None]
current_infn  = [None]
load_event    = threading.Event()


def load_worker():
    criterion = nn.MSELoss()
    while True:
        load_event.wait(timeout=0.1)
        if current_model[0] is None:
            continue
        try:
            x    = current_infn[0]()
            out  = current_model[0](x)
            loss = criterion(out.float(), torch.zeros_like(out.float()))
            loss.backward()
            torch.cuda.synchronize(GPU_INDEX)
        except Exception:
            pass


worker = threading.Thread(target=load_worker, daemon=True)
worker.start()


def switch_job(name):
    model, inf_fn    = MODEL_MAP[name]
    current_model[0] = model
    current_infn[0]  = inf_fn
    load_event.set()


def pause_load():
    current_model[0] = None
    load_event.clear()


# ── Interceptor ───────────────────────────────────────────────────────────────
interceptor = JobInterceptor(
    thermal_table_path="workload_thermal_table.json",
    min_calls_for_job=1,
)
interceptor.start()


# ── Datacenter job queue ──────────────────────────────────────────────────────
# Back-to-back jobs, long durations — mimics a real GPU cluster queue.
random.seed(99)

QUEUE = []
# Warmup: mixed light/medium to fill LSTM window (SEQ_LEN transitions needed)
for _ in range(SEQ_LEN + 2):
    QUEUE.append(random.choice([
        ("light_mlp",   30),
        ("conv_medium", 35),
        ("attention",   30),
    ]))
# Sustained heavy — throttle risk zone
for _ in range(15):
    QUEUE.append(random.choice([
        ("heavy_mlp", 50),
        ("heavy_mlp", 55),
        ("heavy_mlp", 60),
        ("conv_medium", 45),
    ]))
# Cooldown
for _ in range(4):
    QUEUE.append(("light_mlp", 30))

total_runtime = sum(d for _, d in QUEUE)
print(f"Job queue: {len(QUEUE)} jobs  (~{total_runtime // 60} min total)")
print(f"  Warmup:   {SEQ_LEN + 2} jobs (fills LSTM window)")
print(f"  Heavy:    15 sustained heavy jobs  ← throttle zone")
print(f"  Cooldown: 4 jobs\n")


# ── Main loop ─────────────────────────────────────────────────────────────────
print("=" * 82)
print("DATACENTER THROTTLE PREDICTOR  (LSTM + EMA)")
print(f"  Migration trigger: ETA <= {MIGRATE_ETA_THRESHOLD}s")
print("=" * 82)
print()
print(f"  {'t':>5}  {'Tmp':>4}  {'Pwr':>4}  {'Job':<14}  "
      f"{'EmPk':>5}  {'Cor':>5}  {'dT/dt':>5}  {'Risk':>4}  "
      f"{'ETA':>7}  {'Win':>4}  Status")
print(f"  {'-'*5}  {'-'*4}  {'-'*4}  {'-'*14}  "
      f"{'-'*5}  {'-'*5}  {'-'*5}  {'-'*4}  "
      f"{'-'*7}  {'-'*4}  {'-'*16}")

job_idx        = 0
job_end_time   = 0.0
current_label  = "none"
migration_done = False
prev_power     = 0.0
tick           = 0
migrated_jobs  = 0

try:
    while job_idx < len(QUEUE) or time.time() < job_end_time:

        # Start next job immediately when current one ends
        if time.time() >= job_end_time and job_idx < len(QUEUE):
            name, dur     = QUEUE[job_idx]
            current_label = name
            job_end_time  = time.time() + dur
            switch_job(name)
            interceptor.notify_job_start(name, duration_s=float(dur))
            migration_done = False
            ema_peak       = None   # reset peak EMA on job switch
            print(f"\n  ── [{job_idx+1}/{len(QUEUE)}] {name}  {dur}s ──\n")
            job_idx += 1

        r         = read_gpu()
        gpu_temp  = r["temp"]
        gpu_power = r["power"]

        update_ema(gpu_temp)

        next_job = interceptor.peek_next_job() or {
            "workload_type": current_label,
            "power_w":       gpu_power,
            "T_eq":          T_eq_from_power(gpu_power),
            "duration_s":    30.0,
        }

        pred       = predict(gpu_temp, prev_power, next_job)
        prev_power = gpu_power

        eta     = pred["eta"]
        eta_str = f"{eta:6.0f}s" if eta < float("inf") else "    inf"

        remaining = max(0.0, job_end_time - time.time())

        # Status and migration trigger
        if r["throttled"] or gpu_temp >= T_MAX:
            status = "!! THROTTLE !!"
        elif eta != float("inf") and eta <= MIGRATE_ETA_THRESHOLD and not migration_done:
            migration_done = True
            migrated_jobs += 1
            status         = "-> MIGRATE"
            tag = "LSTM" if pred["using_lstm"] else "RATE"
            print(f"\n  *** MIGRATE [{tag}]  t={tick}s  job={current_label} ***")
            print(f"  GPU:      {gpu_temp}C   power={gpu_power}W")
            print(f"  dT/dt:    {pred['ema_rate']:+.3f}C/s")
            print(f"  EMA peak: {pred['ema_peak']}C")
            print(f"  LSTM cor: {pred['correction']:+.2f}C")
            print(f"  Risk:     {pred['throt_prob']:.0%}")
            print(f"  ETA:      {eta:.1f}s  (remaining in job: {remaining:.0f}s)\n")
            migrate(
                gpu_temp  = gpu_temp,
                eta       = eta,
                job_label = current_label,
                reason    = f"ETA {eta:.1f}s <= {MIGRATE_ETA_THRESHOLD}s  "
                            f"dT/dt={pred['ema_rate']:+.3f}C/s",
            )
        elif migration_done:
            status = "post-migrate"
        else:
            status = f"[{pred['window_size']}/{SEQ_LEN}]" if not pred["using_lstm"] else "OK"

        print(f"  {tick:>5}s  {gpu_temp:>3}C  {gpu_power:>3.0f}W  {current_label:<14}  "
              f"{pred['ema_peak']:>4.0f}C  {pred['correction']:>+4.0f}C  "
              f"{pred['ema_rate']:>+5.2f}  {pred['throt_prob']:>3.0%}  "
              f"{eta_str}  {pred['window_size']:>2}/{SEQ_LEN}  {status}")

        time.sleep(1.0)
        tick += 1

except KeyboardInterrupt:
    print("\nStopped by user.")
finally:
    pause_load()
    interceptor.stop()
    pynvml.nvmlShutdown()
    print(f"\nSummary: {job_idx} jobs  {migrated_jobs} migrations  {tick}s runtime")
    print("\nColumn guide:")
    print("  EmPk  = EMA-smoothed LSTM combined peak (stable, no flicker)")
    print("  Cor   = raw LSTM correction this tick")
    print("  dT/dt = EMA-smoothed temperature rate of change (C/s)")
    print("  Risk  = LSTM throttle probability")
    print("  ETA   = seconds until throttle (rate method + Newton sim)")
    print("  Win   = LSTM window fill level")
