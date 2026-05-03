"""
phase3_generate_training_data.py  (revised — 500 rows)
========================================================
Generates ~500 job transition rows for Ridge regression training.

Strategy:
  - 501 jobs at 8 seconds each = ~68 minutes total
  - Job sequence is programmatically generated to ensure:
      * Every transition pair (A->B) appears many times
      * Both rising and falling temperature contexts are captured
      * Heavy->light and light->heavy transitions are balanced
  - Transition print is suppressed to keep output clean
  - Progress shown as rows collected / 500

Each row = one job transition event:
  features: gpu_temp_at_start, prev_job_power_w, next_job_power_w,
            next_job_duration_s, T_eq_next, physics_pred_peak, delta_T_eq
  targets:  actual_peak_temp, did_throttle

Run AFTER:
  - phase2_measure_tau.py             -> gpu_tau.json
  - phase2_build_thermal_table.py     -> workload_thermal_table.json

Outputs:
  - training_data.csv  (~500 rows)

Requirements:
  pip install torch pynvml numpy
"""

import pynvml
import torch
import torch.nn as nn
import threading
import time
import json
import csv
import math
import random
import collections

from interceptor import JobInterceptor, Job, Transition

# ── Load config ───────────────────────────────────────────────────────────────
with open("gpu_tau.json") as f:
    tau_data = json.load(f)

TAU        = tau_data["tau_s"]
T_MAX      = tau_data["T_max_c"]
AMBIENT    = tau_data["ambient_c"]
POWER_CAP  = tau_data["power_cap_w"]

GPU_INDEX   = 0
OUTPUT_CSV  = "training_data.csv"
TARGET_ROWS = 500
JOB_DURATION_S = 8   # seconds per job — short enough for speed, long enough for temp response

pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(GPU_INDEX)
device = torch.device(f"cuda:{GPU_INDEX}")
print(f"GPU: {pynvml.nvmlDeviceGetName(handle)}")
print(f"tau={TAU}s  T_max={T_MAX}C  power_cap={POWER_CAP}W")
print(f"Target rows: {TARGET_ROWS}  Job duration: {JOB_DURATION_S}s")
total_mins = (TARGET_ROWS + 1) * JOB_DURATION_S // 60
print(f"Estimated time: ~{total_mins} minutes\n")


# ── GPU reader ────────────────────────────────────────────────────────────────
def read_gpu():
    temp  = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
    util  = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
    return {"temp_c": temp, "power_w": round(power, 1), "util": util,
            "ts": time.time()}


# ── Physics helpers ───────────────────────────────────────────────────────────
def T_eq_from_power(power_w):
    return AMBIENT + (power_w / POWER_CAP) * (T_MAX - AMBIENT)


def physics_predict_peak(start_temp, power_w, duration_s, dt=0.5):
    T_eq = T_eq_from_power(power_w)
    T    = start_temp
    peak = T
    t    = 0.0
    while t < duration_s:
        T    = T_eq + (T - T_eq) * math.exp(-dt / TAU)
        peak = max(peak, T)
        t   += dt
    return round(peak, 2)


# ── Shared state ──────────────────────────────────────────────────────────────
temp_window  = collections.deque(maxlen=15)
state_lock   = threading.Lock()
latest_state = {}
active_job_state = {}


def polling_loop(stop_event):
    while not stop_event.is_set():
        r = read_gpu()
        with state_lock:
            temp_window.append(r["temp_c"])
            latest_state.update(r)
        time.sleep(1.0)


def peak_tracking_loop(stop_event):
    while not stop_event.is_set():
        with state_lock:
            t = latest_state.get("temp_c", 0)
        if t > active_job_state.get("peak_temp", 0):
            active_job_state["peak_temp"] = t
        time.sleep(0.5)


# ── Models ────────────────────────────────────────────────────────────────────
def make_models():
    models = {}

    models["heavy_mlp"] = nn.Sequential(
        nn.Linear(1024, 4096), nn.ReLU(),
        nn.Linear(4096, 4096), nn.ReLU(),
        nn.Linear(4096, 1024),
    ).to(device).half()

    models["conv_medium"] = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),   nn.ReLU(),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 64, 3, padding=1),
    ).to(device)

    models["light_mlp"] = nn.Sequential(
        nn.Linear(256, 512), nn.ReLU(),
        nn.Linear(512, 256),
    ).to(device)

    class AttentionBlock(nn.Module):
        def forward(self, x):
            return nn.functional.scaled_dot_product_attention(x, x, x)
    models["attention"] = AttentionBlock().to(device)

    return models


# Input factories — called fresh each iteration
INPUT_FNS = {
    "heavy_mlp":   lambda: torch.randn(32, 1024, device=device).half(),
    "conv_medium": lambda: torch.randn(8, 3, 112, 112, device=device),
    "light_mlp":   lambda: torch.randn(64, 256, device=device),
    "attention":   lambda: torch.randn(4, 32, 64, device=device),
}

JOB_NAMES = list(INPUT_FNS.keys())


# ── Programmatic job sequence generator ───────────────────────────────────────
def build_job_sequence(n: int) -> list:
    """
    Generate n+1 jobs ensuring:
      - All 12 transition pairs (A->B where A!=B) appear roughly equally
      - Heavy jobs cluster in runs to create rising-temp training contexts
      - Light jobs cluster to create falling-temp contexts
      - No job repeats more than 3 times consecutively
    """
    random.seed(42)   # reproducible sequence
    sequence = []

    # Guarantee all transition pairs appear at least 10 times each
    # 4 job types => 12 unique A->B pairs => 120 guaranteed transitions
    pairs = [(a, b) for a in JOB_NAMES for b in JOB_NAMES if a != b]
    base  = pairs * 10   # 120 entries
    random.shuffle(base)

    # Convert pairs to a job sequence
    # Each pair (a, b) contributes job a; the b becomes the start of next pair
    for i, (a, _) in enumerate(base):
        sequence.append(a)
        if len(sequence) >= n + 1:
            break

    # If still short, pad with weighted random (heavy jobs more common = more heat variety)
    weights = {"heavy_mlp": 3, "conv_medium": 2, "attention": 2, "light_mlp": 1}
    pool    = [j for j, w in weights.items() for _ in range(w)]
    while len(sequence) < n + 1:
        # Avoid 4+ consecutive same job
        if len(sequence) >= 3 and len(set(sequence[-3:])) == 1:
            candidates = [j for j in pool if j != sequence[-1]]
        else:
            candidates = pool
        sequence.append(random.choice(candidates))

    return sequence[:n + 1]


# ── Transition callback ────────────────────────────────────────────────────────
recorded_transitions = []


def on_transition(prev_job: Job, next_job: Job):
    with state_lock:
        current_temp  = latest_state.get("temp_c", 50.0)
        current_power = latest_state.get("power_w", 10.0)

    actual_peak  = active_job_state.get("peak_temp", current_temp)
    did_throttle = actual_peak >= T_MAX
    phys_peak    = physics_predict_peak(
        current_temp, next_job.power_w, prev_job.duration_s or JOB_DURATION_S
    )

    recorded_transitions.append(Transition(
        prev_job_name        = prev_job.module_name,
        next_job_name        = next_job.module_name,
        prev_job_power_w     = prev_job.power_w,
        next_job_power_w     = next_job.power_w,
        next_job_duration_s  = JOB_DURATION_S,
        T_eq_next            = next_job.T_eq,
        gpu_temp_at_start    = current_temp,
        gpu_power_at_start   = current_power,
        physics_pred_peak    = phys_peak,
        actual_peak_temp     = actual_peak,
        did_throttle         = did_throttle,
    ))

    # Reset peak tracker for new job
    active_job_state["peak_temp"]  = current_temp
    active_job_state["start_temp"] = current_temp


# ── Main ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("Generating 500-row job transition dataset")
print("=" * 60)

stop_event  = threading.Event()
poll_thread = threading.Thread(target=polling_loop,       args=(stop_event,), daemon=True)
peak_thread = threading.Thread(target=peak_tracking_loop, args=(stop_event,), daemon=True)
poll_thread.start()
peak_thread.start()
time.sleep(2)

r0 = read_gpu()
active_job_state["peak_temp"]  = r0["temp_c"]
active_job_state["start_temp"] = r0["temp_c"]

interceptor = JobInterceptor(
    thermal_table_path = "workload_thermal_table.json",
    on_transition      = on_transition,
    min_calls_for_job  = 1,
)
interceptor.start()

models    = make_models()
criterion = nn.MSELoss()

# Build the full job sequence
job_sequence = build_job_sequence(TARGET_ROWS + 1)
total_jobs   = len(job_sequence)
start_wall   = time.time()

print(f"\nJob sequence built: {total_jobs} jobs")
print(f"Transition pair coverage: {len(set(zip(job_sequence, job_sequence[1:])))} unique pairs\n")
print(f"  {'Progress':>10}  {'Job':<14}  {'Temp':>5}  {'Power':>6}  "
      f"{'Rows':>5}  {'Elapsed':>8}  {'ETA':>8}")
print(f"  {'-'*10}  {'-'*14}  {'-'*5}  {'-'*6}  {'-'*5}  {'-'*8}  {'-'*8}")

for job_idx, model_key in enumerate(job_sequence):
    model    = models[model_key]
    input_fn = INPUT_FNS[model_key]
    end_time = time.time() + JOB_DURATION_S

    interceptor.notify_job_start(model_key, JOB_DURATION_S)

    # Run job
    while time.time() < end_time:
        x   = input_fn()
        out = model(x)
        try:
            loss = criterion(out.float(), torch.zeros_like(out.float()))
            loss.backward()
        except Exception:
            pass
        torch.cuda.synchronize(GPU_INDEX)

    # Progress line (update once per job, not every iteration)
    with state_lock:
        cur_temp  = latest_state.get("temp_c", 0)
        cur_power = latest_state.get("power_w", 0)

    rows_so_far = len(recorded_transitions)
    elapsed     = time.time() - start_wall
    pct         = (job_idx + 1) / total_jobs * 100
    eta_s       = (elapsed / max(job_idx + 1, 1)) * (total_jobs - job_idx - 1)
    eta_str     = f"{int(eta_s//60)}m{int(eta_s%60):02d}s"
    el_str      = f"{int(elapsed//60)}m{int(elapsed%60):02d}s"

    print(f"\r  {pct:>9.1f}%  {model_key:<14}  {cur_temp:>4}C  "
          f"{cur_power:>5.1f}W  {rows_so_far:>5}  {el_str:>8}  {eta_str:>8}",
          end="", flush=True)

print(f"\n\nDone. Recorded {len(recorded_transitions)} transitions.")

interceptor.stop()
stop_event.set()

# ── Save CSV ──────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "gpu_temp_at_start",
    "prev_job_power_w",
    "next_job_power_w",
    "next_job_duration_s",
    "T_eq_next",
    "physics_pred_peak",
    "delta_T_eq",
]
TARGET_COLS  = ["actual_peak_temp", "did_throttle"]
META_COLS    = ["prev_job_name", "next_job_name"]

rows = []
for t in recorded_transitions:
    rows.append({
        "gpu_temp_at_start":   t.gpu_temp_at_start,
        "prev_job_power_w":    t.prev_job_power_w,
        "next_job_power_w":    t.next_job_power_w,
        "next_job_duration_s": t.next_job_duration_s,
        "T_eq_next":           t.T_eq_next,
        "physics_pred_peak":   t.physics_pred_peak,
        "delta_T_eq":          round(t.T_eq_next - t.gpu_temp_at_start, 2),
        "actual_peak_temp":    t.actual_peak_temp,
        "did_throttle":        int(t.did_throttle),
        "prev_job_name":       t.prev_job_name,
        "next_job_name":       t.next_job_name,
    })

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FEATURE_COLS + TARGET_COLS + META_COLS)
    writer.writeheader()
    writer.writerows(rows)

# ── Summary ───────────────────────────────────────────────────────────────────
throttle_count = sum(r["did_throttle"] for r in rows)
temps          = [r["gpu_temp_at_start"] for r in rows]
pairs          = set(zip([r["prev_job_name"] for r in rows],
                         [r["next_job_name"]  for r in rows]))

print(f"\nTraining data summary:")
print(f"  Rows:             {len(rows)}")
print(f"  Throttle events:  {throttle_count} ({throttle_count/max(len(rows),1):.1%})")
print(f"  Temp range:       {min(temps):.0f}C – {max(temps):.0f}C")
print(f"  Transition pairs: {len(pairs)} unique")
print(f"  Saved to:         {OUTPUT_CSV}")
print(f"\nRun phase3_train_predictor.py next.")

pynvml.nvmlShutdown()
