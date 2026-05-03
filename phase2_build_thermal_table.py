"""
phase2_build_thermal_table.py
==============================
Measures the steady-state power draw and equilibrium temperature of each
workload type on your specific GPU.

Run this AFTER phase2_measure_tau.py has completed.

What it does:
  - For each workload, runs it for WARMUP_S seconds (temperature stabilizes),
    then records for RECORD_S seconds.
  - Computes mean power, std, mean temp, and estimated T_eq.
  - Allows GPU to cool between runs to keep measurements independent.
  - Saves results to workload_thermal_table.json.

Requirements:
  pip install torch pynvml numpy
"""

import pynvml
import torch
import torch.nn.functional as F
import threading
import time
import json
import numpy as np
import csv

# ── Load tau results from previous script ────────────────────────────────────
TAU_FILE = "gpu_tau.json"

try:
    with open(TAU_FILE) as f:
        tau_data = json.load(f)
    TAU       = tau_data["tau_s"]
    T_MAX     = tau_data["T_max_c"]
    AMBIENT   = tau_data["ambient_c"]
    POWER_CAP = tau_data["power_cap_w"]
    GPU_NAME  = tau_data["gpu_name"]
    print(f"Loaded tau data: τ={TAU}s  T_max={T_MAX}°C  GPU={GPU_NAME}")
except FileNotFoundError:
    print("WARNING: gpu_tau.json not found. Using GTX 1650 defaults.")
    TAU       = 28.0
    T_MAX     = 83.0
    AMBIENT   = 25.0
    POWER_CAP = 75.0
    GPU_NAME  = "GTX 1650 (default)"

# ── Config ────────────────────────────────────────────────────────────────────
GPU_INDEX  = 0
WARMUP_S   = 90    # seconds to let temperature stabilise before recording
RECORD_S   = 60    # seconds to record for averaging
POLL_S     = 1.0
COOL_DELTA = 1.5   # °C — temperature change threshold to consider GPU "cooled"
COOL_TARGET_OFFSET = 5.0  # cool to within this many degrees of idle before next run

OUTPUT_JSON = "workload_thermal_table.json"
OUTPUT_CSV  = "thermal_profiles_raw.csv"

# ── Init NVML ─────────────────────────────────────────────────────────────────
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(GPU_INDEX)
print(f"GPU: {pynvml.nvmlDeviceGetName(handle)}\n")


# ── Helper: read GPU ──────────────────────────────────────────────────────────
def read_gpu():
    temp  = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
    util  = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
    return {"temp": temp, "power": round(power, 1), "util": util,
            "ts": time.time()}


def wait_for_cool(target_temp=None):
    if target_temp is None:
        r0 = read_gpu()
        target_temp = max(r0["temp"] - 15, 50)  # cool by 15°C or stop at 50°C, whichever is higher

    print(f"  Cooling GPU (target ≤ {target_temp:.0f}°C)...", end="")
    while True:
        r = read_gpu()
        print(f"\r  Cooling GPU → {r['temp']}°C  (target ≤ {target_temp:.0f}°C)   ", end="")
        if r["temp"] <= target_temp:
            print(f"\r  Cooled to {r['temp']}°C ✓                                  ")
            return r["temp"]
        time.sleep(2)

# ── Workload definitions ──────────────────────────────────────────────────────
# Each is a callable that runs one iteration on cuda:GPU_INDEX
# Designed to stress the GPU at different compute intensities

device = torch.device(f"cuda:{GPU_INDEX}")

# Pre-allocate tensors once — avoids allocation overhead during measurement
_matmul_A_fp16  = torch.randn(4096, 4096, device=device, dtype=torch.float16)
_matmul_B_fp16  = torch.randn(4096, 4096, device=device, dtype=torch.float16)
_matmul_A_fp32  = torch.randn(2048, 2048, device=device, dtype=torch.float32)
_matmul_B_fp32  = torch.randn(2048, 2048, device=device, dtype=torch.float32)
_matmul_A_sm    = torch.randn(1024, 1024, device=device, dtype=torch.float32)
_matmul_B_sm    = torch.randn(1024, 1024, device=device, dtype=torch.float32)
_conv_input     = torch.randn(16, 3, 224, 224, device=device)
_conv_weight    = torch.randn(64, 3, 3, 3, device=device)
_attn_q         = torch.randn(4, 8, 256, 64, device=device)
_attn_k         = torch.randn(4, 8, 256, 64, device=device)
_attn_v         = torch.randn(4, 8, 256, 64, device=device)
_mlp_input      = torch.randn(128, 512, device=device)

_mlp_model = torch.nn.Sequential(
    torch.nn.Linear(512, 2048), torch.nn.ReLU(),
    torch.nn.Linear(2048, 2048), torch.nn.ReLU(),
    torch.nn.Linear(2048, 512),
).to(device)
_mlp_opt = torch.optim.Adam(_mlp_model.parameters(), lr=1e-4)


def wl_matmul_fp16():
    torch.matmul(_matmul_A_fp16, _matmul_B_fp16)

def wl_matmul_fp32():
    torch.matmul(_matmul_A_fp32, _matmul_B_fp32)

def wl_matmul_small():
    torch.matmul(_matmul_A_sm, _matmul_B_sm)

def wl_conv2d():
    F.conv2d(_conv_input, _conv_weight, padding=1)

def wl_attention():
    F.scaled_dot_product_attention(_attn_q, _attn_k, _attn_v)

def wl_mlp_train():
    _mlp_opt.zero_grad()
    out  = _mlp_model(_mlp_input)
    loss = out.mean()
    loss.backward()
    _mlp_opt.step()

def wl_idle():
    time.sleep(0.05)  # minimal CPU sleep — GPU stays idle


WORKLOADS = {
    "matmul_fp16_4096": wl_matmul_fp16,
    "matmul_fp32_2048": wl_matmul_fp32,
    "matmul_fp32_1024": wl_matmul_small,
    "conv2d_224":       wl_conv2d,
    "attention_256":    wl_attention,
    "mlp_train_512":    wl_mlp_train,
    "idle":             wl_idle,
}


# ── Profile each workload ─────────────────────────────────────────────────────
profile_table  = {}
raw_csv_rows   = []

total = len(WORKLOADS)
print("=" * 60)
print(f"Profiling {total} workloads")
print(f"  Warmup:  {WARMUP_S}s per workload")
print(f"  Record:  {RECORD_S}s per workload")
print(f"  Estimated total time: {total * (WARMUP_S + RECORD_S + 60) // 60} minutes")
print("=" * 60)

for idx, (name, fn) in enumerate(WORKLOADS.items(), 1):
    print(f"\n[{idx}/{total}] Profiling: {name}")
    print("-" * 40)

    # Cool down between runs (skip before first run if already cool)
    if idx > 1:
        wait_for_cool()

    # Start workload in background thread
    run_event  = threading.Event()
    run_event.set()

    def workload_loop(fn=fn, ev=run_event):
        while ev.is_set():
            fn()
            torch.cuda.synchronize(GPU_INDEX)

    wl_thread = threading.Thread(target=workload_loop, daemon=True)
    wl_thread.start()

    # Warm-up phase — run but don't record
    print(f"  Warming up for {WARMUP_S}s...", end="", flush=True)
    for s in range(WARMUP_S):
        r = read_gpu()
        print(f"\r  Warming up: {s+1:3d}/{WARMUP_S}s  "
              f"temp={r['temp']}°C  power={r['power']}W     ", end="")
        time.sleep(POLL_S)
    print()

    # Recording phase
    print(f"  Recording for {RECORD_S}s...")
    samples = []
    for s in range(RECORD_S):
        r = read_gpu()
        samples.append(r)
        raw_csv_rows.append({
            "workload": name,
            "tick":     s,
            **r,
        })
        print(f"\r  Recording: {s+1:3d}/{RECORD_S}s  "
              f"temp={r['temp']}°C  power={r['power']}W  util={r['util']}%  ", end="")
        time.sleep(POLL_S)
    print()

    # Stop workload
    run_event.clear()
    wl_thread.join(timeout=3)
    torch.cuda.synchronize(GPU_INDEX)

    # Compute profile statistics
    powers = np.array([s["power"] for s in samples])
    temps  = np.array([s["temp"]  for s in samples])

    mean_power = float(np.mean(powers))
    std_power  = float(np.std(powers))
    mean_temp  = float(np.mean(temps))

    # T_eq from Newton's law: T_eq = ambient + (power/cap) * (T_max - ambient)
    T_eq_est = AMBIENT + (mean_power / POWER_CAP) * (T_MAX - AMBIENT)

    profile_table[name] = {
        "mean_power_w":    round(mean_power, 1),
        "std_power_w":     round(std_power,  1),
        "mean_temp_c":     round(mean_temp,  1),
        "T_eq_estimated_c": round(T_eq_est,  1),
        "tau_s":           TAU,
        "n_samples":       len(samples),
    }

    print(f"  ✓ power = {mean_power:.1f}±{std_power:.1f}W  "
          f"mean_temp = {mean_temp:.1f}°C  T_eq ≈ {T_eq_est:.1f}°C")


# ── Save thermal table as JSON ────────────────────────────────────────────────
output = {
    "gpu_name":    GPU_NAME,
    "power_cap_w": POWER_CAP,
    "tau_s":       TAU,
    "T_max_c":     T_MAX,
    "ambient_c":   AMBIENT,
    "profiles":    profile_table,
}

with open(OUTPUT_JSON, "w") as f:
    json.dump(output, f, indent=2)

# Save raw CSV for Phase 3 training data
fieldnames = ["workload", "tick", "temp", "power", "util", "ts"]
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(raw_csv_rows)

# ── Print final table ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("THERMAL PROFILE TABLE")
print(f"  {'Workload':<24} {'Power W':>8} {'±':>4} {'MeanT':>7} {'T_eq':>7}")
print(f"  {'-'*24} {'-'*8} {'-'*4} {'-'*7} {'-'*7}")

for name, p in profile_table.items():
    print(f"  {name:<24} {p['mean_power_w']:>7.1f}W {p['std_power_w']:>4.1f}"
          f" {p['mean_temp_c']:>6.1f}°C {p['T_eq_estimated_c']:>6.1f}°C")

print("=" * 60)
print(f"\n✓ Thermal table saved to {OUTPUT_JSON}")
print(f"✓ Raw CSV saved to {OUTPUT_CSV}")
print(f"\nRun phase3_train_predictor.py next.")

pynvml.nvmlShutdown()
