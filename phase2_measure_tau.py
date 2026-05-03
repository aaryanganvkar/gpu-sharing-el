"""
phase2_measure_tau.py
=====================
Measures your GPU's thermal time constant (tau) via a cold-start ramp experiment.

Run this FIRST — tau is needed by all subsequent scripts.

Steps:
  1. Waits for your GPU to cool to idle.
  2. Applies max load (FP16 matmul loop).
  3. Logs temperature every second for 2 minutes.
  4. Fits an exponential curve to extract tau.
  5. Saves results to gpu_tau.json.

Requirements:
  pip install torch pynvml scipy numpy
"""

import pynvml
import torch
import threading
import time
import json
import math
import numpy as np
from scipy.optimize import curve_fit

# ── Constants ────────────────────────────────────────────────────────────────
GPU_INDEX      = 0
COOL_THRESHOLD = 2.0    # °C — GPU is "idle" when temp changes less than this
RAMP_DURATION  = 120    # seconds to log during ramp-up
POLL_INTERVAL  = 1.0    # seconds between readings
OUTPUT_FILE    = "gpu_tau.json"

# ── Init NVML ─────────────────────────────────────────────────────────────────
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(GPU_INDEX)
gpu_name = pynvml.nvmlDeviceGetName(handle)
print(f"GPU detected: {gpu_name}")

try:
    power_cap = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000
except Exception:
    power_cap = 75.0  # GTX 1650 TDP fallback
print(f"Power cap: {power_cap:.1f}W\n")


# ── Helper: read current GPU state ───────────────────────────────────────────
def read_gpu():
    temp  = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
    util  = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
    clk   = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
    return {"temp": temp, "power": round(power, 1), "util": util,
            "clock": clk, "ts": time.time()}


# ── Step 1: Wait for GPU to cool to idle ─────────────────────────────────────
print("=" * 55)
print("STEP 1 — Waiting for GPU to reach idle temperature...")
print("(Ensure no other GPU workloads are running)")
print("=" * 55)

prev_temp = 9999
stable_count = 0

while True:
    r = read_gpu()
    delta = abs(r["temp"] - prev_temp)
    print(f"  Current: {r['temp']}°C  Δ={delta:.1f}°C  "
          f"power={r['power']}W  util={r['util']}%", end="\r")

    if delta < COOL_THRESHOLD:
        stable_count += 1
        if stable_count >= 5:  # stable for 5 consecutive seconds
            T_idle = r["temp"]
            print(f"\n\nIdle temperature reached: {T_idle}°C")
            break
    else:
        stable_count = 0

    prev_temp = r["temp"]
    time.sleep(POLL_INTERVAL)


# ── Step 2: Apply max load ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 2 — Applying maximum load (FP16 4096x4096 matmul)...")
print("=" * 55)

load_active = threading.Event()
load_active.set()


def load_worker():
    """Continuous FP16 matmul — maximizes GPU compute utilization."""
    device = torch.device(f"cuda:{GPU_INDEX}")
    # FP16 matmul is the most thermally stressful operation on consumer GPUs
    A = torch.randn(4096, 4096, device=device, dtype=torch.float16)
    B = torch.randn(4096, 4096, device=device, dtype=torch.float16)
    while load_active.is_set():
        torch.matmul(A, B)
        torch.cuda.synchronize(GPU_INDEX)


worker_thread = threading.Thread(target=load_worker, daemon=True)
worker_thread.start()
time.sleep(1.0)  # let load spin up before logging

print(f"Load started. Logging for {RAMP_DURATION} seconds...\n")
print(f"  {'t':>4}  {'Temp':>6}  {'Power':>7}  {'Util':>6}  {'Clock':>7}")
print(f"  {'-'*4}  {'-'*6}  {'-'*7}  {'-'*6}  {'-'*7}")


# ── Step 3: Log ramp-up data ──────────────────────────────────────────────
ramp_log = []

for tick in range(RAMP_DURATION):
    r = read_gpu()
    ramp_log.append(r)
    print(f"  {tick:>4}s  {r['temp']:>5}°C  {r['power']:>6.1f}W  "
          f"{r['util']:>5}%  {r['clock']:>6}MHz")
    time.sleep(POLL_INTERVAL)

# Stop load
load_active.clear()
worker_thread.join(timeout=5)
print("\nLoad stopped.")


# ── Step 4: Fit exponential curve to extract tau ──────────────────────────
print("\n" + "=" * 55)
print("STEP 3 — Fitting exponential curve...")
print("=" * 55)

temps = np.array([r["temp"] for r in ramp_log], dtype=float)
times = np.arange(len(temps), dtype=float)

T0   = temps[0]
T_eq = float(np.mean(temps[-15:]))  # last 15s average = steady state

print(f"  T_idle (start):    {T0:.1f}°C")
print(f"  T_eq (full load):  {T_eq:.1f}°C")
print(f"  Delta:             {T_eq - T0:.1f}°C")


def newton_cooling(t, tau):
    """T(t) = T_eq + (T0 - T_eq) * exp(-t / tau)"""
    return T_eq + (T0 - T_eq) * np.exp(-t / tau)


try:
    (tau_fit,), pcov = curve_fit(
        newton_cooling, times, temps,
        p0=[25.0],        # initial guess for tau
        bounds=(5, 120),  # tau physically between 5s and 120s
    )
    tau_std = float(np.sqrt(pcov[0, 0]))

    # Compute R² to judge fit quality
    residuals  = temps - newton_cooling(times, tau_fit)
    ss_res     = float(np.sum(residuals ** 2))
    ss_tot     = float(np.sum((temps - np.mean(temps)) ** 2))
    r_squared  = 1.0 - (ss_res / ss_tot)

    print(f"\n  ✓ Fitted tau:  {tau_fit:.2f}s  (±{tau_std:.2f}s)")
    print(f"  ✓ R² fit:      {r_squared:.4f}  (1.0 = perfect)")

    if r_squared < 0.90:
        print("  ⚠ R² is low — GPU may not have been truly idle at start.")
        print("    Try re-running after a longer cool-down period.")

except RuntimeError as e:
    print(f"  ✗ Curve fitting failed: {e}")
    # Fallback: estimate tau manually from 63% rule
    # At t=tau, T should be T0 + 0.63*(T_eq - T0)
    target = T0 + 0.63 * (T_eq - T0)
    idx    = np.argmin(np.abs(temps - target))
    tau_fit   = float(idx)
    r_squared = 0.0
    tau_std   = 0.0
    print(f"  Fallback tau estimate (63% rule): {tau_fit:.1f}s")


# ── Step 5: Save results ──────────────────────────────────────────────────
results = {
    "gpu_name":        gpu_name,
    "gpu_index":       GPU_INDEX,
    "power_cap_w":     power_cap,
    "tau_s":           round(float(tau_fit), 2),
    "tau_std_s":       round(tau_std, 2),
    "tau_r_squared":   round(r_squared, 4),
    "T_idle_c":        float(T0),
    "T_eq_full_load_c": round(T_eq, 1),
    "T_max_c":         83.0,   # GTX 1650 throttle threshold
    "ambient_c":       25.0,   # update this if your room is different
    "ramp_log":        ramp_log,
}

with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Results saved to {OUTPUT_FILE}")
print(f"\n{'='*55}")
print(f"SUMMARY")
print(f"  GPU:         {gpu_name}")
print(f"  tau (τ):     {tau_fit:.1f}s")
print(f"  T_idle:      {T0:.1f}°C")
print(f"  T_eq:        {T_eq:.1f}°C  (at full FP16 load)")
print(f"  Fit quality: {r_squared:.4f} R²")
print(f"{'='*55}")
print(f"\nRun phase2_build_thermal_table.py next.")

pynvml.nvmlShutdown()
