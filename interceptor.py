"""
interceptor.py
==============
PyTorch interceptor — wraps nn.Module.forward() and optimizer.step()
to automatically detect job transitions and maintain a live job queue.

Used by BOTH:
  - phase3_generate_training_data.py  (records transitions for training)
  - phase3_live_predictor.py          (populates queue at inference time)

How it works:
  - Patches torch.nn.Module.forward() globally
  - Groups calls by module identity + input shape signature
  - A "job" is defined as: same module + same input shape running continuously
  - A "transition" is when a new module/shape combo starts running
  - On each transition, fires a callback with (prev_job, next_job)

Usage:
    from interceptor import JobInterceptor

    interceptor = JobInterceptor(thermal_table_path="workload_thermal_table.json")
    interceptor.start()

    # Your normal training code here — nothing else changes
    model = nn.Linear(512, 10).cuda()
    for batch in dataloader:
        out = model(batch)
        ...

    interceptor.stop()
    transitions = interceptor.get_transitions()  # for training data
    queue        = interceptor.get_queue()        # for live prediction
"""

import torch
import torch.nn as nn
import threading
import time
import json
import collections
from dataclasses import dataclass, field
from typing import Optional, Callable, List, Dict

# ── Job descriptor ────────────────────────────────────────────────────────────

@dataclass
class Job:
    module_name:  str
    input_shape:  tuple
    start_time:   float
    end_time:     float = 0.0
    duration_s:   float = 0.0
    power_w:      float = 0.0   # filled from thermal table lookup
    T_eq:         float = 0.0   # equilibrium temp at this power
    call_count:   int   = 0


@dataclass
class Transition:
    """A single job-transition event — one training row."""
    prev_job_name:      str
    next_job_name:      str
    prev_job_power_w:   float
    next_job_power_w:   float
    next_job_duration_s: float
    T_eq_next:          float
    gpu_temp_at_start:  float   # filled by agent loop
    gpu_power_at_start: float
    physics_pred_peak:  float   # filled after measurement
    actual_peak_temp:   float   # filled after job completes — TRAINING TARGET
    did_throttle:       bool    # filled after job completes — TRAINING TARGET
    timestamp:          float   = field(default_factory=time.time)


# ── Interceptor ───────────────────────────────────────────────────────────────

class JobInterceptor:
    """
    Patches nn.Module.forward() globally to detect job transitions.

    Parameters
    ----------
    thermal_table_path : str
        Path to workload_thermal_table.json from Phase 2.
        Used to look up expected power_w for each job type.
    on_transition : callable, optional
        Called on every job transition with (prev_job, next_job).
        Signature: fn(prev: Job, next: Job) -> None
    min_calls_for_job : int
        Minimum consecutive forward() calls with the same signature
        before it's treated as a stable job (filters out one-off calls).
    gpu_reader : callable, optional
        fn() -> dict with keys 'temp_c', 'power_w'
        If None, interceptor won't auto-fill GPU state.
    """

    def __init__(
        self,
        thermal_table_path: str = "workload_thermal_table.json",
        on_transition: Optional[Callable] = None,
        min_calls_for_job: int = 5,
        gpu_reader: Optional[Callable] = None,
    ):
        self.thermal_table   = self._load_thermal_table(thermal_table_path)
        self.on_transition   = on_transition
        self.min_calls       = min_calls_for_job
        self.gpu_reader      = gpu_reader

        self._lock           = threading.Lock()
        self._active         = False
        self._original_forward = None

        # State tracking
        self._current_sig    = None   # (module_class_name, input_shape)
        self._current_count  = 0
        self._current_start  = 0.0
        self._current_job    = None

        # Output collections
        self._transitions: List[Transition] = []
        self._queue: collections.deque = collections.deque(maxlen=20)
        self._all_jobs: List[Job] = []

    # ── Thermal table ─────────────────────────────────────────────────────────

    def _load_thermal_table(self, path: str) -> dict:
        try:
            with open(path) as f:
                data = json.load(f)
            print(f"[Interceptor] Loaded thermal table: {len(data['profiles'])} profiles")
            return data
        except FileNotFoundError:
            print(f"[Interceptor] WARNING: {path} not found — using default power estimates")
            return {"profiles": {}, "power_cap_w": 75.0, "T_max_c": 83.0, "ambient_c": 25.0}

    def _lookup_power(self, job_name: str) -> float:
        """Look up expected power draw for a job name. Falls back to 80% of cap."""
        profiles  = self.thermal_table.get("profiles", {})
        power_cap = self.thermal_table.get("power_cap_w", 75.0)

        # Exact match
        if job_name in profiles:
            return profiles[job_name]["mean_power_w"]

        # Fuzzy match on keywords
        for key, profile in profiles.items():
            if any(word in job_name.lower() for word in key.lower().split("_")):
                return profile["mean_power_w"]

        # Conservative default: 80% of cap
        return round(power_cap * 0.80, 1)

    def _compute_T_eq(self, power_w: float) -> float:
        ambient   = self.thermal_table.get("ambient_c", 25.0)
        T_max     = self.thermal_table.get("T_max_c", 83.0)
        power_cap = self.thermal_table.get("power_cap_w", 75.0)
        return ambient + (power_w / power_cap) * (T_max - ambient)

    # ── Signature helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _get_input_shape(args) -> tuple:
        """Extract a hashable shape signature from forward() args."""
        shapes = []
        for a in args:
            if isinstance(a, torch.Tensor):
                shapes.append(tuple(a.shape))
            elif isinstance(a, (list, tuple)):
                for item in a:
                    if isinstance(item, torch.Tensor):
                        shapes.append(tuple(item.shape))
        return tuple(shapes) if shapes else ((),)

    @staticmethod
    def _module_name(module: nn.Module) -> str:
        """Produce a readable job name from a module."""
        cls  = type(module).__name__
        # Include key size attributes if available
        attrs = []
        for attr in ["in_features", "out_features", "hidden_size",
                     "num_features", "num_channels"]:
            val = getattr(module, attr, None)
            if val is not None:
                attrs.append(str(val))
        suffix = "_".join(attrs[:2]) if attrs else ""
        return f"{cls}_{suffix}" if suffix else cls

    # ── Explicit job notification API (replaces global patch) ────────────────
    #
    # Why explicit instead of patching nn.Module.__call__:
    #   - Global __call__ patching is unreliable on Windows/Python 3.10
    #     because __call__ is a C-level slot wrapper, not a Python method.
    #   - Explicit notifications are more accurate — the training script
    #     knows exactly when each job starts and ends.
    #   - On an HPC cluster this maps directly to squeue polling.

    def start(self):
        """Activate the interceptor."""
        self._active = True
        print("[Interceptor] Active — using explicit job notifications")

    def stop(self):
        """Deactivate and finalise any running job."""
        if not self._active:
            return
        self._active = False
        # Finalise last job if one is running
        with self._lock:
            if self._current_job:
                self._current_job.end_time   = time.time()
                self._current_job.duration_s = (
                    self._current_job.end_time - self._current_job.start_time
                )
                self._all_jobs.append(self._current_job)
        print(f"[Interceptor] Stopped — recorded {len(self._transitions)} transitions")

    def notify_job_start(self, job_name: str, duration_s: float = 60.0):
        """
        Call this immediately before starting a new job/workload.

        Parameters
        ----------
        job_name   : human-readable name matching workload_thermal_table keys
        duration_s : expected or actual duration of this job in seconds
        """
        if not self._active:
            return

        new_power = self._lookup_power(job_name)
        new_T_eq  = self._compute_T_eq(new_power)

        new_job = Job(
            module_name = job_name,
            input_shape = (),
            start_time  = time.time(),
            power_w     = new_power,
            T_eq        = new_T_eq,
            call_count  = 0,
        )

        with self._lock:
            prev_job = self._current_job

            if prev_job is not None:
                # Finalise previous job
                prev_job.end_time   = time.time()
                prev_job.duration_s = prev_job.end_time - prev_job.start_time
                self._all_jobs.append(prev_job)

                # Add next job to live queue
                self._queue.append({
                    "workload_type": job_name,
                    "power_w":       new_power,
                    "T_eq":          new_T_eq,
                    "duration_s":    duration_s,
                })

                # Fire transition callback
                if self.on_transition:
                    try:
                        self.on_transition(prev_job, new_job)
                    except Exception as e:
                        print(f"[Interceptor] Callback error: {e}")
            else:
                # First job — just register it, no transition yet
                self._queue.append({
                    "workload_type": job_name,
                    "power_w":       new_power,
                    "T_eq":          new_T_eq,
                    "duration_s":    duration_s,
                })

            self._current_job = new_job

        print(f"[Interceptor] Job started: {job_name}  "
              f"power={new_power}W  T_eq={new_T_eq:.1f}C")

    # ── Public API ────────────────────────────────────────────────────────────

    def get_queue(self) -> list:
        """Return the current live job queue (for inference)."""
        with self._lock:
            return list(self._queue)

    def peek_next_job(self) -> Optional[dict]:
        """Return the most recently queued job (the next one to run)."""
        with self._lock:
            return self._queue[-1] if self._queue else None

    def get_transitions(self) -> List[Transition]:
        """Return all recorded transitions (for training data generation)."""
        with self._lock:
            return list(self._transitions)

    def record_transition(self, t: Transition):
        """Manually add a completed transition with actual_peak_temp filled in."""
        with self._lock:
            self._transitions.append(t)

    def get_all_jobs(self) -> List[Job]:
        with self._lock:
            return list(self._all_jobs)

    def current_job_name(self) -> Optional[str]:
        with self._lock:
            return self._current_job.module_name if self._current_job else None
