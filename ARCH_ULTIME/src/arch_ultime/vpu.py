from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class VPUPlan:
    mode: str
    max_active_keys: int
    parallel_paths: bool
    max_cpu_threads: int
    estimated_activation_bytes: int
    compute_backend: str = "cpu"


class VirtualProcessingUnit:
    """Software VPU scheduler for backend-aware ARCH execution.

    The VPU is a virtual execution controller: it dispatches tensor operations to
    the PyTorch backend selected by the model tensors (CPU/CUDA/MPS/XPU), chooses
    a memory-bounded key budget, and enables either the two-path or four-path
    attention schedule. It does not claim a dedicated physical accelerator.
    """
    def __init__(self, max_cpu_threads: int = 1, parallel_threshold: int = 512,
                 activation_budget_mb: int = 256, cpu_parallel_paths: bool = True):
        self.max_cpu_threads = max(1, int(max_cpu_threads))
        self.parallel_threshold = int(parallel_threshold)
        self.activation_budget_bytes = int(activation_budget_mb) * 1024 * 1024
        self.cpu_parallel_paths = bool(cpu_parallel_paths)
        self.last_plan: VPUPlan | None = None

    def _backend(self, device: torch.device | str) -> str:
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA backend is unavailable")
        if dev.type == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS device requested but MPS backend is unavailable")
        if dev.type == "xpu" and not (
            hasattr(torch, "xpu") and torch.xpu.is_available()
        ):
            raise RuntimeError("XPU device requested but XPU backend is unavailable")
        if dev.type not in {"cpu", "cuda", "mps", "xpu"}:
            raise ValueError(f"Unsupported VPU compute backend: {dev.type}")
        return dev.type

    def plan(self, batch: int, sequence: int, d_model: int, n_layers: int,
             device: torch.device | str, risk: torch.Tensor | None = None) -> VPUPlan:
        backend = self._backend(device)
        workload = int(batch * d_model * max(1, n_layers) * 8)
        estimated = int(batch * sequence * d_model * 4 * max(1, n_layers) * 6)
        budget = self.activation_budget_bytes

        if backend == "cuda":
            free_bytes, _total_bytes = torch.cuda.mem_get_info(torch.device(device))
            budget = min(budget, int(free_bytes * 0.70))
        elif backend == "mps":
            # MPS does not expose a portable free-memory query; retain the configured cap.
            budget = self.activation_budget_bytes

        if estimated >= budget:
            mode, parallel, max_keys = "memory_bounded", False, 4
        else:
            backend_parallel = backend in {"cuda", "mps", "xpu"} or self.cpu_parallel_paths
            parallel = workload >= self.parallel_threshold and backend_parallel
            if parallel:
                mode, max_keys = "parallel", 8
            else:
                mode, max_keys = "linear", 4

        if risk is not None and risk.numel():
            mean_risk = float(risk.detach().float().mean().cpu())
            max_keys = min(max(1, int(sequence)), max_keys + int(round(mean_risk * 2)))

        if backend == "cpu":
            self.apply_cpu_policy(device)
        plan = VPUPlan(
            mode=mode,
            max_active_keys=max_keys,
            parallel_paths=parallel,
            max_cpu_threads=self.max_cpu_threads,
            estimated_activation_bytes=estimated,
            compute_backend=backend,
        )
        self.last_plan = plan
        return plan

    def apply_cpu_policy(self, device: torch.device | str) -> int:
        dev = torch.device(device)
        if dev.type == "cpu":
            if torch.get_num_threads() != self.max_cpu_threads:
                torch.set_num_threads(self.max_cpu_threads)
            return torch.get_num_threads()
        return torch.get_num_threads()
