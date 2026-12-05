import torch


DEVICE_LABELS = {"cuda": "NVIDIA GPU (CUDA)", "mps": "Apple GPU (MPS)", "cpu": "CPU"}
MIB = 1024**2


def device_options():
    return {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }


def resolve_device(requested="auto"):
    options = device_options()
    if requested == "auto":
        requested = next(key for key, available in options.items() if available)
    if requested not in options:
        raise ValueError("Device must be auto, cuda, mps, or cpu.")
    if not options[requested]:
        raise ValueError(f"{DEVICE_LABELS[requested]} is unavailable on this host.")
    return torch.device(requested)


def hardware_snapshot():
    options = device_options()
    snapshot = {
        "devices": [
            {"key": key, "label": DEVICE_LABELS[key], "available": available}
            for key, available in options.items()
        ],
        "automatic_device": next(
            key for key, available in options.items() if available
        ),
        "cpu": {},
        "mps": {},
        "nvidia": gpu_snapshot() if options["cuda"] else {"gpus": []},
    }
    try:
        import psutil

        memory = psutil.virtual_memory()
        snapshot["cpu"] = {
            "utilization_percent": psutil.cpu_percent(interval=0.1),
            "memory_used_mib": round((memory.total - memory.available) / MIB),
            "memory_total_mib": round(memory.total / MIB),
            "logical_cores": psutil.cpu_count(),
        }
    except (ImportError, OSError, NotImplementedError):
        pass

    if options["mps"]:
        for key, method in (
            ("tensor_memory_mib", "current_allocated_memory"),
            ("driver_memory_mib", "driver_allocated_memory"),
            ("recommended_memory_mib", "recommended_max_memory"),
        ):
            read_memory = getattr(torch.mps, method, None)
            if read_memory is not None:
                try:
                    snapshot["mps"][key] = round(read_memory() / MIB)
                except RuntimeError:
                    pass
    return snapshot


def gpu_snapshot():
    try:
        from pynvml import (
            nvmlInit,
            nvmlShutdown,
            nvmlDeviceGetCount,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetName,
            nvmlDeviceGetMemoryInfo,
            nvmlDeviceGetUtilizationRates,
        )
    except Exception as exc:
        return {
            "available": False,
            "provider": "NVML",
            "gpus": [],
            "message": f"NVIDIA telemetry unavailable: {exc.__class__.__name__}. CPU and Apple MPS devices do not expose NVML metrics.",
        }

    initialized = False
    try:
        nvmlInit()
        initialized = True
        devices = []
        for index in range(nvmlDeviceGetCount()):
            handle = nvmlDeviceGetHandleByIndex(index)
            name = nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            mem = nvmlDeviceGetMemoryInfo(handle)
            util = nvmlDeviceGetUtilizationRates(handle)
            mib = 1024**2
            devices.append(
                {
                    "index": index,
                    "name": name,
                    "utilization_percent": int(util.gpu),
                    "memory_utilization_percent": int(util.memory),
                    "memory_used_mb": round(mem.used / mib),
                    "memory_free_mb": round(mem.free / mib),
                    "memory_total_mb": round(mem.total / mib),
                }
            )
        return {
            "available": bool(devices),
            "provider": "NVML",
            "gpus": devices,
            "message": "Live NVIDIA GPU telemetry."
            if devices
            else "No NVIDIA GPUs detected.",
        }
    except Exception as exc:
        return {
            "available": False,
            "provider": "NVML",
            "gpus": [],
            "message": f"Could not read NVIDIA telemetry: {exc}",
        }
    finally:
        if initialized:
            try:
                nvmlShutdown()
            except Exception:
                pass
