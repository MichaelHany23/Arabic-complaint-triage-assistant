"""Day 2 hardware, ML stack, Ollama, and free-tier API key readiness audit."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
from typing import Any


def check_module(name: str) -> str:
    spec = importlib.util.find_spec(name)
    if spec is None:
        return "missing"
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception as exc:
        return f"error: {exc}"


def main() -> None:
    report: dict[str, Any] = {
        "core_packages": {
            "numpy": check_module("numpy"),
            "pandas": check_module("pandas"),
            "scipy": check_module("scipy"),
            "sklearn": check_module("sklearn"),
            "streamlit": check_module("streamlit"),
            "httpx": check_module("httpx"),
        },
        "ml_gpu_packages": {
            "torch": check_module("torch"),
            "transformers": check_module("transformers"),
            "datasets": check_module("datasets"),
            "accelerate": check_module("accelerate"),
            "onnx": check_module("onnx"),
            "onnxruntime": check_module("onnxruntime"),
        },
        "cuda_gpu": {"available": False},
        "ollama": {"installed": bool(shutil.which("ollama")), "local_models": []},
        "api_keys_present": {
            "GEMINI_API_KEY": bool(os.environ.get("GEMINI_API_KEY")),
            "GROQ_API_KEY": bool(os.environ.get("GROQ_API_KEY")),
        },
    }

    if report["ml_gpu_packages"]["torch"] not in {"missing"} and not str(
        report["ml_gpu_packages"]["torch"]
    ).startswith("error"):
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        report["cuda_gpu"] = {
            "available": cuda_ok,
            "device_name": torch.cuda.get_device_name(0) if cuda_ok else None,
            "vram_gb": (
                round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
                if cuda_ok
                else None
            ),
        }

    ollama_bin = shutil.which("ollama")
    if ollama_bin:
        try:
            import httpx

            r = httpx.get("http://127.0.0.1:11434/api/tags", timeout=1.5)
            if r.status_code == 200:
                models = [m.get("name") for m in r.json().get("models", [])]
                report["ollama"]["server_running"] = True
                report["ollama"]["local_models"] = models
            else:
                report["ollama"]["server_running"] = False
        except Exception:
            report["ollama"]["server_running"] = False

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
