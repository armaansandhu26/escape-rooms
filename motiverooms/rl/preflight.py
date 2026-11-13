"""Inspect the training runtime without downloading weights or calling a provider."""

from importlib import import_module, metadata
import platform
import sys


def training_preflight(*, load_in_4bit: bool = False) -> dict:
    report = dict(python=sys.version, platform=platform.platform(), packages={}, gpus=[], errors=[])
    required = ["torch", "transformers", "peft", "accelerate"]
    if load_in_4bit:
        required.append("bitsandbytes")
    modules = {}
    for name in required:
        try:
            report["packages"][name] = metadata.version(name)
            modules[name] = import_module(name)
        except Exception as error:
            report["errors"].append(f"{name}: {error}")
    transformers = modules.get("transformers")
    if transformers is not None and not hasattr(transformers, "Qwen3_5ForCausalLM"):
        report["errors"].append("Transformers lacks Qwen 3.5 support; install the train extra")
    torch = modules.get("torch")
    if torch is not None:
        report["cuda_version"] = torch.version.cuda
        if not torch.cuda.is_available():
            report["errors"].append("CUDA is unavailable; use an NVIDIA host with a CUDA-enabled PyTorch build")
        else:
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                with torch.cuda.device(index):
                    bf16 = torch.cuda.is_bf16_supported()
                report["gpus"].append(dict(index=index, name=properties.name,
                                           memory_gib=round(properties.total_memory / 2**30, 2),
                                           bf16=bf16))
                if not bf16:
                    report["errors"].append(f"GPU {index} lacks BF16 support required by this backend")
    report["ok"] = not report["errors"]
    return report
