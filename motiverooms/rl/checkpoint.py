"""Training continuation at completed GRPO group boundaries.

Frozen base weights are reconstructed from the same config; only trainable
parameters, optimizer and sampler state need to be saved.
"""
from dataclasses import asdict
import json
from pathlib import Path
import random


def save_checkpoint(path, backend, optimizer, config, next_step):
    import torch
    state = dict(
        format_version=1, config=asdict(config), next_step=next_step,
        parameters={name: parameter.detach().cpu().clone()
                    for name, parameter in backend.model.named_parameters() if parameter.requires_grad},
        optimizer=optimizer.state_dict(), python_rng=random.getstate(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def read_checkpoint(path, config):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    required = {"format_version", "config", "next_step", "parameters", "optimizer",
                "python_rng", "torch_rng", "cuda_rng"}
    if not isinstance(state, dict) or not required <= state.keys() or state["format_version"] != 1:
        raise ValueError("Not a supported training checkpoint; adapter-only saves cannot resume training")
    # JSON normalization makes YAML lists and dataclass tuples comparable.
    current = json.loads(json.dumps(asdict(config)))
    saved = json.loads(json.dumps(state["config"]))
    # Checkpoints predating the optional board used the disabled behavior.
    saved.setdefault("structured_puzzle_state", False)
    changed = [key for key in current if key not in {"steps", "output"} and current[key] != saved.get(key)]
    if changed:
        raise ValueError("Resume config differs from checkpoint: " + ", ".join(sorted(changed)))
    if type(state["next_step"]) is not int or not 0 < state["next_step"] < config.steps:
        raise ValueError("--steps must exceed the checkpoint's completed step count (it is a total target)")
    return state


def restore_checkpoint(state, backend, optimizer):
    import torch
    parameters = {name: parameter for name, parameter in backend.model.named_parameters()
                  if parameter.requires_grad}
    if parameters.keys() != state["parameters"].keys():
        raise ValueError("Checkpoint trainable parameter names do not match the model")
    if any(parameters[name].shape != value.shape for name, value in state["parameters"].items()):
        raise ValueError("Checkpoint trainable parameter shapes do not match the model")
    if len(state["cuda_rng"]) != torch.cuda.device_count():
        raise ValueError("Resume requires the same number of visible CUDA devices")
    with torch.no_grad():
        for name, value in state["parameters"].items():
            parameters[name].copy_(value)
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
