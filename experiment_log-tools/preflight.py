#!/usr/bin/env python
"""Check the machine before the agent session starts; write ``out/environment.json``.

Run once, by a human, before handing the task over. A half-working GPU stack is
how attempt 1 ended up on CPU, so the critical assertion here is that
``torch.cuda.get_arch_list()`` contains the card's own compute capability: an
older wheel imports fine and reports ``cuda_available = True``, then fails or
silently falls back at the first kernel launch.

Usage:
    python experiment_log-tools/preflight.py [--allow-fail]
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _paths


def smoke_train(device, seconds=30):
    """Train a tiny model to prove kernels actually launch on ``device``.

    Args:
        device: "cuda" or "cpu".
        seconds: Upper bound on how long to keep going.

    Returns:
        A dict with ``ok``, ``steps``, ``seconds`` and any ``error``.
    """
    import torch

    try:
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256)
        ).to(device)
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
        data = torch.randn(512, 256, device=device)
        start = time.time()
        steps = 0
        while time.time() - start < seconds:
            optimiser.zero_grad(set_to_none=True)
            loss = ((model(data) - data) ** 2).mean()
            loss.backward()
            optimiser.step()
            steps += 1
            if steps >= 2000:
                break
        if device == "cuda":
            torch.cuda.synchronize()
        return {
            "ok": True,
            "steps": steps,
            "seconds": round(time.time() - start, 2),
            "final_loss": float(loss.detach().cpu()),
        }
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}


def main() -> int:
    """Run every preflight assertion and write the environment record.

    Returns:
        0 when every critical check passes, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-fail",
        action="store_true",
        help="Write environment.json and exit 0 even when a check fails.",
    )
    parser.add_argument("--smoke-seconds", type=float, default=30.0)
    args = parser.parse_args()

    problems = []
    notes = []
    env = {
        "generated_at": _paths.utcnow(),
        "git_head": _paths.git_head(),
        "git_branch": _paths.git_branch(),
        "repo_root": _paths.REPO_ROOT,
    }

    env["platform"] = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "is_wsl": "microsoft" in platform.release().lower(),
    }

    try:
        import torch

        capability = (
            list(torch.cuda.get_device_capability(0))
            if torch.cuda.is_available()
            else None
        )
        arch_list = list(torch.cuda.get_arch_list())
        env["torch"] = {
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "arch_list": arch_list,
            "device_count": torch.cuda.device_count(),
            "device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
            "capability": capability,
            "vram_total_mib": (
                round(torch.cuda.get_device_properties(0).total_memory / 2**20)
                if torch.cuda.is_available()
                else None
            ),
        }
        if not torch.cuda.is_available():
            problems.append("torch does not see a CUDA device")
        elif capability:
            needed = f"sm_{capability[0]}{capability[1]}"
            env["torch"]["required_arch"] = needed
            env["torch"]["arch_supported"] = needed in arch_list
            if needed not in arch_list:
                problems.append(
                    f"this wheel was not built for {needed} (arch_list {arch_list}); it will "
                    "import and report cuda_available=True, then fail or fall "
                    "back at the first kernel launch. Install a build that "
                    f"covers {needed}."
                )
    except Exception as exc:
        env["torch"] = {"import_error": repr(exc)}
        problems.append(f"torch could not be imported: {exc!r}")

    if env.get("torch", {}).get("cuda_available"):
        env["smoke_train_cuda"] = smoke_train("cuda", args.smoke_seconds)
        if not env["smoke_train_cuda"]["ok"]:
            problems.append(
                "a {:.0f} s smoke train on cuda failed: {}".format(
                    args.smoke_seconds, env["smoke_train_cuda"].get("error")
                )
            )

    nvidia_smi = shutil.which("nvidia-smi")
    env["nvidia_smi"] = {"path": nvidia_smi}
    if nvidia_smi:
        try:
            env["nvidia_smi"]["gpus"] = (
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,memory.total,driver_version,power.max_limit",
                        "--format=csv,noheader",
                    ],
                    stderr=subprocess.DEVNULL,
                )
                .decode()
                .strip()
                .splitlines()
            )
        except Exception as exc:
            problems.append(f"nvidia-smi is present but failed: {exc!r}")
    else:
        problems.append(
            "nvidia-smi not on PATH; GPU utilisation and energy cannot be sampled"
        )

    try:
        env["cpu"] = {
            "count": os.cpu_count(),
            "model": next(
                (
                    line.split(":", 1)[1].strip()
                    for line in open("/proc/cpuinfo")
                    if line.startswith("model name")
                ),
                "unknown",
            ),
        }
        mem = {
            parts[0].rstrip(":"): parts[1]
            for parts in (line.split() for line in open("/proc/meminfo"))
        }
        env["ram_gb"] = round(int(mem["MemTotal"]) / 1048576, 1)
    except Exception:
        env["cpu"] = {"count": os.cpu_count()}

    claude = shutil.which("claude")
    transcript_dir = os.path.expanduser(
        os.path.join(
            "~/.claude/projects", os.path.abspath(_paths.REPO_ROOT).replace("/", "-")
        )
    )
    env["claude_code"] = {
        "cli_path": claude,
        "transcript_dir": transcript_dir,
        "transcript_dir_exists": os.path.isdir(transcript_dir),
        "transcript_dir_writable": os.access(os.path.dirname(transcript_dir), os.W_OK),
    }
    if claude:
        try:
            env["claude_code"]["version"] = (
                subprocess.check_output(
                    [claude, "--version"], stderr=subprocess.DEVNULL, timeout=60
                )
                .decode()
                .strip()
            )
        except Exception:
            env["claude_code"]["version"] = "unknown"
    if not os.access(os.path.dirname(transcript_dir), os.W_OK):
        problems.append(
            f"the transcript directory {os.path.dirname(transcript_dir)} is not writable; token collection "
            "depends on it"
        )

    pricing_path = os.path.join(_paths.TOOLS_DIR, "pricing.json")
    env["pricing_json"] = {
        "path": pricing_path,
        "present": os.path.exists(pricing_path),
    }
    if os.path.exists(pricing_path):
        with open(pricing_path, "r", encoding="utf-8") as handle:
            pricing = json.load(handle)
        env["pricing_json"]["filled_in"] = bool(pricing.get("usd_per_mtok"))
        if not pricing.get("usd_per_mtok"):
            # Not a problem: token counts and the harness's own cost figure
            # come from the transcript regardless. The price table only enables
            # recomputing cost from the counts, which is optional.
            notes.append(
                "pricing.json has no rates, so cost will not be recomputed. "
                "Token counts are unaffected and the harness-reported cost "
                "still appears."
            )

    env["problems"] = problems
    env["notes"] = notes
    env["preflight_passed"] = not problems

    os.makedirs(_paths.OUT_DIR, exist_ok=True)
    with open(_paths.ENVIRONMENT_JSON, "w", encoding="utf-8") as handle:
        json.dump(env, handle, indent=1, default=str)

    print(f"preflight -> {_paths.ENVIRONMENT_JSON}")
    for key in ("platform", "torch", "nvidia_smi", "claude_code"):
        print(f"  {key}: {json.dumps(env.get(key), default=str)[:200]}")
    if notes:
        print("\nNotes:")
        for note in notes:
            print(f"  - {note}")
    if problems:
        print("\nPROBLEMS:")
        for problem in problems:
            print(f"  - {problem}")
        print("\nFix these before handing the task to the agent.")
    else:
        print("\nAll preflight checks passed.")
    return 0 if (not problems or args.allow_fail) else 1


if __name__ == "__main__":
    sys.exit(main())
