#!/usr/bin/env python3
"""
Module 03b — Safe, Non-Invasive Google Colab GPU Campaign Orchestrator
(`18-amorphous-superionic-glasses`).

HARD SAFETY INVARIANTS (NON-NEGOTIABLE):
  1. Uses an isolated state file (`tempfile.gettempdir()/glass12_colab_state.json`) and ONLY
     creates/manages sessions prefixed with `glass12_`.
  2. NEVER calls `colab stop --all` and NEVER touches, inspects, or terminates any
     pre-existing or user-owned Colab session.
  3. If Colab returns HTTP 412 (TooManyAssignments / capacity busy while another user
     session is active), waits politely (`--poll-sec`) without interfering until a GPU
     slot opens up.
  4. Runs remote GPU jobs detached inside `/content/glass12_run` and streams/syncs
     per-material JSON checkpoints + 300 K relaxed `.extxyz` structures back locally
     on every poll cycle, so a Colab disconnect loses zero GPU work.
  5. Always terminates ONLY its own `glass12_*` session in a `finally` block so zero
     compute units are wasted idle.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLAB_BIN = Path.home() / ".local" / "bin" / "colab"
ADC_PATH = Path.home() / ".config" / "colab-cli" / "adc.json"
STATE_FILE = Path(tempfile.gettempdir()) / "glass12_colab_state.json"
LOCAL_OUT = ROOT / "data" / "gpu_results"


def _colab_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GOOGLE_APPLICATION_CREDENTIALS"] = str(ADC_PATH)
    return env


def run_colab(args: list[str], timeout: int = 300, check: bool = False) -> subprocess.CompletedProcess:
    cmd = [
        str(COLAB_BIN),
        "--config", str(STATE_FILE),
        "--auth=adc",
        *args,
    ]
    return subprocess.run(cmd, env=_colab_env(), capture_output=True, text=True, timeout=timeout, check=check)


def pack_inputs(tar_path: Path) -> Path:
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(ROOT / "data" / "curated" / "colab_campaign_manifest.json", arcname="colab_campaign_manifest.json")
        tf.add(ROOT / "scripts" / "03_gpu_mlip_melt_quench_engine.py", arcname="03_gpu_mlip_melt_quench_engine.py")
        init_dir = ROOT / "data" / "structures" / "initial"
        for p in sorted(init_dir.glob("*.extxyz")):
            tf.add(p, arcname=f"initial/{p.name}")
        # Include any already-completed checkpoints for seamless resume
        if LOCAL_OUT.exists():
            for ck in sorted(LOCAL_OUT.glob("ckpt_*/*.json")):
                rel = ck.relative_to(LOCAL_OUT)
                tf.add(ck, arcname=f"out/{rel}")
    return tar_path


def _get_usage_status() -> tuple[int | None, str]:
    """Read-only `colab usage` check; returns (active_assignments, summary_line)."""
    u = run_colab(["usage"], timeout=60)
    lines = [line.strip() for line in u.stdout.splitlines() if line.strip()]
    active: int | None = None
    for ln in lines:
        if ln.lower().startswith("active assignments:"):
            try:
                active = int(ln.split(":", 1)[1].strip())
            except ValueError:
                active = None
    return active, " | ".join(lines)


def wait_and_allocate_gpu(
    session_name: str,
    gpu_prefs: list[str],
    poll_sec: int = 120,
    max_wait_min: int = 1440,
) -> str:
    """Politely wait until Colab grants a fresh session without touching any other session."""
    assert session_name.startswith("glass12_"), "Safety invariant: session name must start with glass12_"
    deadline = time.time() + max_wait_min * 60
    attempt = 0
    saw_412_while_busy = False
    while True:
        attempt += 1
        active, u_line = _get_usage_status()
        if saw_412_while_busy and active is not None and active >= 1:
            print(
                f"[orch] {time.strftime('%H:%M:%S')} | Read-only check: Active assignments={active} "
                f"(user session still running; waiting {poll_sec}s without touching it)... [{u_line}]",
                flush=True,
            )
        else:
            for gpu in gpu_prefs:
                print(f"[orch] {time.strftime('%H:%M:%S')} | Attempt {attempt}: requesting {gpu} for '{session_name}'...", flush=True)
                proc = run_colab(["new", "-s", session_name, "--gpu", gpu], timeout=180)
                if proc.returncode == 0:
                    print(f"[orch] Allocated '{session_name}' ({gpu})!", flush=True)
                    st = run_colab(["status", "-s", session_name], timeout=60)
                    print(st.stdout.strip(), flush=True)
                    return gpu
                err_lines = [l.strip() for l in proc.stderr.splitlines() if l.strip()]
                out_lines = [l.strip() for l in proc.stdout.splitlines() if l.strip()]
                reason = err_lines[-1] if err_lines else (out_lines[-1] if out_lines else "unknown")
                print(f"  -> {gpu} unavailable: {reason}", flush=True)
                combined = proc.stderr + proc.stdout
                if "412" in combined or "TooManyAssignments" in combined or "Allocation refused" in combined:
                    if active is not None and active >= 1:
                        saw_412_while_busy = True
                    break
            print(
                f"[orch] {time.strftime('%H:%M:%S')} | Waiting {poll_sec}s for a free GPU slot "
                f"(never touching your active sessions)... [{u_line}]",
                flush=True,
            )
        if time.time() >= deadline:
            raise TimeoutError(f"Could not allocate GPU ({gpu_prefs}) within {max_wait_min} min.")
        time.sleep(poll_sec)


def exec_py(session_name: str, code: str, timeout: int = 600) -> tuple[int, str, str]:
    proc = subprocess.run(
        [
            str(COLAB_BIN),
            "--config", str(STATE_FILE),
            "--auth=adc",
            "exec", "-s", session_name, "--timeout", str(timeout),
        ],
        input=code,
        env=_colab_env(),
        capture_output=True,
        text=True,
        timeout=timeout + 60,
    )
    return proc.returncode, proc.stdout, proc.stderr


def install_engine_deps(session_name: str, engine: str) -> None:
    if engine.startswith("orb_v3"):
        pkgs = ["ase", "orb-models"]
    elif engine.startswith("mace_"):
        pkgs = ["ase", "mace-torch", "cuequivariance", "cuequivariance-torch", "cuequivariance-ops-torch-cu12"]
    elif engine == "sevennet_ompa":
        pkgs = ["ase", "sevenn"]
    else:
        pkgs = ["ase"]

    print(f"[orch] Installing {pkgs} on '{session_name}'...", flush=True)
    # Use pip inside Python subprocess so non-zero exit codes propagate cleanly
    code = f"""
import subprocess, sys, torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-ONLY", flush=True)
assert torch.cuda.is_available(), "CUDA GPU not visible!"
pkgs = {pkgs!r}
try:
    subprocess.run(["uv", "pip", "install", "--system", "-q", *pkgs], check=True)
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
print("INSTALL_OK", flush=True)
"""
    rc, out, err = exec_py(session_name, code, timeout=600)
    print(out.strip(), flush=True)
    if rc != 0 or "INSTALL_OK" not in out:
        # Fallback for mace without optional cuequivariance if CUDA 13 mismatch
        if engine.startswith("mace_"):
            code_fb = """
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ase", "mace-torch"], check=True)
print("INSTALL_OK", flush=True)
"""
            rc, out, err = exec_py(session_name, code_fb, timeout=600)
            print(out.strip(), flush=True)
            if rc != 0 or "INSTALL_OK" not in out:
                raise RuntimeError(f"Install failed on {session_name}: {err}")
        else:
            raise RuntimeError(f"Install failed on {session_name}: {err}")


def sync_results_from_remote(session_name: str, remote_out_dir: str, local_tar: Path, local_dest: Path) -> int:
    """Tar completed checkpoints + eq300K structures on remote VM and download locally."""
    pack_code = f"""
import tarfile, pathlib
src = pathlib.Path({remote_out_dir!r})
dst = pathlib.Path("/content/glass12_sync.tar.gz")
files = [p for p in src.rglob("*") if p.is_file()]
with tarfile.open(dst, "w:gz") as tf:
    for f in files:
        tf.add(f, arcname=str(f.relative_to(src)))
print(f"SYNC_PACKED {{len(files)}} files", flush=True)
"""
    rc, out, err = exec_py(session_name, pack_code, timeout=180)
    if rc != 0 or "SYNC_PACKED" not in out:
        print(f"[orch] Warning: remote sync pack failed: {err}", flush=True)
        return 0

    dl = run_colab(["download", "-s", session_name, "/content/glass12_sync.tar.gz", str(local_tar)], timeout=180)
    if dl.returncode != 0 or not local_tar.exists():
        print(f"[orch] Warning: download failed: {dl.stderr}", flush=True)
        return 0

    local_dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(local_tar, "r:gz") as tf:
        tf.extractall(local_dest, filter="data")
        return len(tf.getmembers())


def launch_and_monitor(
    session_name: str,
    engine: str,
    mode: str,
    tracks: str,
    ids: str,
    seed_offset: int,
    sync_every_sec: int = 120,
) -> None:
    remote_work = "/content/glass12_work"
    remote_out = f"{remote_work}/out"

    # Upload inputs & unpack
    tar_in = Path(tempfile.gettempdir()) / "glass12_inputs.tar.gz"
    pack_inputs(tar_in)
    print(f"[orch] Uploading {tar_in.stat().st_size // 1024} KB inputs to '{session_name}'...", flush=True)
    up = run_colab(["upload", "-s", session_name, str(tar_in), "/content/glass12_inputs.tar.gz"], timeout=180)
    if up.returncode != 0:
        raise RuntimeError(f"Upload failed: {up.stderr}")

    unpack_code = f"""
import tarfile, pathlib
w = pathlib.Path({remote_work!r})
w.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/glass12_inputs.tar.gz", "r:gz") as tf:
    tf.extractall(w)
print("UNPACK_OK", len(list((w / "initial").glob("*.extxyz"))), flush=True)
"""
    rc, out, err = exec_py(session_name, unpack_code, timeout=120)
    print(out.strip(), flush=True)
    if rc != 0 or "UNPACK_OK" not in out:
        raise RuntimeError(f"Unpack failed: {err}")

    # Launch detached background worker on Colab VM so WebSocket timeouts never kill MD!
    cmd_args = [
        "python3", f"{remote_work}/03_gpu_mlip_melt_quench_engine.py",
        "--manifest", f"{remote_work}/colab_campaign_manifest.json",
        "--struct-dir", f"{remote_work}/initial",
        "--out-dir", remote_out,
        "--engine", engine,
        "--device", "cuda",
        "--mode", mode,
        "--seed-offset", str(seed_offset),
    ]
    if ids.strip():
        cmd_args += ["--ids", ids.strip()]
    else:
        cmd_args += ["--tracks", tracks]

    launch_code = f"""
import subprocess, pathlib
log_path = pathlib.Path("{remote_work}/worker.log")
pid_path = pathlib.Path("{remote_work}/worker.pid")
done_path = pathlib.Path("{remote_work}/worker.done")
done_path.unlink(missing_ok=True)
cmd = {cmd_args!r}
wrapped = " ".join(cmd) + f" > {{log_path}} 2>&1; echo $? > {{done_path}}"
p = subprocess.Popen(["bash", "-c", wrapped], start_new_session=True)
pid_path.write_text(str(p.pid))
print("LAUNCHED_PID", p.pid, flush=True)
"""
    rc, out, err = exec_py(session_name, launch_code, timeout=120)
    print(out.strip(), flush=True)
    if rc != 0 or "LAUNCHED_PID" not in out:
        raise RuntimeError(f"Failed to launch remote worker: {err}")

    # Poll loop with periodic incremental checkpoint sync!
    local_tar = Path(tempfile.gettempdir()) / f"{session_name}_sync.tar.gz"
    consecutive_failures = 0
    while True:
        time.sleep(sync_every_sec)
        poll_code = f"""
import pathlib
done = pathlib.Path("{remote_work}/worker.done")
log = pathlib.Path("{remote_work}/worker.log")
lines = log.read_text().splitlines()[-8:] if log.exists() else []
print("STATUS:", "DONE:" + done.read_text().strip() if done.exists() else "RUNNING", flush=True)
for l in lines:
    print("  |", l, flush=True)
"""
        rc, out, err = exec_py(session_name, poll_code, timeout=120)
        if rc != 0:
            consecutive_failures += 1
            print(f"[orch] Warning: remote poll failed ({consecutive_failures}/5): {err.strip()}", flush=True)
            if consecutive_failures >= 5:
                print("[orch] Aborting monitor after 5 consecutive remote failures; local checkpoints preserved.", flush=True)
                break
            continue
        consecutive_failures = 0
        print(f"[orch] Poll @ {time.strftime('%H:%M:%S')}:\n{out.strip()}", flush=True)
        n_synced = sync_results_from_remote(session_name, remote_out, local_tar, LOCAL_OUT)
        print(f"[orch] Incremental sync -> {n_synced} files saved locally in {LOCAL_OUT}", flush=True)
        if "STATUS: DONE:" in out:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe Non-Invasive Colab GPU Orchestrator for Investigation 18")
    parser.add_argument("--session", type=str, default="glass12_orb0", help="Must start with glass12_")
    parser.add_argument("--gpus", type=str, default="A100,L4,G4,T4", help="Comma-separated GPU preference order")
    parser.add_argument("--engine", type=str, default="orb_v3")
    parser.add_argument("--mode", type=str, default="screen", choices=["smoke", "screen", "deep"])
    parser.add_argument("--tracks", type=str, default="Track0_Calibration")
    parser.add_argument("--ids", type=str, default="")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--poll-sec", type=int, default=120)
    parser.add_argument("--sync-sec", type=int, default=120)
    parser.add_argument("--max-wait-min", type=int, default=1440)
    args = parser.parse_args()

    assert args.session.startswith("glass12_"), "Refusing session name not starting with glass12_"
    gpu_prefs = [g.strip() for g in args.gpus.split(",") if g.strip()]

    allocated = False
    try:
        wait_and_allocate_gpu(args.session, gpu_prefs, poll_sec=args.poll_sec, max_wait_min=args.max_wait_min)
        allocated = True
        install_engine_deps(args.session, args.engine)
        launch_and_monitor(
            args.session,
            engine=args.engine,
            mode=args.mode,
            tracks=args.tracks,
            ids=args.ids,
            seed_offset=args.seed_offset,
            sync_every_sec=args.sync_sec,
        )
    finally:
        if allocated:
            # STRICTLY stop ONLY our own glass12_* session, never --all!
            print(f"[orch] Stopping ONLY our session '{args.session}' (leaving all other user sessions untouched)...", flush=True)
            stop_res = run_colab(["stop", "-s", args.session], timeout=120)
            print(stop_res.stdout.strip(), stop_res.stderr.strip(), flush=True)
            # Auto-aggregate synced GPU checkpoints & update Figs 3-4!
            try:
                subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / "04_analyze_and_generate_figures.py")],
                    check=False,
                )
            except Exception as exc:
                print(f"[orch] Post-run figure refresh warning: {exc}", flush=True)


if __name__ == "__main__":
    main()
