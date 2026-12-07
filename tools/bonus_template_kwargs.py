#!/usr/bin/env python3
"""Reproducible local bonus experiment: compare GGUF dev evaluation with vs without chat_template_kwargs.

Reuses the official LogiX tasks, prompts, ServerBackend, evaluate.run, and end-state checker,
reproducing steps/4_export.py's `--no-template-kwargs` mechanism (`prompts.chat_kwargs = lambda: {}`)
while keeping `--jinja` and the embedded GGUF chat template identical across both branches.

Example (both branches on all 60 tool dev tasks, k=3):
    python tools/bonus_template_kwargs.py ^
        --gguf out/bonus/n21-Q8_0.gguf ^
        --server .llama-bin/b12977-cuda124/llama-server.exe ^
        --gpu-layers 99 --ctx 16384 --slots 4 --port 8095
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labkit import data, evaluate, prompts as P  # noqa: E402
from labkit.generate import ServerBackend  # noqa: E402


def file_metadata(path: Path) -> dict:
    """Compute file size, SHA-256, and GGUF header magic/version."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        header = f.read(8)
        f.seek(0)
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
    magic = header[:4].decode("ascii", errors="replace")
    version = struct.unpack("<I", header[4:8])[0] if len(header) >= 8 else None
    return {
        "path": str(path),
        "name": path.name,
        "size_bytes": path.stat().st_size,
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "sha256": sha256.hexdigest(),
        "gguf_magic": magic,
        "gguf_version": version,
    }


def server_version(binary: Path) -> str:
    """Read llama-server --version output."""
    try:
        proc = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=15)
        lines = [ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
        return " | ".join(lines) if lines else f"exit={proc.returncode}"
    except Exception as e:
        return f"unknown ({e})"


class LocalServer:
    """Start llama-server bound strictly to 127.0.0.1, wait for /health, and clean up on exit."""

    def __init__(self, binary: Path, gguf: Path, port: int, ctx: int, slots: int,
                 gpu_layers: int, log_path: Path):
        self.log_path = log_path
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = [
            str(binary),
            "-m", str(gguf),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--jinja",
            "-c", str(ctx),
            "-np", str(slots),
            "-ngl", str(gpu_layers),
            "--log-disable",
        ]

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL, stderr=self.log)
        for _ in range(240):
            if self.proc.poll() is not None:
                tail = self.log_path.read_bytes().decode(errors="replace")[-1200:]
                raise RuntimeError(f"llama-server exited ({self.proc.returncode}): {tail}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        return self
            except OSError:
                pass
            time.sleep(0.5)
        raise RuntimeError("llama-server did not become healthy within 120s")

    def __exit__(self, *args):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        finally:
            self.log.close()


class HttpTelemetry:
    """Passively observe /v1/chat/completions requests and raw responses without modifying them."""

    def __init__(self, target_url: str):
        self.target = target_url.rstrip("/") + "/v1/chat/completions"
        self.calls = 0
        self.errors: list[str] = []
        self.kwargs_seen: list[dict] = []
        self.max_tokens_seen: set[int] = set()
        self.temperatures_seen: set[float] = set()
        self.tools_counts_seen: set[int] = set()
        self.finish_reasons: dict[str, int] = {}
        self.prompt_tokens: list[int] = []
        self.completion_tokens: list[int] = []
        self.think_tag_count = 0
        self.reasoning_field_count = 0
        self.empty_content_no_tool_count = 0
        self.sample_raw: list[dict] = []
        self._orig_urlopen = urllib.request.urlopen

    def __enter__(self):
        orig = self._orig_urlopen
        telemetry = self

        class _RespProxy:
            def __init__(self, raw_bytes: bytes, status: int):
                self._raw = raw_bytes
                self.status = status

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def wrapped_urlopen(req, *args, **kwargs):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url == telemetry.target and getattr(req, "data", None):
                body = json.loads(req.data.decode("utf-8"))
                telemetry.calls += 1
                kw = body.get("chat_template_kwargs")
                if kw not in telemetry.kwargs_seen:
                    telemetry.kwargs_seen.append(kw)
                if "max_tokens" in body:
                    telemetry.max_tokens_seen.add(body["max_tokens"])
                if "temperature" in body:
                    telemetry.temperatures_seen.add(body["temperature"])
                telemetry.tools_counts_seen.add(len(body.get("tools") or []))
                try:
                    with orig(req, *args, **kwargs) as resp:
                        raw = resp.read()
                        status = getattr(resp, "status", 200)
                except Exception as exc:
                    telemetry.errors.append(repr(exc))
                    raise
                parsed = json.loads(raw.decode("utf-8"))
                choice = parsed["choices"][0]
                fr = str(choice.get("finish_reason"))
                telemetry.finish_reasons[fr] = telemetry.finish_reasons.get(fr, 0) + 1
                msg = choice.get("message", {})
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                if "<think>" in content or "</think>" in content:
                    telemetry.think_tag_count += 1
                if reasoning:
                    telemetry.reasoning_field_count += 1
                if not content.strip() and not msg.get("tool_calls"):
                    telemetry.empty_content_no_tool_count += 1
                usage = parsed.get("usage", {})
                if "prompt_tokens" in usage:
                    telemetry.prompt_tokens.append(int(usage["prompt_tokens"]))
                if "completion_tokens" in usage:
                    telemetry.completion_tokens.append(int(usage["completion_tokens"]))
                if len(telemetry.sample_raw) < 3 or (fr == "length" and len(telemetry.sample_raw) < 8):
                    telemetry.sample_raw.append({
                        "call_idx": telemetry.calls,
                        "finish_reason": fr,
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "has_tool_calls": bool(msg.get("tool_calls")),
                        "has_reasoning_content": bool(reasoning),
                        "content_preview": content[:200],
                        "reasoning_preview": reasoning[:200] if reasoning else "",
                    })
                return _RespProxy(raw, status)
            return orig(req, *args, **kwargs)

        urllib.request.urlopen = wrapped_urlopen
        return self

    def __exit__(self, *args):
        urllib.request.urlopen = self._orig_urlopen

    def summary(self) -> dict:
        ct = self.completion_tokens
        pt = self.prompt_tokens
        return {
            "http_calls": self.calls,
            "http_errors": len(self.errors),
            "http_error_samples": self.errors[:5],
            "chat_template_kwargs_payloads_seen": self.kwargs_seen,
            "max_tokens_payloads_seen": sorted(self.max_tokens_seen),
            "temperatures_payloads_seen": sorted(self.temperatures_seen),
            "tools_counts_seen": sorted(self.tools_counts_seen),
            "finish_reasons": self.finish_reasons,
            "prompt_tokens_max": max(pt) if pt else 0,
            "prompt_tokens_mean": round(statistics.mean(pt), 1) if pt else 0,
            "completion_tokens_min": min(ct) if ct else 0,
            "completion_tokens_median": round(statistics.median(ct), 1) if ct else 0,
            "completion_tokens_max": max(ct) if ct else 0,
            "completion_tokens_hit_160": sum(1 for x in ct if x >= 160),
            "think_tag_responses": self.think_tag_count,
            "reasoning_content_responses": self.reasoning_field_count,
            "empty_content_no_tool_responses": self.empty_content_no_tool_count,
            "sample_raw_responses": self.sample_raw,
        }


def recompute_metrics(res: dict) -> dict:
    """Independently recompute pass^1, pass^k, tokens/solved, and trial counts from trials."""
    trials = res["trials"]
    k = res["k"]
    by_task: dict[str, list[bool]] = {}
    for tr in trials:
        by_task.setdefault(tr["task_id"], []).append(bool(tr["ok"]))
    n_tasks = len(by_task)
    n_trials = len(trials)
    solved = sum(1 for tr in trials if tr["ok"])
    tot_tokens = sum(tr["prompt_tokens"] + tr["completion_tokens"] for tr in trials)
    all_k_pass = sum(1 for vals in by_task.values() if len(vals) == k and all(vals))
    return {
        "n_tasks": n_tasks,
        "n_trials": n_trials,
        "solved_trials": solved,
        "all_k_pass_tasks": all_k_pass,
        "pass1": round(solved / n_trials, 4) if n_trials else 0.0,
        "pass_k": round(all_k_pass / n_tasks, 4) if n_tasks else 0.0,
        "tokens_per_solved": round(tot_tokens / solved) if solved else None,
        "format": res["format"],
    }


def run_branch(branch_name: str, use_template_kwargs: bool, gguf: Path, server_bin: Path,
               dev_tasks: list[dict], out_dir: Path, log_dir: Path, port: int, ctx: int,
               slots: int, gpu_layers: int, k: int, temperature: float, batch_size: int) -> dict:
    orig_chat_kwargs = P.chat_kwargs
    if use_template_kwargs:
        P.chat_kwargs = orig_chat_kwargs
    else:
        P.chat_kwargs = lambda: {}

    log_path = log_dir / f"llama-server-{branch_name}.log"
    try:
        with LocalServer(server_bin, gguf, port=port, ctx=ctx, slots=slots,
                         gpu_layers=gpu_layers, log_path=log_path) as srv:
            with HttpTelemetry(srv.url) as tele:
                be = ServerBackend(srv.url, label=f"{gguf.name} ({branch_name})")
                res = evaluate.run(
                    be,
                    dev_tasks,
                    "tool",
                    mode="zero",
                    k=k,
                    temperature=temperature,
                    batch_size=batch_size,
                    label="live",
                )
    finally:
        P.chat_kwargs = orig_chat_kwargs

    tele_sum = tele.summary()
    recomp = recompute_metrics(res)
    assert recomp["pass1"] == res["pass1"] and recomp["pass_k"] == res["pass_k"], (
        f"Recomputed metrics mismatch: {recomp} vs {res['pass1']}, {res['pass_k']}"
    )
    assert recomp["tokens_per_solved"] == res["tokens_per_solved"], (
        f"Recomputed tokens_per_solved mismatch: {recomp['tokens_per_solved']} vs {res['tokens_per_solved']}"
    )

    res["name"] = branch_name
    res["experiment"] = "bonus_template_kwargs"
    res["template_kwargs_sent_setting"] = use_template_kwargs
    res["chat_template_kwargs_payload"] = tele_sum["chat_template_kwargs_payloads_seen"]
    res["telemetry"] = tele_sum
    res["recomputed"] = recomp
    res["server_config"] = {
        "jinja": True,
        "host": "127.0.0.1",
        "port": port,
        "ctx": ctx,
        "slots": slots,
        "ctx_per_slot": ctx // slots,
        "gpu_layers": gpu_layers,
        "server_log": str(log_path.relative_to(ROOT)),
    }

    out_path = out_dir / f"{branch_name}.json"
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Path to local exported GGUF file (e.g. out/bonus/n21-Q8_0.gguf)")
    ap.add_argument("--server", required=True, help="Path to llama-server binary")
    ap.add_argument("--out-dir", default="results/bonus_template_kwargs", help="Directory for bonus JSON outputs")
    ap.add_argument("--log-dir", default="out/bonus/logs", help="Directory for llama-server logs (outside results/)")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--gpu-layers", type=int, default=99)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, help="Limit dev tasks (for smoke testing only)")
    ap.add_argument("--no-template-kwargs", action="store_true",
                    help="When --single-branch is used, disable template kwargs ({}); otherwise runs both branches")
    ap.add_argument("--single-branch", action="store_true",
                    help="Run only one branch (controlled by --no-template-kwargs) instead of both")
    ap.add_argument("--source-note", default="Google Drive folder from submission/REPORT.md",
                    help="Recorded source of the GGUF file")
    a = ap.parse_args()

    gguf = Path(a.gguf)
    if not gguf.is_absolute():
        gguf = (ROOT / gguf).resolve()
    srv_bin = Path(a.server)
    if not srv_bin.is_absolute():
        srv_bin = (ROOT / srv_bin).resolve()
    if not gguf.exists():
        raise SystemExit(f"GGUF not found: {gguf}")
    if not srv_bin.exists():
        raise SystemExit(f"llama-server binary not found: {srv_bin}")

    out_dir = (ROOT / a.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = (ROOT / a.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    dev = [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == "tool"]
    if a.limit:
        dev = dev[: a.limit]

    meta = file_metadata(gguf)
    srv_ver = server_version(srv_bin)
    print(f"GGUF: {meta['name']} ({meta['size_mb']} MB, sha256={meta['sha256'][:16]}...)")
    print(f"Server: {srv_bin.name} ({srv_ver})")
    print(f"Tasks: {len(dev)} tool dev tasks, k={a.k}, ctx={a.ctx}, slots={a.slots} ({a.ctx // a.slots}/slot), ngl={a.gpu_layers}")

    if a.single_branch:
        branches = [("no_template_kwargs" if a.no_template_kwargs else "with_template_kwargs", not a.no_template_kwargs)]
    else:
        branches = [("with_template_kwargs", True), ("no_template_kwargs", False)]

    results = {}
    for bname, use_kw in branches:
        print(f"\n=== Running branch: {bname} (use_template_kwargs={use_kw}) ===")
        results[bname] = run_branch(
            bname, use_kw, gguf, srv_bin, dev, out_dir, log_dir,
            a.port, a.ctx, a.slots, a.gpu_layers, a.k, a.temperature, a.batch,
        )

    if len(results) == 2:
        w = results["with_template_kwargs"]
        n = results["no_template_kwargs"]
        assert w["task_ids"] == n["task_ids"], "Both branches must evaluate identical task_ids!"
        summary = {
            "experiment": "bonus_template_kwargs",
            "reproduce_command": (
                f"python tools/bonus_template_kwargs.py --gguf {os.path.relpath(gguf, ROOT)} "
                f"--server {os.path.relpath(srv_bin, ROOT)} --gpu-layers {a.gpu_layers} "
                f"--ctx {a.ctx} --slots {a.slots} --port {a.port} --k {a.k}"
                + (f" --limit {a.limit}" if a.limit else "")
            ),
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "llama_server_binary": srv_bin.name,
                "llama_server_version": srv_ver,
                "gpu_layers": a.gpu_layers,
                "ctx": a.ctx,
                "slots": a.slots,
                "ctx_per_slot": a.ctx // a.slots,
                "jinja_enabled": True,
            },
            "model": {
                **meta,
                "source": a.source_note,
            },
            "eval_settings": {
                "contract": "tool",
                "mode": "zero",
                "n_tasks": len(dev),
                "k": a.k,
                "trials_per_branch": len(dev) * a.k,
                "temperature": a.temperature,
                "batch_size": a.batch,
                "max_tokens": 160,
                "label": "live",
                "task_ids_identical": w["task_ids"] == n["task_ids"],
            },
            "branches": {
                k_name: {
                    "chat_template_kwargs_payload": r["chat_template_kwargs_payload"],
                    "pass1": r["pass1"],
                    "pass_k": r["pass_k"],
                    "format": r["format"],
                    "tokens_per_solved": r["tokens_per_solved"],
                    "prompt_tokens_per_call": r["prompt_tokens_per_call"],
                    "wall_s": r["wall_s"],
                    "failures": r["failures"],
                    "telemetry": r["telemetry"],
                    "recomputed": r["recomputed"],
                }
                for k_name, r in results.items()
            },
            "delta_no_kwargs_minus_with_kwargs": {
                "pass1": round(n["pass1"] - w["pass1"], 4),
                "pass_k": round(n["pass_k"] - w["pass_k"], 4),
                "format": round(n["format"] - w["format"], 4),
                "tokens_per_solved": (
                    (n["tokens_per_solved"] - w["tokens_per_solved"])
                    if (n["tokens_per_solved"] is not None and w["tokens_per_solved"] is not None)
                    else None
                ),
            },
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print("\n=== BONUS SUMMARY ===")
        print(json.dumps({
            "eval_settings": summary["eval_settings"],
            "with_template_kwargs": {
                "kwargs": summary["branches"]["with_template_kwargs"]["chat_template_kwargs_payload"],
                "pass1": w["pass1"], "pass_k": w["pass_k"], "format": w["format"],
                "tokens_per_solved": w["tokens_per_solved"], "wall_s": w["wall_s"],
            },
            "no_template_kwargs": {
                "kwargs": summary["branches"]["no_template_kwargs"]["chat_template_kwargs_payload"],
                "pass1": n["pass1"], "pass_k": n["pass_k"], "format": n["format"],
                "tokens_per_solved": n["tokens_per_solved"], "wall_s": n["wall_s"],
            },
            "delta": summary["delta_no_kwargs_minus_with_kwargs"],
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
