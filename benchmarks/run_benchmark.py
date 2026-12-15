"""Official 15-Example (Fast-12 + Heavy-3) Rollout & Visual Audit Benchmark Suite.

Runs the 15 official NeDO examples (or `--suite fast12` / `--suite heavy3`), verifies
completion, finiteness, zero dropped contact pairs, and zero bad edges (>4x rest length),
compares runtime and `edge_p99` against the Official RTX 4090 Warm-JIT baseline, and
optionally renders the 4x4 Final-Frame Visual Audit Collage (`--render-audit`).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

FAST_12 = [
    "two-layers",
    "jump",
    "ballet",
    "sphere",
    "twist",
    "franka",
    "rumba",
    "squishy-ball",
    "teapot-random",
    "teapot-flat",
    "beam-mass-ratio",
    "beam-stiffness-ratio",
]
HEAVY_3 = ["basketball", "breakdancing", "kick"]
PALETTE = [
    "#dda849", "#277da8", "#a061a8", "#409c7d", "#da715e", "#758abd", "#bfad78",
    "#c58d68", "#639cad", "#b98095", "#8da36a", "#be8752", "#8c83a4", "#b5b0a0",
]


def _infer_supports_flag(repo: Path, flag: str) -> bool:
    txt = (repo / "infer.py").read_text()
    return flag in txt


def _render_audit_sheet(cases_dir: Path, report: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv

    def render_final_frame(folder: Path) -> np.ndarray:
        data = np.load(folder / "rollout.npz")
        plan = yaml.safe_load((folder / "plan.yaml").read_text()) or {}
        render = plan.get("render") or {}
        cloth, body = data["positions"], data["body_positions"]
        faces, body_faces = data["faces"], data["body_faces"]
        components = data["component_id"]
        last_idx = len(cloth) - 1
        direction = np.array(render.get("direction", [0.0, 0.0, 3.0]))
        width, height = render.get("resolution", [1080, 1080])
        plot = pv.Plotter(window_size=(width, height), off_screen=True)
        plot.set_background("#ffffff")
        framing = body if body.shape[1] else cloth
        surfaces = [(body, body_faces, "#b8bfc7")] if len(body_faces) else []
        face_components = data["face_component_id"] if "face_component_id" in data else components[faces[:, 0]]
        for comp in np.unique(face_components):
            surfaces.append((cloth, faces[face_components == comp], PALETTE[int(comp) % len(PALETTE)]))
        for verts, triangles, color in surfaces:
            ids, local = np.unique(triangles, return_inverse=True)
            cells = np.column_stack([np.full(len(triangles), 3), local.reshape(-1, 3)]).ravel()
            mesh = pv.PolyData(verts[last_idx, ids], cells)
            mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            actor = plot.add_mesh(mesh, color=color, smooth_shading=False, ambient=0.35, specular=0.1)
            actor.prop.interpolation = "phong"
        center = np.asarray(render["center"]) if "center" in render else (framing[last_idx].min(0) + framing[last_idx].max(0)) / 2
        plot.camera_position = [center + direction, center, (0, 1, 0)]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = render.get("parallel_scale", max(float(np.ptp(framing[0, :, 1])) * 0.65, 0.1))
        plot.enable_anti_aliasing("ssaa")
        plot.reset_camera_clipping_range()
        plot.render()
        img = np.ascontiguousarray(plot.screenshot(return_img=True)[:, :, :3])
        plot.close()
        return img

    fig, axes = plt.subplots(4, 4, figsize=(16.8, 17.2))
    for idx, c in enumerate(FAST_12):
        ax = axes[idx // 4, idx % 4]
        ax.axis("off")
        if c in report["cases"]:
            inf = report["cases"][c]
            ax.imshow(render_final_frame(cases_dir / c))
            ax.set_title(
                f"[Fast-{idx+1}] {c}\n{inf['sim_s']:.2f}s | p99={inf['edge_p99_final']:.4f} | bad={inf['bad_edges_final']}",
                fontsize=9.3, fontweight="bold", color="#0f172a",
            )
    for j, c in enumerate(HEAVY_3):
        ax = axes[3, j]
        ax.axis("off")
        if c in report["cases"]:
            inf = report["cases"][c]
            ax.imshow(render_final_frame(cases_dir / c))
            ax.set_title(
                f"[Heavy-{j+1}] {c}\n{inf['sim_s']:.2f}s | p99={inf['edge_p99_final']:.4f} | bad={inf['bad_edges_final']}",
                fontsize=9.3, fontweight="bold", color="#9a3412",
            )

    ax_sum = axes[3, 3]
    ax_sum.axis("off")
    lines = ["Final-Frame Benchmark Audit", "------------------------------"]
    for gkey, label in (("fast_12", "Fast-12"), ("heavy_3", "Heavy-3"), ("all_15", "All-15")):
        if gkey in report["groups"]:
            g = report["groups"][gkey]
            lines.extend([
                f"{label} ({g['passed']}/{g['num_cases']} PASS, {g['steps']:,} st):",
                f"  * Sim Time : {g['sim_s']:.2f}s (Ref {g['official_rtx4090_sim_s']:.2f}s)",
                f"  * Mean p99 : {g['mean_edge_p99_final']:.4f} (|Δ|={g['mean_abs_delta_p99']:.4f})",
                f"  * Bad (>4) : {g['bad_edges_final']} final / {g['bad_edges_peak']} peak",
                "",
            ])
    ax_sum.text(
        0.03, 0.95, "\n".join(lines).strip(), va="top", ha="left", fontsize=9.2, family="monospace",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2),
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[VisualAudit] Saved 4x4 final-frame audit sheet: {out_png}", flush=True)


def main() -> None:
    here = Path(__file__).resolve().parent
    repo_default = here.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=repo_default)
    parser.add_argument("--weights", type=Path, default=repo_default / "checkpoints" / "2026-12-05.pt")
    parser.add_argument("--baseline", type=Path, default=here / "golden" / "official_rtx4090_baseline.json")
    parser.add_argument("--suite", choices=["all15", "fast12", "heavy3"], default="all15")
    parser.add_argument("--cases", nargs="*", default=None, help="Optional explicit subset of scene names")
    parser.add_argument("--output", type=Path, default=repo_default / "outputs" / "benchmark")
    parser.add_argument("--device", type=str, default=None, help="Forwarded if infer.py supports --device")
    parser.add_argument("--backend", type=str, default=None, help="Forwarded if infer.py supports --backend")
    parser.add_argument("--max-delta-p99", type=float, default=0.12, help="Max allowed |Δedge_p99| vs official baseline")
    parser.add_argument("--render-audit", action="store_true", help="Render 4x4 final-frame visual audit PNG (requires pyvista & matplotlib)")
    args = parser.parse_args()

    repo = args.repo.resolve()
    baseline = json.loads(args.baseline.read_text())
    if args.cases:
        selected = list(args.cases)
    elif args.suite == "fast12":
        selected = list(FAST_12)
    elif args.suite == "heavy3":
        selected = list(HEAVY_3)
    else:
        selected = FAST_12 + HEAVY_3

    out_dir = args.output.resolve()
    cases_dir = out_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    extra_cli: list[str] = []
    if args.device and _infer_supports_flag(repo, "--device"):
        extra_cli.extend(["--device", args.device])
    if args.backend and _infer_supports_flag(repo, "--backend"):
        extra_cli.extend(["--backend", args.backend])

    cases_report: dict[str, dict] = {}
    csv_rows: list[dict] = []
    t_suite0 = time.perf_counter()

    for idx, case in enumerate(selected, 1):
        case_out = cases_dir / case
        if case_out.exists():
            shutil.rmtree(case_out)
        cfg_path = repo / "examples" / "configs" / f"{case}.yaml"
        cmd = [
            sys.executable,
            str(repo / "infer.py"),
            "--config", str(cfg_path),
            "--weights", str(args.weights.resolve()),
            "--output", str(case_out),
            *extra_cli,
        ]
        print(f"[Benchmark] ({idx:2d}/{len(selected)}) Running {case}...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True)
        cli_s = time.perf_counter() - t0
        (case_out / "stdout.log").write_text(proc.stdout)
        if proc.stderr:
            (case_out / "stderr.log").write_text(proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"{case} failed (rc={proc.returncode}):\n{proc.stderr[-1500:]}")

        res = json.loads((case_out / "result.json").read_text())
        rows = [json.loads(line) for line in (case_out / "metrics.jsonl").read_text().splitlines() if line.strip()]
        npz = np.load(case_out / "rollout.npz")
        all_finite = bool(np.isfinite(npz["positions"]).all())
        ref = baseline["cases"][case]
        n_edges = int(ref["edges"])

        last = rows[-1]
        sim_s = float(res["seconds"])
        steady_ms = ((rows[-1]["seconds"] - rows[0]["seconds"]) / max(rows[-1]["step"] - rows[0]["step"], 1) * 1000.0) if len(rows) >= 2 else (sim_s * 1000.0 / max(res["steps"], 1))
        p99_final = float(last["edge_p99"])
        bad_final = int(round(float(last["bad_edge_fraction"]) * n_edges))
        bad_peak = max(int(round(float(r["bad_edge_fraction"]) * n_edges)) for r in rows)
        vt_drop = sum(int(r.get("vt_dropped_last_query", 0)) for r in rows)
        ee_drop = sum(int(r.get("ee_dropped_last_query", 0)) for r in rows)
        dp99 = abs(p99_final - float(ref["edge_p99_final"]))

        ok = (
            res.get("status") == "complete"
            and int(res["steps"]) == int(res["total_steps"])
            and all_finite
            and (vt_drop + ee_drop == 0)
            and bad_final == 0
            and dp99 <= args.max_delta_p99
        )
        entry = {
            "case": case,
            "group": ref["group"],
            "steps": int(res["steps"]),
            "ok": ok,
            "official_rtx4090_sim_s": float(ref["warm_sim_s"]),
            "sim_s": round(sim_s, 3),
            "cli_s": round(cli_s, 3),
            "steady_ms_step": round(steady_ms, 3),
            "steps_per_s": round(int(res["steps"]) / max(sim_s, 1e-9), 2),
            "speedup_vs_rtx4090": round(float(ref["warm_sim_s"]) / max(sim_s, 1e-9), 3),
            "ratio_vs_rtx4090": round(sim_s / max(float(ref["warm_sim_s"]), 1e-9), 3),
            "official_edge_p99_final": float(ref["edge_p99_final"]),
            "edge_p99_final": round(p99_final, 4),
            "abs_delta_p99": round(dp99, 4),
            "bad_edges_final": bad_final,
            "bad_edges_peak": bad_peak,
            "vt_ee_dropped": vt_drop + ee_drop,
        }
        cases_report[case] = entry
        csv_rows.append(entry)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {case:20s} | sim={sim_s:7.2f}s (Ref {ref['warm_sim_s']:6.2f}s, "
            f"speedup={entry['speedup_vs_rtx4090']:.2f}x / ratio={entry['ratio_vs_rtx4090']:.2f}x) | "
            f"p99={p99_final:.4f} vs {ref['edge_p99_final']:.4f} (|Δ|={dp99:.4f}) | bad={bad_final}/{bad_peak}",
            flush=True,
        )

    def summarize(names: list[str]) -> dict:
        present = [c for c in names if c in cases_report]
        off_s = sum(cases_report[c]["official_rtx4090_sim_s"] for c in present)
        our_s = sum(cases_report[c]["sim_s"] for c in present)
        tot_steps = sum(cases_report[c]["steps"] for c in present)
        return {
            "num_cases": len(present),
            "passed": sum(1 for c in present if cases_report[c]["ok"]),
            "steps": tot_steps,
            "official_rtx4090_sim_s": round(off_s, 2),
            "sim_s": round(our_s, 2),
            "speedup_vs_rtx4090": round(off_s / max(our_s, 1e-9), 2),
            "ratio_vs_rtx4090": round(our_s / max(off_s, 1e-9), 2),
            "official_mean_edge_p99_final": round(sum(cases_report[c]["official_edge_p99_final"] for c in present) / len(present), 4),
            "mean_edge_p99_final": round(sum(cases_report[c]["edge_p99_final"] for c in present) / len(present), 4),
            "mean_abs_delta_p99": round(sum(cases_report[c]["abs_delta_p99"] for c in present) / len(present), 4),
            "bad_edges_final": sum(cases_report[c]["bad_edges_final"] for c in present),
            "bad_edges_peak": sum(cases_report[c]["bad_edges_peak"] for c in present),
        }

    groups = {}
    if any(c in cases_report for c in FAST_12):
        groups["fast_12"] = summarize(FAST_12)
    if any(c in cases_report for c in HEAVY_3):
        groups["heavy_3"] = summarize(HEAVY_3)
    groups["all_15" if len(cases_report) == 15 else "selected"] = summarize(selected)

    overall_ok = all(d["ok"] for d in cases_report.values())
    report = {
        "overall_ok": overall_ok,
        "passed": sum(1 for d in cases_report.values() if d["ok"]),
        "total": len(cases_report),
        "wall_seconds": round(time.perf_counter() - t_suite0, 2),
        "groups": groups,
        "cases": cases_report,
    }
    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out_dir / "benchmark_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print("\n=== GROUPED BENCHMARK SUMMARY ===", flush=True)
    for gk, gv in groups.items():
        print(
            f"  {gk:8s} ({gv['passed']}/{gv['num_cases']} PASS, {gv['steps']:,} steps): "
            f"Sim={gv['sim_s']:.2f}s vs Official RTX4090={gv['official_rtx4090_sim_s']:.2f}s "
            f"(speedup={gv['speedup_vs_rtx4090']:.2f}x / ratio={gv['ratio_vs_rtx4090']:.2f}x) | "
            f"Mean p99={gv['mean_edge_p99_final']:.4f} (|Δ|={gv['mean_abs_delta_p99']:.4f}) | "
            f"BadEdges={gv['bad_edges_final']}/{gv['bad_edges_peak']}",
            flush=True,
        )

    if args.render_audit:
        _render_audit_sheet(cases_dir, report, out_dir / "final_frame_12plus3_audit.png")

    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
