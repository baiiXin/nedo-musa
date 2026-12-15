"""Zero-dataset 4-submodule exact parity benchmark for NeDO-MUSA (MUSA & CUDA compatible)
against the frozen Official NeDO Golden baseline (official_submodules_golden.npz):
1. Collision Detection (Detector VT/EE, SurfaceDetector, 2-component BodyContactQuery)
2. Physical Energy & Analytical Gradients (10 cloth/contact/friction/stitch/attachment terms + TetEnergy + cross_contact)
3. Pretrained Weights (checkpoints/2026-12-05.pt) Network Forward Output (FP32 LearnedOptimizer + MusaFusedOptimizer/FusedOptimizer)
4. DAT Truncation on Identical Penetrating Inputs (DAT.project & BodyDAT.project + 0-intersection invariant)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
import torch


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.linalg.norm((a - b).astype(np.float64))
    ref = max(np.linalg.norm(b.astype(np.float64)), 1e-12)
    return float(diff / ref)


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = max(np.linalg.norm(af) * np.linalg.norm(bf), 1e-18)
    return float(np.dot(af, bf) / denom)


def _tri_aabb_bsphere(verts: np.ndarray, faces: np.ndarray):
    tris = verts[faces]
    mn, mx = tris.min(axis=1), tris.max(axis=1)
    ctr = 0.5 * (mn + mx)
    return tris, mn, mx, ctr, np.linalg.norm(mx - ctr, axis=1)


def _exact_seg_tri(p0: np.ndarray, p1: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    d, e1, e2 = p1 - p0, v1 - v0, v2 - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    mask = np.abs(a) > 1e-12
    if not mask.any():
        return mask
    f = np.zeros_like(a)
    f[mask] = 1.0 / a[mask]
    s = p0 - v0
    u = f * np.einsum("ij,ij->i", s, h)
    mask &= (u > eps) & (u < 1.0 - eps)
    if not mask.any():
        return mask
    q = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", d, q)
    mask &= (v > eps) & (u + v < 1.0 - eps)
    if not mask.any():
        return mask
    t = f * np.einsum("ij,ij->i", e2, q)
    mask &= (t > eps) & (t < 1.0 - eps)
    return mask


def _narrow_tri_tri_hits(ta: np.ndarray, tb: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    if len(ia) == 0:
        return np.zeros(0, dtype=bool)
    A, B = ta[ia], tb[ib]
    hit = np.zeros(len(ia), dtype=bool)
    for e0, e1 in ((0, 1), (1, 2), (2, 0)):
        rem = ~hit
        if rem.any():
            hit[rem] |= _exact_seg_tri(A[rem, e0], A[rem, e1], B[rem, 0], B[rem, 1], B[rem, 2])
    for e0, e1 in ((0, 1), (1, 2), (2, 0)):
        rem = ~hit
        if rem.any():
            hit[rem] |= _exact_seg_tri(B[rem, e0], B[rem, e1], A[rem, 0], A[rem, 1], A[rem, 2])
    return hit


def count_self_intersections(verts: np.ndarray, faces: np.ndarray) -> tuple[int, int]:
    if len(faces) == 0:
        return 0, 0
    ta, mna, mxa, ca, ra = _tri_aabb_bsphere(verts.astype(np.float64), faces)
    pairs = cKDTree(ca).query_pairs(r=2.0 * float(ra.max()) + 1e-6, output_type="ndarray")
    if len(pairs) == 0:
        return 0, 0
    ia, ib = pairs[:, 0], pairs[:, 1]
    ov = np.all((mxa[ia] >= mna[ib]) & (mxa[ib] >= mna[ia]), axis=1)
    ia, ib = ia[ov], ib[ov]
    if len(ia) == 0:
        return 0, 0
    fa_p, fb_p = faces[ia], faces[ib]
    shared = (fa_p[:, 0:1] == fb_p).any(axis=1) | (fa_p[:, 1:2] == fb_p).any(axis=1) | (fa_p[:, 2:3] == fb_p).any(axis=1)
    ia, ib = ia[~shared], ib[~shared]
    cnt = int(_narrow_tri_tri_hits(ta, ta, ia, ib).sum()) if len(ia) else 0
    return cnt, cnt


def count_cloth_body_intersections(cloth_verts: np.ndarray, cloth_faces: np.ndarray, body_verts: np.ndarray, body_faces: np.ndarray) -> int:
    if len(cloth_faces) == 0 or len(body_faces) == 0:
        return 0
    ta, mna, mxa, ca, ra = _tri_aabb_bsphere(cloth_verts.astype(np.float64), cloth_faces)
    tb, mnb, mxb, cb, rb = _tri_aabb_bsphere(body_verts.astype(np.float64), body_faces)
    small_idx = np.nonzero(rb <= 0.08)[0]
    large_idx = np.nonzero(rb > 0.08)[0]
    ia_parts, ib_parts = [], []
    if len(small_idx) > 0:
        lists = cKDTree(ca).query_ball_tree(cKDTree(cb[small_idx]), r=float(ra.max() + rb[small_idx].max()) + 1e-6)
        counts = [len(x) for x in lists]
        tot = sum(counts)
        if tot > 0:
            ia_s = np.repeat(np.arange(len(cloth_faces), dtype=np.int32), counts)
            ib_s = small_idx[np.fromiter((j for sub in lists for j in sub), dtype=np.int32, count=tot)].astype(np.int32)
            ov = np.all((mxa[ia_s] >= mnb[ib_s]) & (mxb[ib_s] >= mna[ia_s]), axis=1)
            if ov.any():
                ia_parts.append(ia_s[ov])
                ib_parts.append(ib_s[ov])
    for start in range(0, len(large_idx), 256):
        l_sub = large_idx[start : start + 256]
        r_idx, c_idx = np.nonzero(np.all((mxa[:, None, :] >= mnb[None, l_sub, :]) & (mxb[None, l_sub, :] >= mna[:, None, :]), axis=2))
        if len(r_idx) > 0:
            ia_parts.append(r_idx.astype(np.int32))
            ib_parts.append(l_sub[c_idx].astype(np.int32))
    if not ia_parts:
        return 0
    return int(_narrow_tri_tri_hits(ta, tb, np.concatenate(ia_parts), np.concatenate(ib_parts)).sum())


def _build_grid_sheet(nx: int, ny: int, x_span: float, y_span: float, z0: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-0.5 * x_span, 0.5 * x_span, nx, dtype=np.float32)
    ys = np.linspace(-0.5 * y_span, 0.5 * y_span, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack([gx, gy, np.full_like(gx, z0)], axis=-1).reshape(-1, 3)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v00, v10, v01, v11 = i * ny + j, (i + 1) * ny + j, i * ny + (j + 1), (i + 1) * ny + (j + 1)
            faces.extend(([v00, v10, v11], [v00, v11, v01]) if (i + j) % 2 == 0 else ([v00, v10, v01], [v10, v11, v01]))
    return verts, np.asarray(faces, dtype=np.int64)


def _build_two_sheet_cloth_fixture(device: torch.device) -> dict:
    rng = np.random.default_rng(20261214)
    v0, f0 = _build_grid_sheet(10, 10, 0.18, 0.18, 0.004)
    v1, f1 = _build_grid_sheet(10, 10, 0.18, 0.18, -0.004)
    nv0 = len(v0)
    rest_np = np.concatenate([v0, v1], axis=0)
    faces_np = np.concatenate([f0, f1 + nv0], axis=0)

    pos_prev = rest_np.copy()
    pos_prev[:nv0, 2] = 0.0011 + 0.00025 * np.sin(22.0 * pos_prev[:nv0, 0]) * np.cos(18.0 * pos_prev[:nv0, 1])
    pos_prev[nv0:, 2] = -0.0005 + 0.00020 * np.cos(19.0 * pos_prev[nv0:, 0])
    theta = np.deg2rad(11.0)
    rot2 = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    pos_prev[nv0:, :2] = pos_prev[nv0:, :2] @ rot2.T

    disp = rng.normal(0.0, 0.00015, size=pos_prev.shape).astype(np.float32)
    disp[:nv0, 0] += 0.0015
    disp[:nv0, 2] -= 0.0002
    pos_curr = pos_prev + disp
    pos_inert = pos_prev + 1.25 * disp + np.array([0.0, -0.0003, 0.0], dtype=np.float32)

    pinned_np = np.zeros(len(rest_np), dtype=bool)
    pinned_np[[0, 9, nv0, nv0 + 9]] = True
    stitch_idx = np.array([[j, nv0 + j, nv0 + j + 1] for j in range(1, 7)], dtype=np.int64)
    stitch_rat = np.linspace(0.25, 0.75, len(stitch_idx), dtype=np.float32)
    att_ids = np.array([45, 55, nv0 + 45, nv0 + 55], dtype=np.int64)

    box_v = np.array(
        [
            [-0.06, -0.06, -0.060], [0.06, -0.06, -0.060], [0.06, 0.06, -0.060], [-0.06, 0.06, -0.060],
            [-0.06, -0.06, -0.0023], [0.06, -0.06, -0.0023], [0.06, 0.06, -0.0023], [-0.06, 0.06, -0.0023],
        ],
        dtype=np.float32,
    )
    box_f = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
        dtype=np.int32,
    )
    panel_v, panel_f = _build_grid_sheet(5, 5, 0.10, 0.10, 0.0029)
    panel_v[:, 2] += 0.004 * (panel_v[:, 0] ** 2 + panel_v[:, 1] ** 2)
    body_prev_np = np.concatenate([box_v, panel_v], axis=0)
    body_faces_np = np.concatenate([box_f, panel_f.astype(np.int32) + len(box_v)], axis=0)
    body_curr_np = body_prev_np + np.array([0.0008, -0.0005, 0.0001], dtype=np.float32)
    att_targets_np = pos_curr[att_ids] + np.array([0.003, -0.002, 0.0025], dtype=np.float32)

    return {
        "rest": torch.tensor(rest_np, device=device), "faces": torch.tensor(faces_np, device=device),
        "pos_prev": torch.tensor(pos_prev, device=device), "pos_curr": torch.tensor(pos_curr, device=device),
        "pos_inert": torch.tensor(pos_inert, device=device), "pinned": torch.tensor(pinned_np, device=device),
        "stitch_indices": torch.tensor(stitch_idx, device=device), "stitch_ratios": torch.tensor(stitch_rat, device=device),
        "attachment_ids": torch.tensor(att_ids, device=device), "attachment_targets": torch.tensor(att_targets_np, device=device),
        "body_prev": torch.tensor(body_prev_np, device=device), "body_curr": torch.tensor(body_curr_np, device=device),
        "body_faces": torch.tensor(body_faces_np, device=device, dtype=torch.int32), "nv_sheet": nv0,
    }


def _build_tet_fixture(device: torch.device) -> dict:
    rng = np.random.default_rng(20261215)

    def make_block(nx: int, ny: int, nz: int, h: float, offset: tuple[float, float, float]):
        verts_arr = np.asarray(
            [[offset[0] + i * h, offset[1] + j * h, offset[2] + k * h]
             for i in range(nx + 1) for j in range(ny + 1) for k in range(nz + 1)],
            dtype=np.float32,
        )
        vid = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
        tets = []
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    v000, v100, v010, v110 = vid(i, j, k), vid(i + 1, j, k), vid(i, j + 1, k), vid(i + 1, j + 1, k)
                    v001, v101, v011, v111 = vid(i, j, k + 1), vid(i + 1, j, k + 1), vid(i, j + 1, k + 1), vid(i + 1, j + 1, k + 1)
                    for t in ([v000, v100, v110, v101], [v000, v110, v010, v011], [v000, v001, v101, v011], [v110, v111, v011, v101], [v000, v110, v101, v011]):
                        p = verts_arr[t]
                        if np.linalg.det(np.stack([p[1] - p[0], p[2] - p[0], p[3] - p[0]], axis=-1)) < 0:
                            t[2], t[3] = t[3], t[2]
                        tets.append(t)
        return verts_arr, np.asarray(tets, dtype=np.int64)

    v0, t0 = make_block(2, 2, 2, 0.025, (0.0, 0.0, 0.0))
    v1, t1 = make_block(2, 2, 2, 0.025, (0.0, 0.0, 0.12))
    nv0 = len(v0)
    rest = np.concatenate([v0, v1], axis=0)
    tets = np.concatenate([t0, t1 + nv0], axis=0)
    pos_prev = rest.copy()
    pos_prev[nv0:, 2] -= 0.064
    pos_curr = pos_prev + rng.normal(0.0, 0.0018, size=rest.shape).astype(np.float32)
    pos_curr[:, 0] += 0.12 * pos_prev[:, 2]
    pos_inert = pos_prev + 1.2 * (pos_curr - pos_prev)
    density = np.where(np.arange(len(tets)) < len(t0), 400.0, 1200.0).astype(np.float32)
    stiff_scale = np.where(np.arange(len(tets)) % 2 == 0, 1.0, 2.5).astype(np.float32)
    pinned = np.zeros(len(rest), dtype=bool)
    pinned[:4] = True
    return {
        "rest": torch.tensor(rest, device=device), "tets": torch.tensor(tets, device=device),
        "pos_prev": torch.tensor(pos_prev, device=device), "pos_curr": torch.tensor(pos_curr, device=device),
        "pos_inert": torch.tensor(pos_inert, device=device), "density": torch.tensor(density, device=device),
        "stiffness_scale": torch.tensor(stiff_scale, device=device), "pinned": torch.tensor(pinned, device=device),
    }


def evaluate_all_four_submodules(repo_dir: Path, fault: str | None = None):
    repo_str = str(repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from nedo.collision import BodyContactQuery, DAT, Detector, SurfaceDetector
    from nedo.collision.joint import BodyDAT, JointBodyConfig
    from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial, inference_weights, load_checkpoint, resolve_device
    from nedo.energy import Energy, StitchEnergy, TetEnergy, cross_contact, scalar_terms
    from nedo.model import ModelBuilder, TetModelBuilder
    from nedo.nn.fused import FusedOptimizer
    from nedo.nn.network import LearnedOptimizer, MeshGraph
    from nedo.state import ContactSnapshot, History
    from nedo.warp_utils import gpu_synchronize
    try:
        from nedo.nn.musa_fused import MusaFusedOptimizer
    except ImportError:
        MusaFusedOptimizer = None

    device = resolve_device()
    cloth_fix = _build_two_sheet_cloth_fixture(device)
    tet_fix = _build_tet_fixture(device)

    mat = Material(density=0.25, tri_ke=15.0, tri_ka=25.0, edge_ke=0.001, friction=0.6, cloth_friction=0.7)
    phys = PhysicsConfig(
        dt=1.0 / 300.0, gravity=9.81, body_contact_radius=0.004, body_contact_stiffness=1200.0,
        cloth_contact_radius=0.0025, cloth_contact_stiffness=1000.0, friction_eps=0.01,
    )
    scfg = SolverConfig(iterations=10, dat=True, query_radius=0.02, filter_rings=2)
    cloth_model = ModelBuilder(
        cloth_fix["rest"], cloth_fix["faces"], pinned=cloth_fix["pinned"],
        stitches=(cloth_fix["stitch_indices"], cloth_fix["stitch_ratios"]),
    ).build(mat, phys, filter_rings=scfg.filter_rings)
    tet_model = TetModelBuilder(
        tet_fix["rest"], tet_fix["tets"], pinned=tet_fix["pinned"],
        tet_density=tet_fix["density"], tet_stiffness_scale=tet_fix["stiffness_scale"],
    ).build(TetMaterial(density=1000.0, young_modulus=80000.0, poisson_ratio=0.35, lame_shift=True), phys, filter_rings=2)

    det = Detector(cloth_model, scfg)
    _ = det.detect(cloth_fix["pos_curr"], scfg.query_radius, capture=False)
    gpu_synchronize(device)

    def _vt_keys(v, f, nf):
        vn, fn = v.detach().cpu().numpy().astype(np.int64), f.detach().cpu().numpy().astype(np.int64)
        return np.unique(vn * max(nf, 1) + fn) if len(vn) else np.empty(0, dtype=np.int64)

    def _ee_keys(ea, eb, ne):
        a, b = ea.detach().cpu().numpy().astype(np.int64), eb.detach().cpu().numpy().astype(np.int64)
        return np.unique(np.minimum(a, b) * max(ne, 1) + np.maximum(a, b)) if len(a) else np.empty(0, dtype=np.int64)

    # 1. Collision Detection
    t0 = time.perf_counter()
    cloth_pairs = det.detect(cloth_fix["pos_curr"], scfg.query_radius, capture=False)
    vt_keys = _vt_keys(cloth_pairs.vertex_ids, cloth_pairs.face_ids, len(cloth_model.faces))
    ee_keys = _ee_keys(cloth_pairs.edge_a, cloth_pairs.edge_b, len(cloth_model.edges))
    if fault == "collision":
        vt_keys = vt_keys[:-3]
    leaked_vt = int(np.isin(vt_keys, cloth_model.vertex_triangle_filter.detach().cpu().numpy()).sum())
    leaked_ee = int(np.isin(ee_keys, cloth_model.edge_edge_filter.detach().cpu().numpy()).sum())

    tet_pairs = SurfaceDetector(tet_model, scfg).detect(tet_fix["pos_curr"], scfg.query_radius, capture=False)
    tet_vt_keys = _vt_keys(tet_pairs.vertex_ids, tet_pairs.face_ids, len(tet_model.faces))
    tet_ee_keys = _ee_keys(tet_pairs.edge_a, tet_pairs.edge_b, len(tet_model.edges))

    bcontact = BodyContactQuery(cloth_fix["body_faces"]).query(cloth_fix["pos_curr"], cloth_fix["body_curr"], cloth_fix["body_prev"])
    b_pts = bcontact.collision_points.detach().cpu().numpy()
    b_nrm = bcontact.collision_normals.detach().cpu().numpy()
    b_dsp = bcontact.collision_displacement.detach().cpu().numpy()
    gpu_synchronize(device)
    t_col = time.perf_counter() - t0

    # 2. Energy & Analytical Gradients
    t1 = time.perf_counter()
    base_energy = Energy(cloth_model, scfg)
    full_cloth_energy = StitchEnergy(base_energy, cloth_fix["stitch_indices"], cloth_fix["stitch_ratios"], 250.0, cloth_fix["attachment_ids"], 500.0)
    full_cloth_energy.targets = cloth_fix["attachment_targets"]
    val_total, terms_dict = full_cloth_energy.evaluate(cloth_fix["pos_curr"], cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs)
    terms_scalar = scalar_terms(terms_dict)
    terms_scalar["total"] = float(val_total.item())
    grad_analytical = full_cloth_energy.gradient(cloth_fix["pos_curr"], cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs)
    if fault == "gradient":
        grad_analytical = grad_analytical * 1.03
    grad_np = grad_analytical.detach().cpu().numpy()

    x_ag = cloth_fix["pos_curr"].detach().clone().requires_grad_(True)
    val_base_ag, _ = base_energy.evaluate(x_ag, cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs)
    val_base_ag.backward()
    grad_base = base_energy.gradient(cloth_fix["pos_curr"], cloth_fix["pos_inert"], cloth_fix["pos_prev"], bcontact, cloth_pairs=cloth_pairs)
    ag_vs_analytic_rel_l2 = _rel_l2(x_ag.grad.detach().cpu().numpy(), grad_base.detach().cpu().numpy())

    tet_energy = TetEnergy(Energy(tet_model, SolverConfig(iterations=10, dat=False)))
    tet_val, _ = tet_energy.evaluate(tet_fix["pos_curr"], tet_fix["pos_inert"], tet_fix["pos_prev"], None, cloth_pairs=None)
    tet_grad_np = tet_energy.gradient(tet_fix["pos_curr"], tet_fix["pos_inert"], tet_fix["pos_prev"], None, cloth_pairs=None).detach().cpu().numpy()

    jb_cfg = JointBodyConfig(refresh_interval=1, pair_contact_stiffness=1000.0, pair_contact_radius=0.005)
    bdat_for_cc = BodyDAT(cloth_model, cloth_fix["body_curr"], cloth_fix["body_faces"].long(), scfg, jb_cfg)
    combined_prev = torch.cat((cloth_fix["pos_prev"], cloth_fix["body_prev"])).contiguous()
    combined_curr = bdat_for_cc.pack(cloth_fix["pos_curr"], cloth_fix["body_curr"]).clone()
    bdat_for_cc.detect(combined_curr)
    cc_energy = cross_contact(bdat_for_cc, cloth_fix["pos_curr"], cloth_fix["body_curr"], jb_cfg.pair_contact_stiffness, gradient=False, previous=combined_prev, radius=jb_cfg.pair_contact_radius, friction=cloth_model.material.friction, current=combined_curr)
    cc_grad = torch.zeros_like(cloth_fix["pos_curr"])
    cross_contact(bdat_for_cc, cloth_fix["pos_curr"], cloth_fix["body_curr"], jb_cfg.pair_contact_stiffness, gradient=True, previous=combined_prev, radius=jb_cfg.pair_contact_radius, friction=cloth_model.material.friction, current=combined_curr, out=cc_grad)
    gpu_synchronize(device)
    t_grad = time.perf_counter() - t1

    # 3. Network Forward (checkpoints/2026-12-05.pt)
    t2 = time.perf_counter()
    weights = inference_weights(load_checkpoint(repo_dir / "checkpoints" / "2026-12-05.pt"))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])
    loops = torch.arange(len(cloth_model.rest), device=device).expand(2, -1)
    g_edges = torch.cat((cloth_model.edges.T, cloth_model.edges.T.flip(0), loops), dim=1)
    mesh_graph = MeshGraph.build(g_edges, len(cloth_model.rest))

    net_rng = np.random.default_rng(20261205)
    last_grad_np = grad_np * 0.82 + net_rng.normal(0.0, 0.05, size=grad_np.shape).astype(np.float32)
    last_upd_np = net_rng.normal(0.0, 4.0e-4, size=grad_np.shape).astype(np.float32)
    hist_in = History(
        last_gradient=torch.tensor(last_grad_np[None], device=device),
        last_update=torch.tensor(last_upd_np[None], device=device),
        log_scale=torch.tensor([[[-7.25, -7.10, -7.40]]], dtype=torch.float32, device=device),
    )
    with torch.no_grad():
        upd_fp32, hist_fp32 = network(gradient=grad_analytical[None], history=hist_in, pinned=cloth_model.pinned, graph=mesh_graph)
        if fault == "network":
            upd_fp32 = upd_fp32 * 1.05
        if device.type == "musa" and MusaFusedOptimizer is not None and MusaFusedOptimizer.supports(network):
            fused_net = MusaFusedOptimizer(network, mesh_graph, len(cloth_model.rest))
            upd_fused, _ = fused_net(gradient=grad_analytical[None], history=hist_in, pinned=cloth_model.pinned, graph=mesh_graph)
        elif device.type == "cuda" and FusedOptimizer.supports(network):
            fused_net = FusedOptimizer(network, mesh_graph, len(cloth_model.rest))
            upd_fused, _ = fused_net(gradient=grad_analytical[None], history=hist_in, pinned=cloth_model.pinned, graph=mesh_graph)
        else:
            upd_fused = upd_fp32

    upd_fp32_np = upd_fp32.detach().cpu().numpy()
    log_scale_fp32_np = hist_fp32.log_scale.detach().cpu().numpy()
    upd_fused_np = upd_fused.detach().cpu().numpy()
    pin_mask_cpu = cloth_model.pinned.detach().cpu().numpy()
    pinned_net_max_abs = float(np.max(np.abs(hist_fp32.last_gradient.detach().cpu().numpy()[:, pin_mask_cpu, :])))
    gpu_synchronize(device)
    t_net = time.perf_counter() - t2

    # 4. DAT & BodyDAT Truncation
    t3 = time.perf_counter()
    dat = DAT(cloth_model, query_radius=scfg.query_radius, gamma=scfg.dat_gamma)
    snap_curr = ContactSnapshot(cloth_fix["pos_curr"].clone(), det.detect(cloth_fix["pos_curr"], scfg.query_radius, capture=False))
    nv0 = cloth_fix["nv_sheet"]
    proposed = cloth_fix["pos_curr"].clone()
    r_xy = torch.linalg.norm(proposed[:nv0, :2], dim=-1)
    proposed[:nv0][r_xy < 0.065, 2] -= 0.015
    proposed[nv0:][r_xy < 0.065, 2] += 0.008
    proposed[99, 0] += 0.025
    proj = dat.project(snap_curr, proposed, cloth_fix["pos_curr"])
    dat_pos = proj.positions if fault != "dat" else cloth_fix["pos_curr"] + 1.15 * (proj.positions - cloth_fix["pos_curr"])
    dat_pos_np = dat_pos.detach().cpu().numpy()

    curr_np = cloth_fix["pos_curr"].detach().cpu().numpy()
    prop_np = proposed.detach().cpu().numpy()
    faces_cpu = cloth_model.faces.detach().cpu().numpy().astype(np.int32)
    d_prop, d_proj = prop_np - curr_np, dat_pos_np - curr_np
    move_norm = np.linalg.norm(d_prop, axis=-1)
    moving = move_norm > 1e-8
    alphas = np.ones(len(curr_np), dtype=np.float64)
    alphas[moving] = np.einsum("ij,ij->i", d_proj[moving], d_prop[moving]) / (move_norm[moving] ** 2)
    collinear_err = float(np.linalg.norm(d_proj[moving] - alphas[moving, None] * d_prop[moving], axis=-1).max())
    max_step_from_ref = float(np.linalg.norm(dat_pos_np - curr_np, axis=-1).max())
    pre_dat_isect, _ = count_self_intersections(prop_np, faces_cpu)
    post_dat_isect, _ = count_self_intersections(dat_pos_np, faces_cpu)

    ground_v = np.array([[-2.0, -2.0, -0.08], [2.0, -2.0, -0.08], [2.0, 2.0, -0.08], [-2.0, 2.0, -0.08]], dtype=np.float32)
    ground_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32) + len(cloth_fix["body_curr"])
    jb_body_curr = torch.cat((cloth_fix["body_curr"], torch.tensor(ground_v, device=device)), dim=0)
    jb_body_faces = torch.cat((cloth_fix["body_faces"].long(), torch.tensor(ground_f, device=device, dtype=torch.long)), dim=0)
    bdat = BodyDAT(cloth_model, jb_body_curr, jb_body_faces, scfg, jb_cfg)
    jb_cloth_prop = cloth_fix["pos_curr"].clone()
    jb_cloth_prop[:, 2] -= 0.008
    jb_body_prop = jb_body_curr.clone()
    jb_body_prop[:8, 2] += 0.016
    c_proj, b_proj = bdat.project(cloth_fix["pos_curr"], jb_body_curr, jb_cloth_prop, jb_body_prop)
    c_proj_np, b_proj_np = c_proj.detach().cpu().numpy(), b_proj.detach().cpu().numpy()
    jb_faces_cpu = jb_body_faces.detach().cpu().numpy().astype(np.int32)
    pre_bdat_isect = count_cloth_body_intersections(jb_cloth_prop.detach().cpu().numpy(), faces_cpu, jb_body_prop.detach().cpu().numpy(), jb_faces_cpu)
    post_bdat_isect = count_cloth_body_intersections(c_proj_np, faces_cpu, b_proj_np, jb_faces_cpu)
    gpu_synchronize(device)
    t_dat = time.perf_counter() - t3

    term_names_sorted = sorted(terms_scalar.keys())
    arrays = {
        "col_vt_keys": vt_keys, "col_ee_keys": ee_keys, "col_tet_vt_keys": tet_vt_keys, "col_tet_ee_keys": tet_ee_keys,
        "col_body_points": b_pts, "col_body_normals": b_nrm, "col_body_disp": b_dsp,
        "grad_term_values": np.asarray([terms_scalar[k] for k in term_names_sorted], dtype=np.float64),
        "grad_cloth_full": grad_np, "grad_tet": tet_grad_np, "grad_cross": cc_grad.detach().cpu().numpy(),
        "net_upd_fp32": upd_fp32_np, "net_log_scale_fp32": log_scale_fp32_np, "net_upd_fused": upd_fused_np,
        "dat_positions": dat_pos_np, "bdat_cloth_positions": c_proj_np, "bdat_body_positions": b_proj_np,
    }
    inv = {
        "runtime": f"torch {torch.__version__} (device={device})",
        "timings_ms": {
            "1_collision_ms": round(t_col * 1000.0, 2), "2_gradient_ms": round(t_grad * 1000.0, 2),
            "3_network_ms": round(t_net * 1000.0, 2), "4_dat_ms": round(t_dat * 1000.0, 2),
            "total_ms": round((t_col + t_grad + t_net + t_dat) * 1000.0, 2),
        },
        "filter_leaked": leaked_vt + leaked_ee,
        "active_terms": int(sum(1 for k, v in terms_scalar.items() if k != "total" and abs(v) > 1e-9)),
        "ag_rel_l2": round(ag_vs_analytic_rel_l2, 8),
        "pinned_max_abs": pinned_net_max_abs,
        "fused_cos": round(_cosine_sim(upd_fused_np, upd_fp32_np), 8),
        "dat_radius_m": round(float(dat.radius), 6),
        "max_step_m": round(max_step_from_ref, 6),
        "collinear_err": collinear_err,
        "pre_dat": pre_dat_isect, "post_dat": post_dat_isect,
        "pre_bdat": pre_bdat_isect, "post_bdat": post_bdat_isect,
    }
    return arrays, inv


def compare_against_golden(arrays: dict, inv: dict, golden_path: Path) -> dict:
    g = dict(np.load(golden_path, allow_pickle=False))
    symdiff = lambda a, b: int(np.setdiff1d(b, a).size + np.setdiff1d(a, b).size)
    vt_sd, ee_sd = symdiff(arrays["col_vt_keys"], g["col_vt_keys"]), symdiff(arrays["col_ee_keys"], g["col_ee_keys"])
    tvt_sd, tee_sd = symdiff(arrays["col_tet_vt_keys"], g["col_tet_vt_keys"]), symdiff(arrays["col_tet_ee_keys"], g["col_tet_ee_keys"])
    b_pt_err, b_nrm_err = _max_abs(arrays["col_body_points"], g["col_body_points"]), _max_abs(arrays["col_body_normals"], g["col_body_normals"])
    nrm_dots = np.einsum("ijk,ijk->ij", arrays["col_body_normals"], g["col_body_normals"])
    sign_flips = int((nrm_dots[np.linalg.norm(g["col_body_normals"], axis=-1) > 0.5] < 0.0).sum())

    col_ok = vt_sd == 0 and ee_sd == 0 and tvt_sd + tee_sd == 0 and inv["filter_leaked"] == 0 and b_pt_err < 1e-5 and b_nrm_err < 1e-5 and sign_flips == 0
    terms_rel = _rel_l2(arrays["grad_term_values"], g["grad_term_values"])
    cloth_rel, tet_rel, cc_rel = _rel_l2(arrays["grad_cloth_full"], g["grad_cloth_full"]), _rel_l2(arrays["grad_tet"], g["grad_tet"]), _rel_l2(arrays["grad_cross"], g["grad_cross"])
    grad_ok = inv["active_terms"] == 10 and max(terms_rel, cloth_rel, tet_rel, cc_rel, inv["ag_rel_l2"]) < 1e-5

    fp32_rel, fp32_cos = _rel_l2(arrays["net_upd_fp32"], g["net_upd_fp32"]), _cosine_sim(arrays["net_upd_fp32"], g["net_upd_fp32"])
    fused_rel = _rel_l2(arrays["net_upd_fused"], g["net_upd_fp32"])
    net_ok = inv["pinned_max_abs"] == 0.0 and fp32_rel < 1e-4 and fp32_cos > 0.999999 and fused_rel < 5e-3 and inv["fused_cos"] > 0.99995

    dat_err = _max_abs(arrays["dat_positions"], g["dat_positions"])
    bdat_c_err = _max_abs(arrays["bdat_cloth_positions"], g["bdat_cloth_positions"])
    bdat_b_err = _max_abs(arrays["bdat_body_positions"], g["bdat_body_positions"])
    dat_ok = (
        max(dat_err, bdat_c_err, bdat_b_err) < 1e-5 and inv["collinear_err"] < 1e-6
        and inv["max_step_m"] <= inv["dat_radius_m"] + 1e-5
        and inv["pre_dat"] > 20 and inv["post_dat"] == 0 and inv["pre_bdat"] > 10 and inv["post_bdat"] == 0
    )

    checks = {
        "1_collision_detection": {"ok": col_ok, "time_ms": inv["timings_ms"]["1_collision_ms"], "vt_symdiff": vt_sd, "ee_symdiff": ee_sd, "bvh_point_max_err_m": round(b_pt_err, 9)},
        "2_gradient_computation": {"ok": grad_ok, "time_ms": inv["timings_ms"]["2_gradient_ms"], "energy_rel_err": round(terms_rel, 9), "cloth_grad_rel_l2": round(cloth_rel, 9), "tet_grad_rel_l2": round(tet_rel, 9), "cross_grad_rel_l2": round(cc_rel, 9)},
        "3_default_network_output": {"ok": net_ok, "time_ms": inv["timings_ms"]["3_network_ms"], "fp32_rel_l2": round(fp32_rel, 9), "fused_rel_l2": round(fused_rel, 6), "fused_cosine": inv["fused_cos"]},
        "4_dat_truncation": {"ok": dat_ok, "time_ms": inv["timings_ms"]["4_dat_ms"], "dat_pos_max_err_mm": round(dat_err * 1000.0, 7), "self_intersections": f"{inv['pre_dat']} -> {inv['post_dat']}", "body_intersections": f"{inv['pre_bdat']} -> {inv['post_bdat']}"},
    }
    return {
        "overall_ok": all(v["ok"] for v in checks.values()),
        "passed_count": sum(1 for v in checks.values() if v["ok"]),
        "total_checks": 4,
        "runtime": inv["runtime"],
        "core_compute_ms": inv["timings_ms"]["total_ms"],
        "checks": checks,
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=here.parent)
    parser.add_argument("--golden", type=Path, default=here / "golden" / "official_submodules_golden.npz")
    parser.add_argument("--inject-fault", choices=["collision", "gradient", "network", "dat"], default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    arrays, inv = evaluate_all_four_submodules(args.repo, fault=args.inject_fault)
    result = compare_against_golden(arrays, inv, args.golden)
    result["wall_seconds"] = round(time.perf_counter() - t0, 3)

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(result, indent=2) + "\n")

    tag = "PASS" if result["overall_ok"] else "FAIL"
    print(f"[SubmoduleVerify: {tag}] ({result['passed_count']}/{result['total_checks']}) {result['runtime']} | core={result['core_compute_ms']:.1f} ms | wall={result['wall_seconds']:.2f} s", flush=True)
    for name, c in result["checks"].items():
        ctag = "PASS" if c["ok"] else "FAIL"
        kv = ", ".join(f"{k}={v}" for k, v in c.items() if k != "ok")
        print(f"  [{ctag}] {name:26s} | {kv}", flush=True)
    sys.exit(0 if result["overall_ok"] else 1)


if __name__ == "__main__":
    main()
