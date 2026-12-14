# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

from dataclasses import dataclass

import torch
import warp as wp

from ..state import ContactSnapshot
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .musa_cull import load_musa_cull_ext
from .separators import ee_division_plane, plane_truncation_t, separation_eps, vt_division_plane

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


# Conservative slack for division_plane's 5% minimum ratio (1 / (1 - 0.05) ~= 1 / 0.94).
_MARGIN_SCALE = wp.constant(1.0 / 0.94)


@dataclass(frozen=True)
class Projection:
    positions: torch.Tensor
    needs_refresh: torch.Tensor


@wp.func
def _expand_box(lo: wp.vec3, hi: wp.vec3, motion: float):
    scale = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
    extent = wp.max(hi - lo)
    pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * _MARGIN_SCALE + 1.0e-5 * scale
    p = wp.vec3(pad, pad, pad)
    return lo - p, hi + p


@wp.func
def _aabbs_separated(lo0: wp.vec3, hi0: wp.vec3, lo1: wp.vec3, hi1: wp.vec3) -> bool:
    return (hi0[0] < lo1[0] or hi1[0] < lo0[0]
            or hi0[1] < lo1[1] or hi1[1] < lo0[1]
            or hi0[2] < lo1[2] or hi1[2] < lo0[2])


@wp.func
def _clip_vertex(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3, plane: wp.vec3,
                 gamma: float, eps: float, fractions: wp.array[float]):
    t = plane_truncation_t(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        wp.atomic_min(fractions, vertex, t)


@wp.kernel(module="unique", enable_backward=False)
def _build_prim_bounds(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    face_bounds: wp.array2d[wp.vec3], edge_bounds: wp.array2d[wp.vec3],
):
    idx = wp.tid()
    if idx < face_bounds.shape[0]:
        a, b, c = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        pa, pb, pc = origin[a], origin[b], origin[c]
        lo = wp.min(pa, wp.min(pb, pc))
        hi = wp.max(pa, wp.max(pb, pc))
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[a]),
                                wp.max(wp.length_sq(displacement[b]), wp.length_sq(displacement[c]))))
        blo, bhi = _expand_box(lo, hi, motion)
        face_bounds[idx, 0] = blo
        face_bounds[idx, 1] = bhi
    if idx < edge_bounds.shape[0]:
        ea, eb = edges[idx, 0], edges[idx, 1]
        epa, epb = origin[ea], origin[eb]
        lo = wp.min(epa, epb)
        hi = wp.max(epa, epb)
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[ea]), wp.length_sq(displacement[eb])))
        blo, bhi = _expand_box(lo, hi, motion)
        edge_bounds[idx, 0] = blo
        edge_bounds[idx, 1] = bhi


@wp.kernel(module="unique", enable_backward=False)
def _cull_pairs(
    vert_bounds: wp.array2d[wp.vec3], face_bounds: wp.array2d[wp.vec3], edge_bounds: wp.array2d[wp.vec3],
    vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int,
    active_vt: wp.array[wp.int32], active_ee: wp.array[wp.int32], active_counts: wp.array[wp.int32],
):
    vt_count = vertex_ids.shape[0]
    ee_count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        vt_count = int(pair_counts[0])
        ee_count = int(pair_counts[1])
    tid = wp.tid()
    for pair in range(tid, vt_count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        if not _aabbs_separated(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
            slot = wp.atomic_add(active_counts, 0, 1)
            active_vt[slot] = pair
    for row in range(tid, ee_count, stride):
        ea = int(edge_a[row])
        eb = int(edge_b[row])
        if not _aabbs_separated(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
            slot = wp.atomic_add(active_counts, 1, 1)
            active_ee[slot] = row


@wp.kernel(module="unique", enable_backward=False)
def _vt_truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
                 active_vt: wp.array[wp.int32], active_counts: wp.array[wp.int32],
                 stride: int, gamma: float, fractions: wp.array[float]):
    count = int(active_counts[0])
    for idx in range(wp.tid(), count, stride):
        pair = int(active_vt[idx])
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
        dv, dt0, dt1, dt2 = displacement[v], displacement[t0], displacement[t1], displacement[t2]
        if (wp.length_sq(dv) == 0.0 and wp.length_sq(dt0) == 0.0
                and wp.length_sq(dt1) == 0.0 and wp.length_sq(dt2) == 0.0):
            continue
        pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
        if valid:
            _clip_vertex(v, pv, dv, normal, plane, gamma, eps, fractions)
            _clip_vertex(t0, p0, dt0, -normal, plane, gamma, eps, fractions)
            _clip_vertex(t1, p1, dt1, -normal, plane, gamma, eps, fractions)
            _clip_vertex(t2, p2, dt2, -normal, plane, gamma, eps, fractions)


@wp.kernel(module="unique", enable_backward=False)
def _ee_truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
                 active_ee: wp.array[wp.int32], active_counts: wp.array[wp.int32],
                 stride: int, gamma: float, fractions: wp.array[float]):
    count = int(active_counts[1])
    for idx in range(wp.tid(), count, stride):
        pair = int(active_ee[idx])
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        a0, a1 = edges[ea, 0], edges[ea, 1]
        b0, b1 = edges[eb, 0], edges[eb, 1]
        da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
        if (wp.length_sq(da0) == 0.0 and wp.length_sq(da1) == 0.0
                and wp.length_sq(db0) == 0.0 and wp.length_sq(db1) == 0.0):
            continue
        pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
        if valid:
            _clip_vertex(a0, pa0, da0, normal, plane, gamma, eps, fractions)
            _clip_vertex(a1, pa1, da1, normal, plane, gamma, eps, fractions)
            _clip_vertex(b0, pb0, db0, -normal, plane, gamma, eps, fractions)
            _clip_vertex(b1, pb1, db1, -normal, plane, gamma, eps, fractions)


@wp.kernel(module="unique", enable_backward=False)
def _apply_truncation(
    reference: wp.array[wp.vec3], current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3], fractions: wp.array[float], radius: float,
    positions: wp.array[wp.vec3],
    refresh_radius: float, moved_start: int, refresh: wp.array[wp.int32],
):
    i = wp.tid()
    point = current[i]
    direction = displacement[i] * fractions[i]
    offset = point - reference[i]
    a = wp.dot(direction, direction)
    b = 2.0 * wp.dot(offset, direction)
    c = wp.dot(offset, offset) - radius * radius
    budget = float(1.0)
    if wp.length(offset + direction) > radius and a > 0.0:
        disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
        # Avoid cancellation for small outward steps.
        root = float(0.0)
        if b >= 0.0:
            root = -2.0 * c / wp.max(b + disc, 1.0e-30)
        else:
            root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
        budget = wp.clamp(root, 0.0, 1.0)
    pos = point + direction * budget
    positions[i] = pos
    if budget < 1.0 or wp.length(pos - reference[i]) >= refresh_radius:
        wp.atomic_max(refresh, 0, 1)
    if moved_start >= 0 and i >= moved_start:
        if pos[0] != point[0] or pos[1] != point[1] or pos[2] != point[2]:
            wp.atomic_max(refresh, 1, 1)


@wp.kernel(module="unique", enable_backward=False)
def _init_projection(proposed: wp.array[wp.vec3], origin: wp.array[wp.vec3],
                     displacement: wp.array[wp.vec3], vert_bounds: wp.array2d[wp.vec3],
                     fractions: wp.array[float], refresh: wp.array[wp.int32],
                     active_counts: wp.array[wp.int32]):
    i = wp.tid()
    p = origin[i]
    d = proposed[i] - p
    displacement[i] = d
    blo, bhi = _expand_box(p, p, wp.length(d))
    vert_bounds[i, 0] = blo
    vert_bounds[i, 1] = bhi
    fractions[i] = 1.0
    if i == 0:
        refresh[0] = 0
        if refresh.shape[0] > 1:
            refresh[1] = 0
        active_counts[0] = 0
        active_counts[1] = 0


class DAT:
    """Divide and Truncate (DAT) to guarantee intersection-free vertex updates."""

    def __init__(self, model, *, query_radius=0.02, gamma=0.85):
        wp.init()
        self.launcher = KernelLauncher(max_blocks=wp.get_device(str(model.rest.device)).sm_count * 16)
        self.query_radius = query_radius
        self.gamma = gamma
        self._empty_counts = model.rest.new_empty(0, dtype=torch.int32)
        self._faces_i32 = model.faces.to(torch.int32).contiguous()
        self._edges_i32 = model.edges.to(torch.int32).contiguous()
        self._empty_counts_wp = from_torch(self._empty_counts)
        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)

        num_verts = len(model.rest)
        self._displacement = model.rest.new_empty((num_verts, 3))
        self._vert_bounds = model.rest.new_empty((num_verts, 2, 3))
        self._fractions = model.rest.new_empty(num_verts)
        self._face_bounds = model.rest.new_empty((len(self._faces_i32), 2, 3))
        self._edge_bounds = model.rest.new_empty((len(self._edges_i32), 2, 3))
        self._empty_bounds = model.rest.new_empty((0, 2, 3))
        self._disp_wp = from_torch(self._displacement, dtype=wp.vec3)
        self._vert_bounds_wp = from_torch(self._vert_bounds, dtype=wp.vec3)
        self._fractions_wp = from_torch(self._fractions)
        self._face_bounds_wp = from_torch(self._face_bounds, dtype=wp.vec3)
        self._edge_bounds_wp = from_torch(self._edge_bounds, dtype=wp.vec3)
        self._empty_bounds_wp = from_torch(self._empty_bounds, dtype=wp.vec3)
        self._active_counts = model.rest.new_zeros(2, dtype=torch.int32)
        self._active_counts_wp = from_torch(self._active_counts)
        self._active_vt = model.rest.new_empty(0, dtype=torch.int32)
        self._active_ee = model.rest.new_empty(0, dtype=torch.int32)
        self._active_vt_wp = from_torch(self._active_vt)
        self._active_ee_wp = from_torch(self._active_ee)
        if model.rest.device.type == "musa":
            dev = model.rest.device
            self._musa_cull_ext = load_musa_cull_ext()
            self._vert_qbounds = torch.empty((max(num_verts, 1), 4), dtype=torch.int32, device=dev)
            self._face_qbounds = torch.empty((max(len(self._faces_i32), 1), 4), dtype=torch.int32, device=dev)
            self._edge_qbounds = torch.empty((max(len(self._edges_i32), 1), 4), dtype=torch.int32, device=dev)
        else:
            self._musa_cull_ext = None

    def _ensure_active_buffers(self, vt_n: int, ee_n: int, device: torch.device):
        if vt_n > len(self._active_vt):
            self._active_vt = torch.empty(max(vt_n, 4096), dtype=torch.int32, device=device)
            self._active_vt_wp = from_torch(self._active_vt)
        if ee_n > len(self._active_ee):
            self._active_ee = torch.empty(max(ee_n, 4096), dtype=torch.int32, device=device)
            self._active_ee_wp = from_torch(self._active_ee)

    @property
    def radius(self):
        return self.gamma * self.query_radius * 0.5

    @torch.no_grad()
    def project(self, snapshot: ContactSnapshot, proposed: torch.Tensor, current: torch.Tensor,
                *, pair_counts=None, track_moved_from: int = -1) -> Projection:
        positions = torch.empty_like(current, memory_format=torch.contiguous_format)
        refresh_len = 2 if track_moved_from >= 0 else 1
        refresh = torch.empty(refresh_len, device=current.device, dtype=torch.int32)

        origin_arg = (current, wp.vec3)
        counts_arg = self._empty_counts_wp if pair_counts is None else pair_counts

        pairs = snapshot.contacts
        vt_n = pairs.vertex_ids.numel()
        ee_n = pairs.edge_a.numel()
        self._ensure_active_buffers(vt_n, ee_n, current.device)

        if self._musa_cull_ext is not None:
            narrow_max = (self.launcher.max_blocks // 4) * 256 if self.launcher.max_blocks else 0
            sp = int(torch.musa.current_stream(current.device).musa_stream)
            has_pc = isinstance(pair_counts, torch.Tensor)
            pc_t = pair_counts if has_pc else self._empty_counts
            ref_c = snapshot.reference if snapshot.reference.is_contiguous() else snapshot.reference.contiguous()
            prop_c = proposed if proposed.is_contiguous() else proposed.contiguous()
            cur_c = current if current.is_contiguous() else current.contiguous()
            self._musa_cull_ext.musa_dat_project(
                ref_c,
                prop_c,
                cur_c,
                self._displacement,
                self._fractions,
                positions,
                refresh,
                self._faces_i32,
                self._edges_i32,
                self._vert_qbounds,
                self._face_qbounds,
                self._edge_qbounds,
                pairs.vertex_ids,
                pairs.face_ids,
                pairs.edge_a,
                pairs.edge_b,
                pc_t,
                has_pc,
                self._active_vt,
                self._active_ee,
                self._active_counts,
                float(self.gamma),
                float(self.radius),
                float(self.radius * (1.0 - 1.0e-6)),
                int(track_moved_from),
                int(narrow_max),
                sp,
            )
            return Projection(positions, refresh)

        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            narrow_max = (self.launcher.max_blocks // 4) * 256 if self.launcher.max_blocks else 0
            self.launcher.launch(_init_projection, len(current), [
                (proposed, wp.vec3), origin_arg, self._disp_wp,
                self._vert_bounds_wp, self._fractions_wp, refresh, self._active_counts_wp])
            if vt_n or ee_n:
                nf = len(self._faces_i32) if vt_n else 0
                ne = len(self._edges_i32) if ee_n else 0
                fb_wp = self._face_bounds_wp if vt_n else self._empty_bounds_wp
                eb_wp = self._edge_bounds_wp if ee_n else self._empty_bounds_wp
                self.launcher.launch(_build_prim_bounds, max(nf, ne), inputs=[
                    origin_arg, self._disp_wp, self._faces_wp, self._edges_wp, fb_wp, eb_wp])
                max_threads = self.launcher.max_blocks * 256
                max_pairs = max(vt_n, ee_n)
                cull_stride = min(max_pairs, max_threads) if max_threads else max_pairs
                self.launcher.launch(_cull_pairs, cull_stride, inputs=[
                    self._vert_bounds_wp, fb_wp, eb_wp,
                    pairs.vertex_ids, pairs.face_ids, pairs.edge_a, pairs.edge_b,
                    counts_arg, cull_stride, self._active_vt_wp, self._active_ee_wp, self._active_counts_wp])
            if vt_n:
                n_stride = min(vt_n, narrow_max) if narrow_max else vt_n
                self.launcher.launch(_vt_truncate, n_stride, inputs=[
                    origin_arg, self._disp_wp, self._faces_wp,
                    pairs.vertex_ids, pairs.face_ids,
                    self._active_vt_wp, self._active_counts_wp,
                    n_stride, self.gamma, self._fractions_wp])
            if ee_n:
                n_stride = min(ee_n, narrow_max) if narrow_max else ee_n
                self.launcher.launch(_ee_truncate, n_stride, inputs=[
                    origin_arg, self._disp_wp, self._edges_wp,
                    pairs.edge_a, pairs.edge_b,
                    self._active_ee_wp, self._active_counts_wp,
                    n_stride, self.gamma, self._fractions_wp])
            self.launcher.launch(_apply_truncation, len(current), [
                (snapshot.reference, wp.vec3), origin_arg, self._disp_wp, self._fractions_wp,
                self.radius, (positions, wp.vec3), self.radius * (1 - 1e-6),
                track_moved_from, refresh])
        return Projection(positions, refresh)
