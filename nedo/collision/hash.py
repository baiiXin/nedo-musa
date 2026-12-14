from dataclasses import dataclass, replace

import torch
import triton

from ..config import SolverConfig
from ..state import ContactPairs
from ..warp_utils import (
    gpu_current_stream,
    gpu_graph,
    gpu_graph_ctx,
    gpu_stream,
    gpu_stream_ctx,
    gpu_synchronize,
    retire_musa_graph,
    triton_warp_size,
    warps_for_threads,
)
from .hash_kernels import (
    grid_centers_extent,
    grid_keys_histogram,
    pack,
    pack_primitives,
    query_contacts,
    query_cross_edges,
)
from .musa_hash import load_musa_hash_ext

_DEFAULT_ROW_CAPACITY = {"vt": 256, "ee": 512}


def _build_grid(positions, primitives, radius, pair_margin):
    count = len(primitives)
    counts = primitives.new_zeros(64**3)
    extent = primitives.new_zeros(1)
    keys = primitives.new_empty(count)
    cell = positions.new_empty(1)
    centers = positions.new_empty((3, count))
    grid = (triton.cdiv(count, 256),)
    grid_centers_extent[grid](positions, primitives, centers, extent, count, primitives.shape[1], 256)
    grid_keys_histogram[grid](*centers.unbind(), extent, keys, counts, cell, radius, count, pair_margin, 256)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    # Stable sort preserves spatial ordering within each cell and keeps capped queries deterministic.
    order = torch.argsort(keys, stable=True).int()
    return keys, cell, offsets, order


def _query_bipartite_kind(positions, dst_prim, rows, radius, epsilon, *, is_vt, src_edges=None):
    device = positions.device
    empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
    n = len(dst_prim)
    if not n or not rows:
        return empty_i32, empty_i32
    k = dst_prim.shape[1]
    keys, cell, offsets, order = _build_grid(positions, dst_prim, radius, pair_margin=not is_vt)
    verts = dst_prim.new_empty((k, n))
    coords = positions.new_empty((k * 3, n))
    pack_primitives[(triton.cdiv(n, 256),)](positions, dst_prim, order, verts, coords, n, k, 256)
    qbboxes = None
    if device.type == "musa":
        ext = load_musa_hash_ext()
        qbboxes = torch.empty((n, 2), dtype=torch.int32, device=device)
        ext.musa_build_qbboxes(coords, qbboxes, n, k, int(torch.musa.current_stream(device).musa_stream))
    q_block = 128 if triton_warp_size() >= 128 else 64
    cap = 64
    while True:
        targets = torch.empty((rows, cap), dtype=torch.int32, device=device)
        counts = torch.empty(rows, dtype=torch.int32, device=device)
        if device.type == "musa":
            ext = load_musa_hash_ext()
            sp = int(torch.musa.current_stream(device).musa_stream)
            if is_vt:
                ext.musa_query_contacts(
                    positions, order, keys, offsets, verts, coords, qbboxes, empty_i32, empty_i32,
                    targets, counts, cell, float(radius), float(epsilon), n, cap, True, False, sp,
                )
            else:
                ext.musa_query_cross_edges(
                    positions, src_edges.contiguous(), order, offsets, verts, coords, qbboxes, targets, counts,
                    cell, float(radius), float(epsilon), n, cap, sp,
                )
        elif is_vt:
            query_contacts[(rows,)](
                positions, order, keys, offsets, verts, coords, empty_i32, empty_i32,
                targets, counts, cell, radius, epsilon, n, cap, q_block, True, False,
                num_warps=1, enable_fp_fusion=False,
            )
        else:
            query_cross_edges[(rows,)](
                positions, src_edges, order, offsets, verts, coords, targets, counts,
                cell, radius, epsilon, n, cap, q_block, num_warps=1, enable_fp_fusion=False,
            )
        max_count = int(counts.max())
        if max_count <= cap:
            break
        cap = triton.next_power_of_2(max_count)
    out_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    total = int(out_offsets[-1])
    if not total:
        return empty_i32, empty_i32
    src = torch.empty(total, dtype=torch.int32, device=device)
    dst = torch.empty(total, dtype=torch.int32, device=device)
    if device.type == "musa":
        ext = load_musa_hash_ext()
        sp = int(torch.musa.current_stream(device).musa_stream)
        ext.musa_pack_pairs(counts, targets, out_offsets, src, dst, rows, cap, False, sp)
    else:
        pack[(triton.cdiv(rows, 4),)](
            counts, targets, out_offsets, src, dst, rows, cap, 4, 32,
            num_warps=warps_for_threads(128),
        )
    return src, dst


def query_bipartite(positions, src_count, src_edges, dst_faces, dst_edges, radius, epsilon):
    """Query cloth vertices/edges against a separate primitive set (e.g. large static colliders)."""
    vt_v, vt_f = _query_bipartite_kind(positions, dst_faces, src_count, radius, epsilon, is_vt=True)
    ee_a, ee_b = _query_bipartite_kind(
        positions, dst_edges, len(src_edges), radius, epsilon, is_vt=False, src_edges=src_edges,
    )
    return vt_v, vt_f, ee_a, ee_b


def _filter_offsets(kind, keys, primitive, rows):
    if not keys.numel():
        return None
    first = keys // len(primitive)
    second = keys % len(primitive)
    if kind == "vt":
        extra = (first[:, None] != primitive[second]).all(dim=1)
    else:
        a, b = primitive[first].unbind(1)
        c, d = primitive[second].unbind(1)
        extra = (a != c) & (a != d) & (b != c) & (b != d)
    if not extra.any():
        return None
    boundaries = torch.arange(rows + 1, device=keys.device) * len(primitive)
    return torch.searchsorted(keys, boundaries, out_int32=True)


@dataclass
class _QuerySlot:
    kind: str
    primitives: torch.Tensor
    filters: torch.Tensor
    filter_offsets: torch.Tensor | None
    limit: int | None
    capacity: int
    targets: torch.Tensor
    counts: torch.Tensor
    kept: torch.Tensor | None = None
    offsets: torch.Tensor | None = None
    kept_padded: torch.Tensor | None = None

    @property
    def is_vt(self) -> bool:
        return self.kind == "vt"


class GridQuery:
    """Spatial-hash broadphase + narrowphase contact query for VT and undirected EE pairs."""

    def __init__(self, detector, positions, radius, epsilon, capacities, *, capture=True):
        model = detector.model
        config = detector.config
        device = positions.device
        self.positions = positions.contiguous().clone()
        self.radius = radius
        self.epsilon = epsilon
        self.capacities = capacities

        vt_cap, ee_cap = capacities
        faces = model.faces.int().contiguous()
        edges = model.edges.int().contiguous()
        n_verts = len(positions)
        n_edges = len(edges)

        self.vt = _QuerySlot(
            kind="vt",
            primitives=faces,
            filters=model.vertex_triangle_filter,
            filter_offsets=_filter_offsets("vt", model.vertex_triangle_filter, faces, n_verts),
            limit=config.vt_buffer_size,
            capacity=vt_cap,
            targets=torch.empty((n_verts, vt_cap), dtype=torch.int32, device=device),
            counts=torch.empty(n_verts, dtype=torch.int32, device=device),
        )
        self.ee = _QuerySlot(
            kind="ee",
            primitives=edges,
            filters=model.edge_edge_filter,
            filter_offsets=_filter_offsets("ee", model.edge_edge_filter, edges, n_edges),
            limit=config.ee_buffer_size,
            capacity=ee_cap,
            targets=torch.empty((n_edges, ee_cap), dtype=torch.int32, device=device),
            counts=torch.empty(n_edges, dtype=torch.int32, device=device),
        )
        self.slots = (self.vt, self.ee)
        self.summary = None
        self.graph = None
        self._musa_ws = None

        if self.positions.device.type == "musa":
            ext = load_musa_hash_ext()
            for slot in self.slots:
                r_cnt = len(slot.counts)
                slot.kept_padded = torch.zeros(r_cnt + 1, dtype=torch.int32, device=device)
                slot.kept = slot.kept_padded[:r_cnt]
                slot.offsets = torch.zeros(r_cnt + 1, dtype=torch.int32, device=device)
            self.summary = torch.zeros(4, dtype=torch.int64, device=device)
            max_n = max(len(faces), len(edges), 1)
            max_sort_blocks = (max_n + 255) // 256
            self._musa_ws = {
                "ext": ext,
                "counts_262k": torch.zeros(64**3 + 1, dtype=torch.int32, device=device),
                "offsets_262k": torch.zeros(64**3 + 1, dtype=torch.int32, device=device),
                "block_sums_i32": torch.zeros(1024, dtype=torch.int32, device=device),
                "aux_i32": torch.zeros(2, dtype=torch.int32, device=device),
                "cell_f32": torch.zeros(1, dtype=torch.float32, device=device),
                "keys_in": torch.empty(max_n, dtype=torch.int32, device=device),
                "keys_buf0": torch.empty(max_n, dtype=torch.int32, device=device),
                "keys_buf1": torch.empty(max_n, dtype=torch.int32, device=device),
                "vals_buf0": torch.empty(max_n, dtype=torch.int32, device=device),
                "order_i32": torch.empty(max_n, dtype=torch.int32, device=device),
                "radix_hist_i32": torch.empty(64 * max_sort_blocks, dtype=torch.int32, device=device),
                "radix_off_i32": torch.empty(64 * max_sort_blocks, dtype=torch.int32, device=device),
                "centers_f32": torch.empty(3 * max_n, dtype=torch.float32, device=device),
                "vertices_i32": torch.empty(3 * max_n, dtype=torch.int32, device=device),
                "coords_f32": torch.empty(9 * max_n, dtype=torch.float32, device=device),
                "qbboxes_i32": torch.empty((max_n, 2), dtype=torch.int32, device=device),
            }
        if capture:
            stream = gpu_stream(device)
            stream.wait_stream(gpu_current_stream(device))
            with gpu_stream_ctx(stream, device):
                self.calculate()
            gpu_current_stream(device).wait_stream(stream)
            self.graph = gpu_graph(device)
            with gpu_graph_ctx(self.graph, stream=stream, device=device):
                self.calculate()

    def _query_slot(self, slot: _QuerySlot):
        prim = slot.primitives
        n = len(prim)
        if not n:
            slot.counts.zero_()
            return
        keys, cell, offsets, order = _build_grid(self.positions, prim, self.radius, pair_margin=not slot.is_vt)
        vertices = prim.new_empty((prim.shape[1], n))
        coordinates = self.positions.new_empty((prim.shape[1] * 3, n))
        has_filter = slot.filter_offsets is not None
        pack_primitives[(triton.cdiv(n, 256),)](
            self.positions, prim, order, vertices, coordinates, n, prim.shape[1], 256,
        )
        if self.positions.device.type == "musa":
            ext = load_musa_hash_ext()
            sp = int(torch.musa.current_stream(self.positions.device).musa_stream)
            qbboxes = torch.empty((n, 2), dtype=torch.int32, device=self.positions.device)
            ext.musa_build_qbboxes(coordinates, qbboxes, n, prim.shape[1], sp)
            ext.musa_query_contacts(
                self.positions, order, keys, offsets, vertices, coordinates, qbboxes,
                slot.filters, slot.filter_offsets if has_filter else keys,
                slot.targets, slot.counts, cell, float(self.radius), float(self.epsilon),
                n, slot.capacity, slot.is_vt, has_filter, sp,
            )
        else:
            q_block = 128 if triton_warp_size() >= 128 else 64
            query_contacts[(len(slot.counts),)](
                self.positions, order, keys, offsets, vertices, coordinates,
                slot.filters, slot.filter_offsets if has_filter else keys,
                slot.targets, slot.counts, cell, self.radius, self.epsilon,
                n, slot.capacity, q_block, slot.is_vt, has_filter,
                num_warps=1, enable_fp_fusion=False,
            )

    def calculate(self):
        if self._musa_ws is not None:
            ws = self._musa_ws
            ext = ws["ext"]
            sp = int(torch.musa.current_stream(self.positions.device).musa_stream)
            for idx, slot in enumerate(self.slots):
                has_filter = slot.filter_offsets is not None
                lim = -1 if slot.limit is None else int(slot.limit)
                ext.musa_grid_query_slot(
                    self.positions,
                    slot.primitives,
                    slot.filters,
                    slot.filter_offsets if has_filter else slot.filters,
                    slot.targets,
                    slot.counts,
                    slot.kept_padded,
                    slot.offsets,
                    self.summary,
                    ws["counts_262k"],
                    ws["offsets_262k"],
                    ws["block_sums_i32"],
                    ws["aux_i32"],
                    ws["cell_f32"],
                    ws["keys_in"],
                    ws["keys_buf0"],
                    ws["keys_buf1"],
                    ws["vals_buf0"],
                    ws["order_i32"],
                    ws["radix_hist_i32"],
                    ws["radix_off_i32"],
                    ws["centers_f32"],
                    ws["vertices_i32"],
                    ws["coords_f32"],
                    ws["qbboxes_i32"],
                    float(self.radius),
                    float(self.epsilon),
                    int(slot.capacity),
                    lim,
                    bool(slot.is_vt),
                    bool(has_filter),
                    int(idx * 2),
                    sp,
                )
            return
        summary = []
        for slot in self.slots:
            self._query_slot(slot)
            if slot.limit is None:
                slot.kept = slot.counts
            else:
                slot.kept = slot.counts.clamp_max(slot.limit)
            slot.offsets = torch.cat((slot.counts.new_zeros(1), slot.kept.cumsum(0)))
            max_count = slot.counts.max() if slot.counts.numel() else slot.counts.new_zeros(())
            summary.append(slot.offsets[-1])
            summary.append(max_count)
        self.summary = torch.stack(summary)

    def run(self, positions):
        self.positions.copy_(positions)
        if self.graph is None:
            self.calculate()
        else:
            self.graph.replay()
        return self.summary

    def _pack_slot(self, slot: _QuerySlot, size: int):
        storage = slot.counts.new_empty((2, triton.next_power_of_2(max(size, 1))), dtype=torch.int32)
        sources, targets = storage[:, :size].unbind()
        if size:
            if self._musa_ws is not None:
                sp = int(torch.musa.current_stream(self.positions.device).musa_stream)
                self._musa_ws["ext"].musa_pack_pairs(
                    slot.kept, slot.targets, slot.offsets, sources, targets,
                    len(slot.counts), slot.capacity, not slot.is_vt, sp,
                )
            else:
                pack[(triton.cdiv(len(slot.counts), 4),)](
                    slot.kept, slot.targets, slot.offsets, sources, targets,
                    len(slot.counts), slot.capacity, 4, 32, not slot.is_vt,
                    num_warps=warps_for_threads(128),
                )
        return sources, targets

    def pairs(self, summary) -> ContactPairs:
        vt_total, _, ee_total, _ = summary
        vertex_ids, face_ids = self._pack_slot(self.vt, vt_total)
        edge_a, edge_b = self._pack_slot(self.ee, ee_total)
        return ContactPairs(vertex_ids, face_ids, edge_a, edge_b)


def _next_capacity(slot: _QuerySlot, observed_max: int) -> int:
    if slot.limit is not None or observed_max <= slot.capacity:
        return slot.capacity
    return triton.next_power_of_2(observed_max)


class Detector:
    """Managed spatial-hash contact detector with automatic row-capacity growth."""

    def __init__(self, model, config: SolverConfig | None = None):
        self.model = model
        self.config = config or SolverConfig()
        self.buffers = {}
        self.captured_query = None
        self._retired_queries = []
        self.query_key = None

    def get_query(self, positions, radius, epsilon, capture) -> GridQuery:
        config = self.config
        limits = (config.vt_buffer_size, config.ee_buffer_size)
        key = (radius, epsilon, limits, positions.device, positions.shape, capture)
        if key != self.query_key:
            if self.captured_query is not None and positions.device.type == "musa":
                gpu_synchronize(positions.device)
                retire_musa_graph(self.captured_query)
            vt_reserve, ee_reserve = config.grid_row_reserve or (0, 0)
            vt_cap = config.vt_buffer_size or max(_DEFAULT_ROW_CAPACITY["vt"], vt_reserve)
            ee_cap = config.ee_buffer_size or max(_DEFAULT_ROW_CAPACITY["ee"], ee_reserve)
            self.captured_query = GridQuery(self, positions, radius, epsilon, (vt_cap, ee_cap), capture=capture)
            self.query_key = key
        return self.captured_query

    def collect_pairs(self, query: GridQuery, summary) -> ContactPairs:
        _, vt_max, _, ee_max = summary
        capacities = (_next_capacity(query.vt, vt_max), _next_capacity(query.ee, ee_max))
        if capacities != query.capacities:
            if query.positions.device.type == "musa":
                gpu_synchronize(query.positions.device)
                retire_musa_graph(query)
            query = GridQuery(
                self, query.positions, query.radius, query.epsilon, capacities,
                capture=query.graph is not None,
            )
            self.captured_query = query
            summary = query.run(query.positions).tolist()
        self.buffers["vt"] = (query.vt.targets, query.vt.counts)
        self.buffers["ee"] = (query.ee.targets, query.ee.counts)
        return query.pairs(summary)

    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None, capture=True) -> ContactPairs:
        epsilon = self.config.edge_eps if edge_eps is None else edge_eps
        query = self.get_query(positions.float(), radius, epsilon, capture)
        return self.collect_pairs(query, query.run(positions).tolist())


class SurfaceDetector(Detector):
    """Run contact queries only on boundary vertices of a tetrahedral mesh."""

    def __init__(self, model, config: SolverConfig | None = None):
        ids = model.faces.unique()
        local = torch.full((len(model.rest),), -1, dtype=torch.long, device=ids.device)
        local[ids] = torch.arange(len(ids), device=ids.device)
        keys, nf = model.vertex_triangle_filter, len(model.faces)
        local_vt = (local[keys // nf] * nf + keys % nf).sort().values
        surface_model = replace(
            model,
            rest=model.rest[ids].contiguous(),
            faces=local[model.faces].contiguous(),
            edges=local[model.edges].contiguous(),
            vertex_triangle_filter=local_vt,
        )
        super().__init__(surface_model, config)
        self.surface_ids = ids.to(torch.int32).contiguous()
        rest_radius = self.config.rest_exclusion_radius
        if rest_radius > 0.0:
            self._add_rest_exclusions(rest_radius)

    @torch.no_grad()
    def _add_rest_exclusions(self, radius: float):
        uncapped = replace(self.config, vt_buffer_size=None, ee_buffer_size=None)
        pairs = Detector(self.model, uncapped).detect(self.model.rest, radius, capture=False)
        nf, ne = len(self.model.faces), len(self.model.edges)
        vt = pairs.vertex_ids.to(torch.int64) * nf + pairs.face_ids.to(torch.int64)
        ea, eb = pairs.edge_a.to(torch.int64), pairs.edge_b.to(torch.int64)
        ee = torch.cat((ea * ne + eb, eb * ne + ea))
        self.model = replace(
            self.model,
            vertex_triangle_filter=torch.cat((self.model.vertex_triangle_filter, vt)).unique(sorted=True),
            edge_edge_filter=torch.cat((self.model.edge_edge_filter, ee)).unique(sorted=True),
        )

    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None, capture=True) -> ContactPairs:
        surface = positions[self.surface_ids]
        pairs = super().detect(surface, radius, edge_eps=edge_eps, capture=capture)
        return ContactPairs(self.surface_ids[pairs.vertex_ids], pairs.face_ids, pairs.edge_a, pairs.edge_b)
