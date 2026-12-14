import triton
import triton.language as tl


@triton.jit
def grid_centers_extent(X, PRIMS, CENTERS, MAX_EXT_I32,
                        N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    valid = row < N
    a = tl.load(PRIMS + K * row, valid, 0)
    extent = tl.full((B,), 0, tl.float32)
    for axis in tl.static_range(3):
        low = tl.load(X + a * 3 + axis, valid, 0.0)
        high = low
        for vertex in tl.static_range(1, K):
            v = tl.load(PRIMS + K * row + vertex, valid, 0)
            x = tl.load(X + v * 3 + axis, valid, 0.0)
            low, high = tl.minimum(low, x), tl.maximum(high, x)
        tl.store(CENTERS + axis * N + row, (low + high) * 0.5, valid)
        extent = tl.maximum(extent, high - low)
    # Non-negative IEEE-754 floats preserve ordering under int32 atomic_max.
    tl.atomic_max(MAX_EXT_I32, tl.max(extent, 0).to(tl.int32, bitcast=True), sem="relaxed")


@triton.jit
def grid_keys_histogram(CX, CY, CZ, MAX_EXT_I32, KEYS, COUNTS, CELL,
                        radius, N: tl.constexpr, PAIR_MARGIN: tl.constexpr, B: tl.constexpr):
    extent = tl.load(MAX_EXT_I32).to(tl.float32, bitcast=True)
    bound = extent if PAIR_MARGIN else extent * 0.5
    cell = (radius + bound) * 1.001 + 1.0e-6
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(CELL, cell)
    row = pid * B + tl.arange(0, B)
    m = row < N
    kx = tl.floor(tl.load(CX + row, m, 0.0) / cell).to(tl.int32) & 63
    ky = tl.floor(tl.load(CY + row, m, 0.0) / cell).to(tl.int32) & 63
    kz = tl.floor(tl.load(CZ + row, m, 0.0) / cell).to(tl.int32) & 63
    key = kx + 64 * ky + 4096 * kz
    tl.store(KEYS + row, key, m)
    tl.atomic_add(COUNTS + key, 1, m, sem="relaxed")


@triton.jit
def pack(COUNTS, CACHED, OFFSETS, SOURCES, TARGETS, N: tl.constexpr, CAP: tl.constexpr,
         R: tl.constexpr, B: tl.constexpr, CANONICALIZE: tl.constexpr = False):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    lane = tl.arange(0, B)
    count = tl.load(COUNTS + rows, rows < N, 0).to(tl.int32)
    offset = tl.load(OFFSETS + rows, rows < N, 0)
    maximum = tl.max(count, 0)
    for start in range(0, maximum, B):
        slots = start + lane
        valid = (rows[:, None] < N) & (slots[None, :] < count[:, None])
        src = rows[:, None].to(SOURCES.dtype.element_ty)
        target = tl.load(CACHED + rows[:, None].to(tl.int64) * CAP + slots[None, :], valid, 0).to(TARGETS.dtype.element_ty)
        output = offset[:, None] + slots[None, :]
        if CANONICALIZE:
            tl.store(SOURCES + output, tl.minimum(src, target), valid)
            tl.store(TARGETS + output, tl.maximum(src, target), valid)
        else:
            tl.store(SOURCES + output, src, valid)
            tl.store(TARGETS + output, target, valid)


@triton.jit
def pack_primitives(X, PRIMS, ORDER, VERTICES, COORDINATES, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    valid = row < N
    primitive = tl.load(ORDER + row, valid, 0)
    for vertex in tl.static_range(K):
        v = tl.load(PRIMS + primitive * K + vertex, valid, 0)
        tl.store(VERTICES + vertex * N + row, v, valid)
        for axis in tl.static_range(3):
            x = tl.load(X + v * 3 + axis, valid, 0.0)
            tl.store(COORDINATES + (vertex * 3 + axis) * N + row, x, valid)


@triton.jit
def dot(ax, ay, az, bx, by, bz):
    return tl.fma(ax, bx, tl.fma(ay, by, az * bz))


@triton.jit
def diff_product(a, b, c, d):
    cd = c * d
    return tl.fma(a, b, -cd) + tl.fma(-c, d, cd)


@triton.jit
def segment_distance(px, py, pz, qx, qy, qz, cx, cy, cz, dx, dy, dz, eps):
    ux = qx - px
    uy = qy - py
    uz = qz - pz
    vx = dx - cx
    vy = dy - cy
    vz = dz - cz
    rx = px - cx
    ry = py - cy
    rz = pz - cz
    a = dot(ux, uy, uz, ux, uy, uz)
    e = dot(vx, vy, vz, vx, vy, vz)
    f = dot(vx, vy, vz, rx, ry, rz)
    c = dot(ux, uy, uz, rx, ry, rz)
    b = dot(ux, uy, uz, vx, vy, vz)
    denom = diff_product(a, e, b, b)
    s = tl.where(denom > 0, tl.minimum(1.0, tl.maximum(0.0, diff_product(b, f, c, e) / denom)), 0.0)
    t = (b * s + f) / e
    s = tl.where(t < 0, tl.minimum(1.0, tl.maximum(0.0, -c / a)), tl.where(t > 1, tl.minimum(1.0, tl.maximum(0.0, (b - c) / a)), s))
    t = tl.minimum(1.0, tl.maximum(0.0, t))
    s = tl.where(e <= eps, tl.minimum(1.0, tl.maximum(0.0, -c / a)), s)
    s = tl.where(a <= eps, 0.0, s)
    t = tl.where(a <= eps, tl.minimum(1.0, tl.maximum(0.0, f / e)), t)
    t = tl.where(e <= eps, 0.0, t)
    # Edge-local coordinates avoid cancellation far from the origin.
    x = tl.fma(t, vx, tl.fma(-s, ux, -rx))
    y = tl.fma(t, vy, tl.fma(-s, uy, -ry))
    z = tl.fma(t, vz, tl.fma(-s, uz, -rz))
    return tl.sqrt(dot(x, y, z, x, y, z))


@triton.jit
def point_segment_sq(px, py, pz, ax, ay, az, bx, by, bz):
    dx = bx - ax
    dy = by - ay
    dz = bz - az
    denom = dot(dx, dy, dz, dx, dy, dz)
    t = tl.where(denom > 0, tl.minimum(1.0, tl.maximum(0.0, dot(px - ax, py - ay, pz - az, dx, dy, dz) / denom)), 0.0)
    x = px - tl.fma(t, dx, ax)
    y = py - tl.fma(t, dy, ay)
    z = pz - tl.fma(t, dz, az)
    return dot(x, y, z, x, y, z)


@triton.jit
def triangle_distance(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, valid):
    ux = bx - ax
    uy = by - ay
    uz = bz - az
    vx = cx - ax
    vy = cy - ay
    vz = cz - az
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    area = dot(nx, ny, nz, nx, ny, nz)
    rx = px - ax
    ry = py - ay
    rz = pz - az
    v = dot(ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx, nx, ny, nz) / area
    w = dot(uy * rz - uz * ry, uz * rx - ux * rz, ux * ry - uy * rx, nx, ny, nz) / area
    inside = (area > 0) & (v >= 0) & (w >= 0) & (1.0 - v - w >= 0)
    x = px - (ax + v * ux + w * vx)
    y = py - (ay + v * uy + w * vy)
    z = pz - (az + v * uz + w * vz)
    best = tl.where(inside, dot(x, y, z, x, y, z), float("inf"))
    if tl.sum((valid & ~inside).to(tl.int32), 0) > 0:
        best = tl.minimum(best, point_segment_sq(px, py, pz, ax, ay, az, bx, by, bz))
        best = tl.minimum(best, point_segment_sq(px, py, pz, ax, ay, az, cx, cy, cz))
        best = tl.minimum(best, point_segment_sq(px, py, pz, bx, by, bz, cx, cy, cz))
    return tl.sqrt(best)


@triton.jit
def _nearby_ranges(cx, cy, cz, offsets, min_row=0):
    # 27 neighbor cells packed into 18 contiguous x-ranges (with wrap-around).
    start_x = (cx - 1) & 63
    seg = tl.arange(0, 32)
    y = (cy + (seg // 2 % 3) - 1) & 63
    z = (cz + (seg // 6) - 1) & 63
    base = z * 4096 + y * 64
    even = (seg & 1) == 0
    start = tl.where(even, start_x, 0)
    end = tl.where(even, tl.minimum(64, start_x + 3), tl.maximum(0, start_x + 3 - 64))
    first = tl.load(offsets + base + start, seg < 18, 0)
    last = tl.load(offsets + base + end, seg < 18, 0)
    if min_row is not None:
        first = tl.maximum(first, min_row)
    sizes = tl.maximum(last - first, 0)
    cumulative = tl.cumsum(sizes, 0)
    row_delta = first - cumulative + sizes
    return row_delta, cumulative, tl.sum(sizes, 0)


@triton.jit
def _nearby_rows(row_delta, cumulative, index, B: tl.constexpr):
    # Map flat candidate index to sorted primitive row without Triton 3.3+ tl.gather.
    group = tl.sum((cumulative[:, None] <= index[None, :]).to(tl.int32), 0)
    seg_ids = tl.arange(0, 32)[:, None]
    delta = tl.sum(tl.where(seg_ids == group[None, :], row_delta[:, None], 0), 0)
    return index + delta


@triton.jit
def _load_point(X, vertex, mask):
    return (tl.load(X + vertex * 3, mask, 0.), tl.load(X + vertex * 3 + 1, mask, 0.),
            tl.load(X + vertex * 3 + 2, mask, 0.))


@triton.jit
def _keep_unfiltered(keys, offsets, source, other, valid, E: tl.constexpr):
    start = tl.load(offsets + source)
    end = tl.load(offsets + source + 1)
    key = source.to(tl.int64) * E + other
    lo = tl.full(other.shape, 0, tl.int32) + start
    hi = tl.full(other.shape, 0, tl.int32) + end
    span = end - start
    while span > 0:
        mid = (lo + hi) // 2
        value = tl.load(keys + mid, valid & (lo < hi), 0)
        lo = tl.where((lo < hi) & (value < key), mid + 1, lo)
        hi = tl.where(value >= key, mid, hi)
        span //= 2
    match = (lo < end) & (tl.load(keys + lo, valid & (lo < end), 0) == key)
    return valid & ~match


@triton.jit
def _packed_point(COORDS, slot: tl.constexpr, row, valid, N: tl.constexpr):
    base = COORDS + slot * 3 * N + row
    return (tl.load(base, valid, 0.0), tl.load(base + N, valid, 0.0), tl.load(base + 2 * N, valid, 0.0))


@triton.jit
def _bound_gap(lo, hi, other_lo, other_hi):
    return tl.maximum(tl.maximum(lo - other_hi, other_lo - hi), 0.0)


@triton.jit
def query_contacts(X, ORDER, KEYS, OFFSETS, VERTICES, COORDS, FILTERS, FILTER_OFFSETS, TARGETS, COUNTS,
                   CELL, radius, epsilon, N: tl.constexpr, CAP: tl.constexpr,
                   B: tl.constexpr, VERTEX_TRIANGLE: tl.constexpr, USE_FILTER: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    if VERTEX_TRIANGLE:
        source = row
        px, py, pz = _load_point(X, source, True)
        cell = tl.load(CELL)
        cx = tl.floor(px / cell).to(tl.int32)
        cy = tl.floor(py / cell).to(tl.int32)
        cz = tl.floor(pz / cell).to(tl.int32)
    else:
        source = tl.load(ORDER + row)
        key = tl.load(KEYS + source)
        cx, cy, cz = key & 63, (key >> 6) & 63, (key >> 12) & 63
        a = tl.load(VERTICES + row)
        b = tl.load(VERTICES + N + row)
        px, py, pz = _packed_point(COORDS, 0, row, True, N)
        qx, qy, qz = _packed_point(COORDS, 1, row, True, N)
        plx, phx = tl.minimum(px, qx), tl.maximum(px, qx)
        ply, phy = tl.minimum(py, qy), tl.maximum(py, qy)
        plz, phz = tl.minimum(pz, qz), tl.maximum(pz, qz)
    # For undirected EE, clamp range lower bounds to row + 1 to skip half of all candidates up front.
    first, cumulative, total = _nearby_ranges(cx, cy, cz, OFFSETS, 0 if VERTEX_TRIANGLE else row + 1)
    count = tl.full((), 0, tl.int32)
    r_aabb_sq = (radius + 1e-6) * (radius + 1e-6)
    for chunk in range(0, total, B):
        index = chunk + lane
        other_row = _nearby_rows(first, cumulative, index, B)
        valid = index < total
        ux, uy, uz = _packed_point(COORDS, 0, other_row, valid, N)
        vx, vy, vz = _packed_point(COORDS, 1, other_row, valid, N)
        if VERTEX_TRIANGLE:
            wx, wy, wz = _packed_point(COORDS, 2, other_row, valid, N)
            gx = _bound_gap(px, px, tl.minimum(ux, tl.minimum(vx, wx)), tl.maximum(ux, tl.maximum(vx, wx)))
            gy = _bound_gap(py, py, tl.minimum(uy, tl.minimum(vy, wy)), tl.maximum(uy, tl.maximum(vy, wy)))
            gz = _bound_gap(pz, pz, tl.minimum(uz, tl.minimum(vz, wz)), tl.maximum(uz, tl.maximum(vz, wz)))
        else:
            gx = _bound_gap(plx, phx, tl.minimum(ux, vx), tl.maximum(ux, vx))
            gy = _bound_gap(ply, phy, tl.minimum(uy, vy), tl.maximum(uy, vy))
            gz = _bound_gap(plz, phz, tl.minimum(uz, vz), tl.maximum(uz, vz))
        valid &= dot(gx, gy, gz, gx, gy, gz) < r_aabb_sq
        if tl.sum(valid.to(tl.int32), 0) > 0:
            c = tl.load(VERTICES + other_row, valid, 0)
            d = tl.load(VERTICES + N + other_row, valid, 0)
            if VERTEX_TRIANGLE:
                e = tl.load(VERTICES + 2 * N + other_row, valid, 0)
                valid &= (source != c) & (source != d) & (source != e)
            else:
                valid &= (a != c) & (a != d) & (b != c) & (b != d)
            if tl.sum(valid.to(tl.int32), 0) > 0:
                if VERTEX_TRIANGLE:
                    distance = triangle_distance(px, py, pz, ux, uy, uz, vx, vy, vz, wx, wy, wz, valid)
                else:
                    distance = segment_distance(px, py, pz, qx, qy, qz, ux, uy, uz, vx, vy, vz, epsilon)
                valid &= distance < radius
                n_hits = tl.sum(valid.to(tl.int32), 0)
                if n_hits > 0:
                    other = tl.load(ORDER + other_row, valid, 0)
                    if USE_FILTER:
                        valid = _keep_unfiltered(FILTERS, FILTER_OFFSETS, source, other, valid, N)
                        n_hits = tl.sum(valid.to(tl.int32), 0)
                    if not USE_FILTER or n_hits > 0:
                        rank = tl.cumsum(valid.to(tl.int32), 0) - 1
                        tl.store(TARGETS + source.to(tl.int64) * CAP + count + rank,
                                 other.to(TARGETS.dtype.element_ty), valid & (count + rank < CAP))
                        count += n_hits
    tl.store(COUNTS + source, count)


@triton.jit
def query_cross_edges(X, SRC_EDGES, ORDER, OFFSETS, VERTICES, COORDS, TARGETS, COUNTS,
                      CELL, radius, epsilon, N: tl.constexpr, CAP: tl.constexpr, B: tl.constexpr):
    source = tl.program_id(0)
    lane = tl.arange(0, B)
    a = tl.load(SRC_EDGES + 2 * source)
    b = tl.load(SRC_EDGES + 2 * source + 1)
    px, py, pz = _load_point(X, a, True)
    qx, qy, qz = _load_point(X, b, True)
    cell = tl.load(CELL)
    cx = tl.floor((px + qx) * 0.5 / cell).to(tl.int32)
    cy = tl.floor((py + qy) * 0.5 / cell).to(tl.int32)
    cz = tl.floor((pz + qz) * 0.5 / cell).to(tl.int32)
    first, cumulative, total = _nearby_ranges(cx, cy, cz, OFFSETS)
    count = tl.full((), 0, tl.int32)
    r_aabb_sq = (radius + 1e-6) * (radius + 1e-6)
    plx, phx = tl.minimum(px, qx), tl.maximum(px, qx)
    ply, phy = tl.minimum(py, qy), tl.maximum(py, qy)
    plz, phz = tl.minimum(pz, qz), tl.maximum(pz, qz)
    for chunk in range(0, total, B):
        index = chunk + lane
        other_row = _nearby_rows(first, cumulative, index, B)
        valid = index < total
        ux, uy, uz = _packed_point(COORDS, 0, other_row, valid, N)
        vx, vy, vz = _packed_point(COORDS, 1, other_row, valid, N)
        gx = _bound_gap(plx, phx, tl.minimum(ux, vx), tl.maximum(ux, vx))
        gy = _bound_gap(ply, phy, tl.minimum(uy, vy), tl.maximum(uy, vy))
        gz = _bound_gap(plz, phz, tl.minimum(uz, vz), tl.maximum(uz, vz))
        valid &= dot(gx, gy, gz, gx, gy, gz) < r_aabb_sq
        if tl.sum(valid.to(tl.int32), 0) > 0:
            c = tl.load(VERTICES + other_row, valid, 0)
            d = tl.load(VERTICES + N + other_row, valid, 0)
            valid &= (a != c) & (a != d) & (b != c) & (b != d)
            if tl.sum(valid.to(tl.int32), 0) > 0:
                distance = segment_distance(px, py, pz, qx, qy, qz, ux, uy, uz, vx, vy, vz, epsilon)
                valid &= distance < radius
                n_hits = tl.sum(valid.to(tl.int32), 0)
                if n_hits > 0:
                    other = tl.load(ORDER + other_row, valid, 0)
                    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
                    tl.store(TARGETS + source.to(tl.int64) * CAP + count + rank,
                             other.to(TARGETS.dtype.element_ty), valid & (count + rank < CAP))
                    count += n_hits
    tl.store(COUNTS + source, count)
