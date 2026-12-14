import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ..collision.musa_cull import load_musa_cull_ext
from ..config import SolverConfig
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .kernels import (
    EnergyTrajectory,
    build_primitive_qbounds,
    cloth_ee_gradient,
    cloth_ee_total_energy_grad,
    cloth_vt_gradient,
    cloth_vt_total_energy_grad,
    cull_cloth_pairs,
    elasticity_gradient,
    physical_energy,
    physical_values,
    vertex_gradient,
    vertex_total_energy_grad,
    weighted_gradients,
)


TERM_NAMES = (
    "inertia",
    "stretching",
    "bending",
    "gravity",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
)


def scalar_terms(terms):
    return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))


def _stretching_coefficients(material):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = material.tri_ka + material.tri_ke
    slope = (bulk * (1e-10 - 1) - material.tri_ke) / 2e-10
    return bulk, slope


def set_trajectory_state(trajectory, candidate, inertial, current, values, gradients, summed_gradient=None):
    trajectory.x = from_torch(candidate, dtype=wp.vec3)
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    trajectory.values = from_torch(values)
    trajectory.gradients = from_torch(gradients, dtype=wp.vec3)
    if summed_gradient is not None:
        trajectory.summed_gradient = from_torch(summed_gradient, dtype=wp.vec3)


class EnergyTerms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, values, gradients, node_ids):
        ctx.save_for_backward(gradients, node_ids)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, weights):
        gradients, node_ids = ctx.saved_tensors
        result = gradients.new_empty(gradients.shape[1:])
        if node_ids is None:
            node_ids = result.new_empty(0, dtype=torch.int64)
        weights = weights.reshape(-1, gradients.shape[0])
        with wp.ScopedStream(warp_stream(result.device), sync_enter=False, sync_exit=False):
            wp.launch(
                weighted_gradients,
                len(result),
                inputs=[
                    from_torch(gradients, dtype=wp.vec3),
                    from_torch(weights),
                    from_torch(node_ids),
                    from_torch(result, dtype=wp.vec3),
                ],
            )
        return result, None, None, None


class Energy:
    """Physical incremental potential and analytical gradients."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        wp.init()
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.launcher = KernelLauncher()
        sm_count = wp.get_device(str(model.rest.device)).sm_count
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        self.contact_launch_size = sm_count * 16 * 256
        self.narrow_launch_size = sm_count * 4 * 256
        if sm_count == 0:  # the CPU reports 0 SMs, which made the contact gradient launch empty
            self.contact_launch_size = 1 << 30
            self.narrow_launch_size = 1 << 30
        self.has_cloth_elasticity = model.tets is None

        self._empty_grad_table = model.rest.new_empty((0, 0, 3))
        self._empty_grad_1d = from_torch(model.rest.new_empty((0, 3)), dtype=wp.vec3)
        self._empty_planes = from_torch(self._empty_grad_table, dtype=wp.vec3)
        self._empty_indices = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_counts = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_bounds = from_torch(model.rest.new_empty((0, 2, 3)), dtype=wp.vec3)
        self._face_bounds = model.rest.new_empty((len(model.faces), 2, 3))
        self._edge_bounds = model.rest.new_empty((len(model.edges), 2, 3))
        self._face_bounds_wp = from_torch(self._face_bounds, dtype=wp.vec3)
        self._edge_bounds_wp = from_torch(self._edge_bounds, dtype=wp.vec3)
        self._active_counts = model.rest.new_zeros(2, dtype=torch.int32)
        self._active_counts_wp = from_torch(self._active_counts)
        self._active_vt = model.rest.new_empty(0, dtype=torch.int32)
        self._active_ee = model.rest.new_empty(0, dtype=torch.int32)
        self._active_vt_wp = from_torch(self._active_vt)
        self._active_ee_wp = from_torch(self._active_ee)

        # Keep backing int32/float32 tensors alive for static Warp array views and MUSA kernels.
        self._static_tensors = (
            model.vertex_mass,
            model.faces.int().contiguous(),
            model.dm_inverse.contiguous(),
            model.face_area.contiguous(),
            model.bending_indices.int().contiguous(),
            model.bending_weight.contiguous(),
            model.edges.int().contiguous(),
        )
        self.static = [from_torch(tensor) for tensor in self._static_tensors]
        if model.rest.device.type == "musa":
            dev = model.rest.device
            self._musa_cull_ext = load_musa_cull_ext()
            self._face_qbounds = torch.empty((max(len(model.faces), 1), 4), dtype=torch.int32, device=dev)
            self._edge_qbounds = torch.empty((max(len(model.edges), 1), 4), dtype=torch.int32, device=dev)
            self._empty_counts_i32 = model.faces.new_empty(0, dtype=torch.int32)
        else:
            self._musa_cull_ext = None

    def _ensure_active_buffers(self, vt_cap: int, ee_cap: int, device: torch.device):
        if vt_cap > len(self._active_vt):
            self._active_vt = torch.empty(max(vt_cap, 4096), dtype=torch.int32, device=device)
            self._active_vt_wp = from_torch(self._active_vt)
        if ee_cap > len(self._active_ee):
            self._active_ee = torch.empty(max(ee_cap, 4096), dtype=torch.int32, device=device)
            self._active_ee_wp = from_torch(self._active_ee)

    def _body_arrays(self, contact):
        if contact is None:
            return [self._empty_planes, self._empty_planes, self._empty_planes]
        return [
            from_torch(contact.collision_points, dtype=wp.vec3),
            from_torch(contact.collision_displacement, dtype=wp.vec3),
            from_torch(contact.collision_normals, dtype=wp.vec3),
        ]

    def _pair_arrays(self, pairs):
        if pairs is None:
            return [self._empty_indices] * 4
        return [
            from_torch(pairs.vertex_ids),
            from_torch(pairs.face_ids),
            from_torch(pairs.edge_a),
            from_torch(pairs.edge_b),
        ]

    def build_trajectory(self, contact, pairs, body_stiffness, cloth_stiffness) -> EnergyTrajectory:
        config = self.model.config
        material = self.model.material
        traj = EnergyTrajectory()
        traj.mass, traj.faces, traj.dm, traj.area, traj.hinges, traj.bending_weight, traj.edges = self.static
        traj.points, traj.body_displacement, traj.normals = self._body_arrays(contact)
        traj.vertices, traj.face_ids, traj.first_edges, traj.second_edges = self._pair_arrays(pairs)
        traj.summed_gradient = self._empty_grad_1d
        traj.dt = config.dt
        traj.epsilon = config.friction_eps * config.dt
        traj.gravity = config.gravity
        traj.mu = material.tri_ke
        traj.bulk, traj.slope = _stretching_coefficients(material)
        traj.body_radius = config.body_contact_radius
        traj.cloth_radius = config.cloth_contact_radius
        traj.body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        traj.cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        traj.body_friction = material.friction
        traj.cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        traj.edge_epsilon = self.solver_config.edge_eps
        pair_count = len(traj.vertices) + len(traj.first_edges) if traj.cloth_k else 0
        traj.count = max(self.bins, pair_count)
        return traj

    @torch.no_grad()
    def _evaluate(self, candidate, inertial, current, body_contact=None,
                  *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                  compute_gradients=True):
        traj = self.build_trajectory(body_contact, cloth_pairs, body_stiffness, cloth_stiffness)
        values = candidate.new_zeros((8, self.bins))
        if compute_gradients:
            gradients = candidate.new_zeros((8, len(candidate), 3))
        else:
            gradients = self._empty_grad_table
        set_trajectory_state(traj, candidate, inertial, current, values, gradients)
        kernel = physical_energy if compute_gradients else physical_values
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(kernel, traj.count, [traj], device=str(candidate.device))
        return values.sum(1), gradients

    def evaluate(self, candidate, *args, **kwargs):
        differentiate = torch.is_grad_enabled() and candidate.requires_grad
        values, gradients = self._evaluate(candidate, *args, compute_gradients=differentiate, **kwargs)
        if differentiate:
            values = EnergyTerms.apply(candidate, values, gradients, None)
        return values.sum(), dict(zip(TERM_NAMES, values.unbind()))

    @torch.no_grad()
    def gradient(self, candidate, inertial, current, body_contact=None,
                 *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                 pair_counts=None, out=None):
        model = self.model
        config = model.config
        material = model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        if material.cloth_friction is None:
            cloth_friction = material.friction
        else:
            cloth_friction = material.cloth_friction

        gradient = torch.empty_like(candidate) if out is None else out
        cand_c = candidate if candidate.is_contiguous() else candidate.contiguous()
        mass, faces, dm, area, hinges, bending_weight, edges = self.static
        x = (cand_c, wp.vec3)
        inertia = (inertial, wp.vec3)
        previous = (current, wp.vec3)
        grad_arg = (gradient, wp.vec3)
        if body_contact is None:
            body = [self._empty_planes, self._empty_planes, self._empty_planes]
        else:
            body = [
                (body_contact.collision_points, wp.vec3),
                (body_contact.collision_displacement, wp.vec3),
                (body_contact.collision_normals, wp.vec3),
            ]
        epsilon = config.friction_eps * config.dt
        bulk, slope = _stretching_coefficients(material)

        if self._musa_cull_ext is not None:
            mass_t, faces_t, dm_t, area_t, hinges_t, bweight_t, edges_t = self._static_tensors
            in_c = inertial if inertial.is_contiguous() else inertial.contiguous()
            cur_c = current if current.is_contiguous() else current.contiguous()
            if body_contact is None:
                n_shapes = 0
                bp_c = bd_c = bn_c = cand_c
            else:
                bp = body_contact.collision_points
                bd = body_contact.collision_displacement
                bn = body_contact.collision_normals
                bp_c = bp if bp.is_contiguous() else bp.contiguous()
                bd_c = bd if bd.is_contiguous() else bd.contiguous()
                bn_c = bn if bn.is_contiguous() else bn.contiguous()
                n_shapes = bp_c.shape[1]
            if cloth_pairs is not None and cloth_k != 0.0:
                vt_ids = cloth_pairs.vertex_ids
                f_ids = cloth_pairs.face_ids
                ea_ids = cloth_pairs.edge_a
                eb_ids = cloth_pairs.edge_b
                self._ensure_active_buffers(len(vt_ids), len(ea_ids), cand_c.device)
            else:
                vt_ids = f_ids = ea_ids = eb_ids = self._empty_counts_i32
            has_pc = isinstance(pair_counts, torch.Tensor)
            pc_t = pair_counts if has_pc else self._empty_counts_i32
            sp = int(torch.musa.current_stream(cand_c.device).musa_stream)
            self._musa_cull_ext.musa_physical_gradient(
                cand_c, in_c, cur_c, mass_t,
                float(config.dt), float(config.gravity),
                bp_c, bd_c, bn_c, int(n_shapes),
                float(config.body_contact_radius), float(body_k), float(material.friction), float(epsilon),
                bool(self.has_cloth_elasticity),
                faces_t, dm_t, area_t, hinges_t, bweight_t,
                float(material.tri_ke), float(bulk), float(slope),
                edges_t,
                float(config.cloth_contact_radius), float(cloth_k), float(cloth_friction),
                float(self.solver_config.edge_eps),
                self._face_qbounds, self._edge_qbounds,
                vt_ids, f_ids, ea_ids, eb_ids,
                pc_t, has_pc,
                self._active_vt, self._active_ee, self._active_counts,
                int(self.narrow_launch_size),
                gradient, sp,
            )
            return gradient

        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                vertex_gradient,
                len(cand_c),
                inputs=[
                    x, inertia, previous, mass, config.dt, config.gravity,
                    *body, config.body_contact_radius, body_k, material.friction, epsilon, grad_arg,
                ],
            )
            elastic_count = max(len(model.faces), len(model.bending_indices)) if self.has_cloth_elasticity else 0
            if elastic_count:
                if self._musa_cull_ext is not None:
                    _, faces_t, dm_t, area_t, hinges_t, bweight_t, _ = self._static_tensors
                    sp = int(torch.musa.current_stream(cand_c.device).musa_stream)
                    self._musa_cull_ext.musa_elasticity_gradient(
                        cand_c,
                        faces_t, dm_t, area_t, hinges_t, bweight_t,
                        float(material.tri_ke), float(bulk), float(slope),
                        gradient, sp,
                    )
                else:
                    self.launcher.launch(
                        elasticity_gradient,
                        elastic_count,
                        inputs=[x, faces, dm, area, hinges, bending_weight, material.tri_ke, bulk, slope, grad_arg],
                    )
            if cloth_pairs is not None and cloth_k != 0.0:
                vt_cap = len(cloth_pairs.vertex_ids)
                ee_cap = len(cloth_pairs.edge_a)
                self._ensure_active_buffers(vt_cap, ee_cap, cand_c.device)
                if vt_cap or ee_cap:
                    if self._musa_cull_ext is not None:
                        _, faces_t, _, _, _, _, edges_t = self._static_tensors
                        sp = int(torch.musa.current_stream(cand_c.device).musa_stream)
                        has_pc = isinstance(pair_counts, torch.Tensor)
                        pc_t = pair_counts if has_pc else self._empty_counts_i32
                        self._musa_cull_ext.musa_energy_build_and_cull(
                            cand_c,
                            faces_t, edges_t, float(config.cloth_contact_radius),
                            self._face_qbounds, self._edge_qbounds,
                            cloth_pairs.vertex_ids, cloth_pairs.face_ids,
                            cloth_pairs.edge_a, cloth_pairs.edge_b,
                            pc_t, has_pc,
                            self._active_vt, self._active_ee, self._active_counts, sp,
                        )
                    else:
                        counts = self._empty_counts if pair_counts is None else pair_counts
                        fb_wp = self._face_bounds_wp if vt_cap else self._empty_bounds
                        eb_wp = self._edge_bounds_wp if ee_cap else self._empty_bounds
                        prim_dim = max(
                            len(model.faces) if vt_cap else 0,
                            len(model.edges) if ee_cap else 0,
                            1,
                        )
                        self.launcher.launch(
                            build_primitive_qbounds,
                            prim_dim,
                            inputs=[x, faces, edges, config.cloth_contact_radius, fb_wp, eb_wp, self._active_counts_wp],
                        )
                        cull_stride = min(max(vt_cap, ee_cap), self.contact_launch_size)
                        self.launcher.launch(
                            cull_cloth_pairs,
                            cull_stride,
                            inputs=[
                                x, fb_wp, eb_wp,
                                cloth_pairs.vertex_ids, cloth_pairs.face_ids,
                                cloth_pairs.edge_a, cloth_pairs.edge_b,
                                counts, cull_stride,
                                self._active_vt_wp, self._active_ee_wp, self._active_counts_wp,
                            ],
                        )
                if vt_cap:
                    n_stride = min(vt_cap, self.narrow_launch_size)
                    self.launcher.launch(
                        cloth_vt_gradient,
                        n_stride,
                        inputs=[
                            x, previous, faces,
                            cloth_pairs.vertex_ids, cloth_pairs.face_ids,
                            config.cloth_contact_radius, cloth_k, cloth_friction, epsilon,
                            self._active_vt_wp, self._active_counts_wp, n_stride, grad_arg,
                        ],
                    )
                if ee_cap:
                    n_stride = min(ee_cap, self.narrow_launch_size)
                    self.launcher.launch(
                        cloth_ee_gradient,
                        n_stride,
                        inputs=[
                            x, previous, edges,
                            cloth_pairs.edge_a, cloth_pairs.edge_b,
                            config.cloth_contact_radius, cloth_k, cloth_friction, epsilon,
                            self.solver_config.edge_eps, self._active_ee_wp, self._active_counts_wp,
                            n_stride, grad_arg,
                        ],
                    )
        return gradient

    @torch.no_grad()
    def _accumulate_total_and_gradient(self, candidate, inertial, current, values_row, grad_out,
                                       body_contact=None, *, cloth_pairs, cloth_stiffness=None,
                                       body_stiffness=None, pair_counts=None):
        model = self.model
        config = model.config
        material = model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction

        cand_c = candidate if candidate.is_contiguous() else candidate.contiguous()
        epsilon = config.friction_eps * config.dt
        bulk, slope = _stretching_coefficients(material)
        sp = int(torch.musa.current_stream(cand_c.device).musa_stream)

        mass_t, faces_t, dm_t, area_t, hinges_t, bweight_t, edges_t = self._static_tensors
        in_c = inertial if inertial.is_contiguous() else inertial.contiguous()
        cur_c = current if current.is_contiguous() else current.contiguous()
        if body_contact is None:
            n_shapes = 0
            bp_c = bd_c = bn_c = cand_c
        else:
            bp = body_contact.collision_points
            bd = body_contact.collision_displacement
            bn = body_contact.collision_normals
            bp_c = bp if bp.is_contiguous() else bp.contiguous()
            bd_c = bd if bd.is_contiguous() else bd.contiguous()
            bn_c = bn if bn.is_contiguous() else bn.contiguous()
            n_shapes = bp_c.shape[1]
        if cloth_pairs is not None and cloth_k != 0.0:
            vt_ids = cloth_pairs.vertex_ids
            f_ids = cloth_pairs.face_ids
            ea_ids = cloth_pairs.edge_a
            eb_ids = cloth_pairs.edge_b
            self._ensure_active_buffers(len(vt_ids), len(ea_ids), cand_c.device)
        else:
            vt_ids = f_ids = ea_ids = eb_ids = self._empty_counts_i32
        has_pc = isinstance(pair_counts, torch.Tensor)
        pc_t = pair_counts if has_pc else self._empty_counts_i32
        self._musa_cull_ext.musa_physical_total_and_grad(
            cand_c, in_c, cur_c, mass_t,
            float(config.dt), float(config.gravity),
            bp_c, bd_c, bn_c, int(n_shapes),
            float(config.body_contact_radius), float(body_k), float(material.friction), float(epsilon),
            bool(self.has_cloth_elasticity),
            faces_t, dm_t, area_t, hinges_t, bweight_t,
            float(material.tri_ke), float(bulk), float(slope),
            edges_t,
            float(config.cloth_contact_radius), float(cloth_k), float(cloth_friction),
            float(self.solver_config.edge_eps),
            self._face_qbounds, self._edge_qbounds,
            vt_ids, f_ids, ea_ids, eb_ids,
            pc_t, has_pc,
            self._active_vt, self._active_ee, self._active_counts,
            int(self.narrow_launch_size),
            grad_out, values_row, sp,
        )

    @torch.no_grad()
    def total_and_gradient(self, candidate, inertial, current, body_contact=None,
                           *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                           pair_counts=None):
        values_row = candidate.new_zeros(256)
        gradient = torch.empty_like(candidate)
        self._accumulate_total_and_gradient(
            candidate, inertial, current, values_row, gradient,
            body_contact, cloth_pairs=cloth_pairs,
            cloth_stiffness=cloth_stiffness, body_stiffness=body_stiffness,
            pair_counts=pair_counts)
        return values_row.sum(), gradient
