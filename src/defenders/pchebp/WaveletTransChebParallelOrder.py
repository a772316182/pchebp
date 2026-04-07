import numpy as np
import pygsp2
import pygsp2.graphs
import torch
import torch.nn as nn
from torch import Tensor

from src.utils.graph import (
    build_adjacency_matrix_from_batched_point_clouds,
    sparse_normalized_laplacian,
    torch_sparse_to_scipy,
)


class WaveletTransChebParallelOrder(nn.Module):
    def __init__(
            self,
            device: str,
            batched_pc: Tensor,
            filter_name: str,
            num_wavelets: int,
            k_neighbors: int = 20,
            max_order: int = 30,
            use_double: bool = False
    ):
        super().__init__()
        self.device = device
        self.batched_pc = batched_pc
        self.batch_size = batched_pc.shape[0]
        self.num_nodes = batched_pc.shape[1]
        self.filter_name = filter_name
        self.num_wavelets = num_wavelets
        self.k_neighbors = k_neighbors
        self.max_order = max_order

        # --- 1. 图构建 ---
        self.adjs = torch.stack(
            build_adjacency_matrix_from_batched_point_clouds(
                batched_pc, k=self.k_neighbors, return_numpy=False, spare_tensor=True
            ),
            dim=0,
        )
        self.laplacians = sparse_normalized_laplacian(self.adjs).to(device).double()

        pygsp2_gs = [
            pygsp2.graphs.Graph(
                adjacency=torch_sparse_to_scipy(self.adjs[i]), lap_type="normalized"
            )
            for i in range(self.batch_size)
        ]

        [item.estimate_lmax() for item in pygsp2_gs]
        self.lmax = torch.tensor(
            [g.lmax for g in pygsp2_gs], device=self.device, dtype=torch.double
        )

        self.filters = [self._wavelet_factory(item) for item in pygsp2_gs]
        self.inverse_filters = [item.inverse() for item in self.filters]

        # --- 2. 块对角矩阵构建 ---
        all_indices = []
        all_values = []
        current_offset = 0
        for L in self.laplacians:
            L_coalesced = L.coalesce()
            indices = L_coalesced.indices()
            values = L_coalesced.values()
            indices_offset = indices + current_offset
            all_indices.append(indices_offset)
            all_values.append(values)
            current_offset += self.num_nodes

        final_indices = torch.cat(all_indices, dim=1)
        final_values = torch.cat(all_values, dim=0)
        size = self.batch_size * self.num_nodes
        self.L_block_diag = torch.sparse_coo_tensor(
            final_indices, final_values, (size, size)
        ).to(self.device)

        # --- 3. 预计算系数 (保持 N=2m 规则) ---
        self.coeffs_registry = {}

        for order in range(2, max_order + 1):
            # c_ana 形状: [B, J, order + 1]
            c_ana_list = [
                self._compute_cheby_coeff_vectorized(f, m=order, N=2 * order)
                for f in self.filters
            ]
            c_ana = torch.from_numpy(np.array(c_ana_list)).to(device=device, dtype=torch.double)

            c_syn_list = [
                self._compute_cheby_coeff_vectorized(f, m=order, N=2 * order)
                for f in self.inverse_filters
            ]
            c_syn = torch.from_numpy(np.array(c_syn_list)).to(device=device, dtype=torch.double)

            self.coeffs_registry[order] = (c_ana, c_syn)

    def get_range_approximations(self, signal_batch: Tensor, min_order: int = 2, max_order: int = 30) -> Tensor:
        res_batch = []
        for order in range(min_order, max_order + 1):
            if order not in self.coeffs_registry:
                continue

            c_ana, c_syn = self.coeffs_registry[order]

            # 1. 变换 (Analysis)
            coeffs_batch = self._transform_fast(signal_batch, c_ana)

            # 2. 逆变换 (Synthesis)
            filtered_adv_pc = self._inverse_transform_fast(coeffs_batch, c_syn)

            res_batch.append(filtered_adv_pc)

        return torch.stack(res_batch, dim=-1)

    # --- 核心计算 ---

    def _transform_fast(self, signal_batch: Tensor, c_ana: Tensor) -> Tensor:
        B, N, F = signal_batch.shape
        J = self.num_wavelets
        # c_ana shape is [B, J, order + 1], so M = order + 1
        M = c_ana.shape[2]

        lmax_b = self.lmax.view(B, 1, 1)
        a1 = lmax_b / 2.0
        a2 = lmax_b / 2.0

        twf_old = signal_batch.double()

        L_x = torch.sparse.mm(self.L_block_diag, twf_old.reshape(B * N, F)).view(B, N, F)
        twf_cur = (L_x - a2 * twf_old) / a1

        c0 = c_ana[:, :, 0]
        c1 = c_ana[:, :, 1]

        r = 0.5 * c0.view(B, 1, 1, J) * twf_old.unsqueeze(3) + \
            c1.view(B, 1, 1, J) * twf_cur.unsqueeze(3)

        for k in range(2, M - 1):
            L_twf_cur = torch.sparse.mm(
                self.L_block_diag, twf_cur.reshape(B * N, F)
            ).view(B, N, F)
            twf_new = (2 / a1) * L_twf_cur - (2 * a2 / a1) * twf_cur - twf_old

            ck = c_ana[:, :, k]
            r += ck.view(B, 1, 1, J) * twf_new.unsqueeze(3)

            twf_old, twf_cur = twf_cur, twf_new

        return r.float()

    def _inverse_transform_fast(self, coeffs_batch: Tensor, c_syn: Tensor) -> Tensor:
        B, N, F, J = coeffs_batch.shape
        M = c_syn.shape[2]

        coeffs_reshaped = coeffs_batch.permute(0, 3, 1, 2).reshape(B * J, N, F).double()
        c_syn_reshaped = c_syn.reshape(B * J, M)

        reconstructed_components = self._cheby_op_batched_expanded(
            coeffs_reshaped, c_syn_reshaped, original_B=B
        )

        reconstructed_signal = reconstructed_components.view(B, J, N, F).sum(dim=1)
        return reconstructed_signal.float()

    def _cheby_op_batched_expanded(self, signal: Tensor, cheb_coeffs: Tensor, original_B: int) -> Tensor:
        TotalB, N, F = signal.shape
        M = cheb_coeffs.shape[1]
        J = TotalB // original_B

        lmax_expanded = self.lmax.unsqueeze(1).repeat(1, J).view(TotalB, 1, 1)
        a1 = lmax_expanded / 2.0
        a2 = lmax_expanded / 2.0

        twf_old = signal

        def apply_laplacian(x):
            x_view = x.view(original_B, J, N, F).permute(0, 2, 1, 3).reshape(original_B * N, J * F)
            out = torch.sparse.mm(self.L_block_diag, x_view)
            return out.view(original_B, N, J, F).permute(0, 2, 1, 3).reshape(TotalB, N, F)

        L_x = apply_laplacian(signal)
        twf_cur = (L_x - a2 * signal) / a1

        c = cheb_coeffs.view(TotalB, 1, 1, M)
        r = 0.5 * c[..., 0] * twf_old + c[..., 1] * twf_cur

        # Synthesis 阶段使用完整循环
        for k in range(2, M):
            L_twf_cur = apply_laplacian(twf_cur)
            twf_new = (2 / a1) * L_twf_cur - (2 * a2 / a1) * twf_cur - twf_old
            r += c[..., k] * twf_new
            twf_old, twf_cur = twf_cur, twf_new

        return r

    def _wavelet_factory(self, g: pygsp2.graphs.Graph):
        if self.filter_name.lower() == "meyer":
            return pygsp2.filters.Meyer(G=g, Nf=self.num_wavelets)
        elif self.filter_name.lower() == "heat":
            scales = g.lmax * np.logspace(-2, 0, self.num_wavelets)
            return pygsp2.filters.Heat(G=g, scale=scales)
        elif self.filter_name.lower() == "mexicanhat":
            return pygsp2.filters.MexicanHat(G=g, Nf=self.num_wavelets)
        else:
            raise ValueError(f"Unknown filter name: {self.filter_name}")

    def _compute_cheby_coeff_vectorized(self, f, m=30, N=None):
        G = f.G
        if N is None:
            N = 2 * m
        a1 = G.lmax / 2.0
        a2 = G.lmax / 2.0
        tmpN = np.arange(N)
        x = a1 * np.cos(np.pi * (tmpN + 0.5) / N) + a2
        evaluated_kernels = f.evaluate(x)
        o = np.arange(m + 1).reshape(-1, 1)
        cheby_basis = np.cos(np.pi * o * (tmpN + 0.5) / N)
        coeffs = (2.0 / N) * np.dot(evaluated_kernels, cheby_basis.T)
        return coeffs
