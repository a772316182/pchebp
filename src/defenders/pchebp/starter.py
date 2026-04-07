from argparse import Namespace

import torch
from loguru import logger
from torch.nn import Module
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.defenders.pchebp.WaveletTransChebMultiOrder import WaveletTransformUtilChebMultiOrder
from src.defenders.pchebp.WaveletTransChebParallelOrder import WaveletTransChebParallelOrder
from src.defenders.pchebp.pchebp_utils import calculate_entropy_from_logits, format_sor_res
from src.defenders.sor.SOR import SORDefense
from src.utils.distance_utils import eval_cd
from src.utils.model_eval import PerfTrackVal


@torch.no_grad()
def start_pchebp_purifier(
        loader: DataLoader,
        device: str,
        model: Module,
        args: Namespace,
        filter_name: str = "mexicanhat",
        k_neighbors: int = 20,
        num_wavelets: int = 12,
        key_clean_pc: str = "real_data",
        key_adv_pc: str = "attacked_data",
        key_clean_label: str = "real_label",
        key_adv_label: str = "target_label",
        break_on: int = 1000,
        min_order: int = 2,
        max_order: int = 20,
        sor_k: int = 2,
        sor_alpha: float = 1.1,
        use_sor: bool = True,
        use_fast: bool = True,
        return_purified_data: bool = False,
):
    logger.info("Starting PChebP purification process")
    model.eval()
    inf_batch_size = args.batch_size
    sor = SORDefense(k=sor_k, alpha=sor_alpha)
    perf = PerfTrackVal()

    purified_res = []
    for batch_idx, data_item in enumerate(tqdm(loader)):
        if batch_idx > break_on:
            break

        batched_adv_pc = data_item[key_adv_pc].to(device).float().clone()
        batched_clean_pc = data_item[key_clean_pc].to(device).float().clone()
        adv_label = torch.squeeze(data_item[key_adv_label]).to(device).clone()
        clean_label = torch.squeeze(data_item[key_clean_label]).to(device).clone()

        B, N, F = batched_adv_pc.shape
        # 1. 获取所有阶数的近似结果: [B, N, F, K]
        if not use_fast:
            util_cheb = WaveletTransformUtilChebMultiOrder(
                device,
                batched_pc=batched_adv_pc,
                filter_name=filter_name,
                num_wavelets=num_wavelets,
                k_neighbors=k_neighbors,
                max_order=max_order,
                use_double=True
            )
        else:
            util_cheb = WaveletTransChebParallelOrder(
                device,
                batched_pc=batched_adv_pc,
                filter_name=filter_name,
                num_wavelets=num_wavelets,
                k_neighbors=k_neighbors,
                max_order=max_order,
                use_double=True
            )
        cheb_approx_res: torch.Tensor = util_cheb.get_range_approximations(
            batched_adv_pc, min_order=min_order, max_order=max_order
        )

        K = cheb_approx_res.shape[-1]

        # 2. 展平为推理格式: [B * K, N, F]
        flat_inputs = cheb_approx_res.permute(0, 3, 1, 2).reshape(B * K, N, F)

        # 3. 分块推理以防止显存溢出
        all_logits = []
        for i in range(0, B * K, inf_batch_size):
            batch_input = flat_inputs[i: i + inf_batch_size]
            batch_logits = model.forward(batch_input)["logit"]
            all_logits.append(batch_logits)

        # 拼接结果并还原维度: [B, K, NumClasses]
        logits = torch.cat(all_logits, dim=0)
        logits_per_order = logits.view(B, K, -1)

        # 4. 熵评分逻辑：计算每个阶数的熵
        # 结果形状: [B, K]
        entropy_scores = torch.stack([
            calculate_entropy_from_logits(logits_per_order[:, k, :])
            for k in range(K)
        ], dim=1)

        # 5. 选取熵最低的阶数索引: [B]
        best_order_indices = torch.argmin(entropy_scores, dim=1)

        # 6. 高效提取最优重构点云: [B, N, F]
        batch_idx_range = torch.arange(B, device=device)
        # 从 [B, K, N, F] 中提取
        best_defend_pc = cheb_approx_res.permute(0, 3, 1, 2)[batch_idx_range, best_order_indices]

        # 7. 可选：应用 SOR 后处理
        if use_sor:
            best_defend_pc = sor.forward(best_defend_pc)
            best_defend_pc = format_sor_res(best_defend_pc, return_tensor=True)
        perf.update(
            model.forward(best_defend_pc.to(device))["logit"],
            clean_label
        )
        all_candidate_data_with_sor = [format_sor_res(sor.forward(cheb_approx_res[:, :, :, k]), return_tensor=True) for
                                       k in range(K)]

        all_candidate_predict_with_sor = [
            torch.argmax(model.forward(all_candidate_data_with_sor_item.to(device))["logit"], dim=-1) for
            all_candidate_data_with_sor_item in all_candidate_data_with_sor]
        all_candidate_predict_without_sor = [
            torch.argmax(model.forward(cheb_approx_res[:, :, :, k].to(device))["logit"], dim=-1) for
            k in range(cheb_approx_res.shape[-1])]

        purified_res.append({
            key_adv_pc: batched_adv_pc.clone().cpu(),
            key_clean_pc: batched_clean_pc.clone().cpu(),
            key_adv_label: adv_label.clone().cpu(),
            key_clean_label: clean_label.clone().cpu(),
            "purified_data": best_defend_pc.clone().cpu(),
            "all_candidate_data": cheb_approx_res.clone().cpu(),
            "all_candidate_data_with_sor": all_candidate_data_with_sor,
            "all_candidate_predict_with_sor": all_candidate_predict_with_sor,
            "all_candidate_predict_without_sor": all_candidate_predict_without_sor,
            "entropy_scores": entropy_scores.clone().cpu(),
            "z_min_max": [min_order, max_order],
            "chamfer_distances": list(eval_cd(batched_clean_pc, batched_adv_pc, best_defend_pc)),
        })

    res = perf.agg()

    logger.info("defenced acc:")
    logger.info(res)
    if return_purified_data:
        return res, purified_res
    return res
