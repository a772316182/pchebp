from typing import List

import numpy
import numpy as np
import torch
from torch.nn.functional import softmax


@torch.no_grad()
def calculate_entropy_from_logits(logits):
    """计算logits的熵，shape: [N, C] -> [N]"""
    probs = softmax(logits, dim=-1)
    entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
    return entropy


@torch.no_grad()
def format_sor_res(sor_res: List[torch.Tensor], return_tensor=False):
    sizes = [item.shape[0] for item in sor_res]
    variance = np.var(sizes)
    if variance > 0:
        sor_defend_batch_pc = sor_res
        max_size = numpy.max([pc.shape[0] for pc in sor_defend_batch_pc])
        formated_batch_pc = []
        for pc in sor_defend_batch_pc:
            new_pc = torch.zeros((max_size, 3))
            new_pc[: pc.shape[0], :] = pc
            formated_batch_pc.append(new_pc)
        res = formated_batch_pc
    else:
        res = sor_res

    if return_tensor:
        return torch.stack(res, dim=0)
    return numpy.array(res)
