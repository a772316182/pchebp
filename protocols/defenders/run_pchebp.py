import argparse
import os
import sys

import torch
import torch_geometric
from loguru import logger
from torch.utils.data import DataLoader

torch_geometric.seed_everything(0)
project_root_path = os.path.dirname(os.path.abspath(__file__))
while True:
    parent_path = os.path.dirname(project_root_path)
    basename = os.path.basename(project_root_path)
    print("project root path: ", project_root_path)
    if basename == "pchebp" or project_root_path == "/":
        break
    project_root_path = parent_path
print("auto detect project root path: ", project_root_path)
sys.path.append(project_root_path)
sys.path.append(os.path.join(project_root_path, "src"))

if __name__ == "__main__":
    from src.models.trainer import load_model
    from src.utils.auto_gpu_chose import AutoGPUChoseManager
    from src.datasets.attacked_data import AttackedData
    from src.defenders.pchebp.starter import start_pchebp_purifier

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attacker",
        type=str,
        default="eidos",
        help="attacker name",
        choices=["gsda", "eidos", "geoa3", "hit_adv", "si_adv"],
    )
    parser.add_argument(
        "--model",
        type=str,
        default="pointnet",
        help="model name",
        choices=["pointnet", "dgcnn", "pct", "curvenet", "pointnet2"],
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="ShapeNetPart",
        help="dataset name",
        choices=["ModelNet40", "ShapeNetPart"],
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="batch size in training"
    )
    parser.add_argument(
        "--filter_name", type=str, default="mexicanhat", help="filter name",
        choices=["meyer", "heat", "mexicanhat"],
    )
    parser.add_argument(
        "--k_neighbors", type=int, default=20, help="k neighbors for knn graph"
    )
    parser.add_argument(
        "--num_wavelets", type=int, default=12, help="number of wavelets"
    )
    parser.add_argument(
        "--min_order", type=int, default=2, help="min order of wavelet"
    )
    parser.add_argument(
        "--max_order", type=int, default=5, help="max order of wavelet"
    )
    args = parser.parse_args()

    args.dataset = args.dataset.lower()
    args.model = args.model.lower()

    device = (
        f"cuda:{AutoGPUChoseManager().auto_choice()}"
        if torch.cuda.is_available()
        else "cpu"
    )
    data_root = os.path.join(project_root_path, "data")
    ckpt_root = os.path.join(project_root_path, "ckpt")

    model = load_model(
        device,
        args.model,
        args.dataset,
        ckpt_root,
    )
    model.eval()

    attacked_data = torch.load(
        f"{project_root_path}/attacked_data/{args.attacker}/{args.dataset}_{args.model}_res.pt",
        map_location=device,
    )
    attack_loader = DataLoader(
        AttackedData(attacked_data),
        batch_size=args.batch_size,
        shuffle=False,
    )

    purified_acc = start_pchebp_purifier(
        args=args,
        loader=attack_loader,
        device=device,
        model=model,
        use_sor=True,
        break_on=100,
        k_neighbors=args.k_neighbors,
        num_wavelets=args.num_wavelets,
        min_order=args.min_order,
        max_order=args.max_order,
        filter_name=args.filter_name,
        return_purified_data=False
    )

    def_acc = round(purified_acc["acc"] * 100, 2)

    logger.info(f"{args.attacker} {args.model} {args.dataset}")
    logger.info(f"pchebp def result: {def_acc}")

