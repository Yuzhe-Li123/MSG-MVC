"""Per-dataset tuning overrides.

这些键是在原项目 config schema 之上追加的调优杠杆，为了保持 config/*.yaml
结构与原项目一致，统一挪到本文件里维护。main.py::read_args() 加载 YAML 后
按 setdefault 注入，因此如果 config 里再次显式写了同名键，YAML 值优先。

调优白名单等价于 experiments/tune-7oYv6SMF/run4.py 里的 allowed 键集合：
  seed / normalize / input_power / input_scaling /
  update_interval / kmeans_n_init / align_cluster_ids /
  normalize_cluster_inputs / raw_views / ae_init
外加 selection_targets_pct（供 trainer.is_better 做优选）。

注意：check_interval 已回到 config/{ds}.yaml 里（原项目对应位置上的
cluster_interval 直接改名复用），不再属于本文件维护的覆盖项。

论文 Implementation details 里的 epochs/lr/batch_size/pre_batch_size/pre_lr/
pretrain_epochs/train_ae/损失权重/embed_dim 保持在 config/{ds}.yaml 里。
"""

DATASET_OVERRIDES = {
    'ALOI': dict(
        align_cluster_ids=True,
        normalize_cluster_inputs=True,
        input_scaling='center_l2',
        input_power=0.5,
        kmeans_n_init=20,
        selection_targets_pct={'acc': 82.62, 'nmi': 90.68, 'pur': 83.89},
    ),
    'AWA': dict(
        input_scaling=['l2', 'l2', 'l2', 'l2', 'l2', 'none', 'none'],
        kmeans_n_init=20,
        selection_targets_pct={'acc': 60.75, 'nmi': 69.47, 'pur': 65.96},
    ),
    'BDGP': dict(
        kmeans_n_init=150,
        align_cluster_ids=True,
        input_scaling='standard_l2',
        raw_views=True,
        input_power=0.45,
        selection_targets_pct={'acc': 99.28, 'nmi': 97.46, 'pur': 99.28},
    ),
    'Caltech-4V': dict(
        selection_targets_pct={'acc': 83.93, 'nmi': 71.58, 'pur': 83.93},
    ),
    'Caltech-5V': dict(
        align_cluster_ids=True,
        input_scaling=['l2', 'l2', 'none', 'none', 'l2'],
        selection_targets_pct={'acc': 90.86, 'nmi': 83.52, 'pur': 90.86},
    ),
    'CUB': dict(),  # 本仓库未对 CUB 调优
    'MSRC': dict(
        input_scaling=['center', 'center', 'center', 'center', 'l2'],
        kmeans_n_init=35,
        selection_targets_pct={'acc': 89.05, 'nmi': 80.18, 'pur': 89.05},
    ),
    'Scene-15': dict(
        kmeans_n_init=120,
        input_scaling=['minmax', 'minmax', 'minmax'],
        input_power=0.5,
        align_cluster_ids=True,
        selection_targets_pct={'acc': 47.74, 'nmi': 46.50, 'pur': 54.36},
    ),
    'YTF10': dict(
        input_scaling=['l2', 'l2', 'l2', 'none'],
        input_power=0.5,
        align_cluster_ids=True,
        kmeans_n_init=30,
        selection_targets_pct={'acc': 88.19, 'nmi': 86.41, 'pur': 89.24},
    ),
}
