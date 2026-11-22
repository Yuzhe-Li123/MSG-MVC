import argparse
from contextlib import contextmanager, redirect_stdout
from itertools import product
import os
from pathlib import Path
import random
from string import Template
import sys

# cuBLAS reads this setting when CUDA is initialized.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
import yaml

from dataset import MultiViewDataset
from models.MSGMVC import MSGMVC
from trainer import Trainer, format_metrics
from tuning import DATASET_OVERRIDES


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def read_args():
    parser = argparse.ArgumentParser(description="Train or test MSGMVC")
    parser.add_argument("-d", "--dataset", default="BDGP")
    parser.add_argument("--config-path", default="./config")
    parser.add_argument("--test", action="store_true", help="Test the saved final model")
    cli = parser.parse_args()
    with (Path(cli.config_path) / f"{cli.dataset}.yaml").open(encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    # 把与原项目 config schema 之外的调优杠杆（input_scaling / input_power /
    # raw_views / normalize_cluster_inputs / ae_init / checkpoint_interval /
    # align_cluster_ids / kmeans_n_init / selection_targets_pct）从 tuning.py
    # 按数据集注入；若 yaml 里显式写了同名键，yaml 优先。
    for k, v in DATASET_OVERRIDES.get(settings['dataset'], {}).items():
        settings.setdefault(k, v)
    args = argparse.Namespace(**{
        k: Template(v).safe_substitute(settings) if isinstance(v, str) else v
        for k, v in settings.items()
    })
    args.testing = cli.test or args.testing
    return args


class Tee:
    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, text):
        self.console.write(text)
        return self.log.write(text)

    def flush(self):
        self.console.flush()
        self.log.flush()


@contextmanager
def run_log(path, log_paths):
    # A shell redirect to the dataset log must not duplicate or mix the two phases.
    redirected = any(p.exists() and os.path.samefile(sys.stdout.fileno(), p) for p in log_paths)
    with path.open("w", encoding="utf-8", buffering=1) as log:
        stream = log if redirected else Tee(sys.stdout, log)
        with redirect_stdout(stream):
            yield


def as_list(value):
    return value if isinstance(value, list) else [value]


def training_configs(args):
    rows = as_list(args.contrastive_weight_row)
    columns = as_list(args.contrastive_weight_column)
    if len(rows) == 1:
        rows = rows * len(columns)
    if len(columns) == 1:
        columns = columns * len(rows)
    if not rows or not as_list(args.dg_weight) or len(rows) != len(columns):
        raise ValueError("Specify paired row and column weights and at least one dg_weight")
    for dg, (row, column) in product(as_list(args.dg_weight), zip(rows, columns)):
        settings = vars(args).copy()
        settings.update(dg_weight=dg, contrastive_weight_row=row, contrastive_weight_column=column)
        yield argparse.Namespace(**settings)


def make_trainer(dataset, args, device):
    model = MSGMVC(len(dataset), dataset.get_num_clusters(), dataset.get_views(), args=args)
    init = getattr(args, "ae_init", "default")
    if init != "default":
        initializers = {"xavier": torch.nn.init.xavier_uniform_, "orthogonal": torch.nn.init.orthogonal_}
        initialize = initializers[init]
        for block in (*model.encoders, *model.decoders):
            for index, layer in enumerate(block.layers):
                gain = 1.0 if index == len(block.layers) - 1 else np.sqrt(2.0)
                initialize(layer.weight, gain=gain)
                torch.nn.init.zeros_(layer.bias)
    return Trainer(model.to(device), dataset, args, device)


def load_dataset(args):
    return MultiViewDataset(args.dataset, getattr(args, "input_scaling", "none"),
                            getattr(args, "input_power", 1.0), getattr(args, "raw_views", False))


def main():
    args = read_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_log = Path(f"{args.dataset}.log")
    test_log = Path(f"{args.dataset}_test.log")
    log_paths = (train_log, test_log)
    set_seed(args.seed)
    expected_labels = None
    if not args.testing:
        with run_log(train_log, log_paths):
            print(f"Training {args.dataset} on {device}")
            Path(args.save_dir).mkdir(parents=True, exist_ok=True)
            dataset = load_dataset(args)
            best_metrics = None
            for trial, config in enumerate(training_configs(args)):
                set_seed(config.seed)
                print(config)
                trainer = make_trainer(dataset, config, device)
                if trial == 0 and (config.train_ae or not Path(config.pretrain_weights).is_file()):
                    trainer.pre_train()
                    print(f"Saved pretrained model to {config.pretrain_weights}")
                else:
                    print(f"Loading pretrained model from {config.pretrain_weights}")
                    trainer.model.load_pretrain_model(device)
                # The main training RNG stream is independent of pretraining or loading.
                set_seed(config.seed)
                best_metrics, labels = trainer.train(best_metrics)
                if labels is not None:
                    expected_labels = labels
                del trainer
            print("Final:", format_metrics(best_metrics))

    with run_log(test_log, log_paths):
        print(f"Testing {args.dataset} on {device} from {args.weights}")
        if args.testing:
            dataset = load_dataset(args)
        trainer = make_trainer(dataset, args, device)
        labels, metrics = trainer.test()
        if expected_labels is not None:
            if not np.array_equal(labels, expected_labels) or metrics != best_metrics:
                raise RuntimeError("Reloaded predictions differ from the selected training checkpoint")
        print("Final:", format_metrics(metrics))


if __name__ == "__main__":
    main()
