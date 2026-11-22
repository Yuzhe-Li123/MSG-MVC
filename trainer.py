import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import Nmetrics
from loss import mimvc_loss
from util import enhance_distribution, student_distribution


METRICS = ("acc", "nmi", "ari", "pur")


def format_metrics(metrics):
    return ", ".join(f"{name.upper()}={metrics[name]:.5f}" for name in METRICS)


def is_better(candidate, previous, targets=None):
    def rank(metrics):
        passes = all(round(100 * metrics[key], 2) > target for key, target in (targets or {}).items())
        return (passes, *(metrics[key] for key in METRICS))
    return previous is None or rank(candidate) > rank(previous)


class Trainer:
    def __init__(self, model, dataset, args, device):
        self.model = model
        self.dataset = dataset
        self.args = args
        self.device = device
        self.views = model.view
        self.y_true = dataset.y.cpu().numpy()
        self.view_data = [x.to(device) for x in dataset.x]
        self.selection_targets = getattr(args, "selection_targets_pct", None)

    def batch(self, indices):
        indices = torch.as_tensor(indices, device=self.device)
        return [x.index_select(0, indices) for x in self.view_data], indices

    def loader(self, batch_size, shuffle=False):
        return DataLoader(range(len(self.dataset)), batch_size=batch_size, shuffle=shuffle,
                          collate_fn=self.batch, num_workers=0,
                          generator=torch.Generator().manual_seed(self.args.seed))

    def pre_train(self):
        loader = self.loader(self.args.pre_batch_size, shuffle=True)
        params = list(self.model.encoders.parameters()) + list(self.model.decoders.parameters())
        optimizer = torch.optim.Adam(params, lr=self.args.pre_lr)
        self.model.train()
        for epoch in range(1, self.args.pretrain_epochs + 1):
            sums = np.zeros(self.views)
            for x, _ in loader:
                optimizer.zero_grad()
                reconstructed = self.model(x, is_pretrain=True)
                losses = [F.mse_loss(output, target) for output, target in zip(reconstructed, x)]
                sum(losses).backward()
                optimizer.step()
                sums += [loss.item() for loss in losses]
            print(f"Pretrain epoch: {epoch}, loss: {(sums / len(loader)).tolist()}")
        self.model.save_pretrain_model()

    @torch.no_grad()
    def extract_features(self, normalize):
        self.model.eval()
        batches = [[] for _ in range(self.views)]
        for x, _ in self.loader(1024):
            for encoder, xi, parts in zip(self.model.encoders, x, batches):
                parts.append(encoder(xi))
        features = [torch.cat(parts) for parts in batches]
        if normalize:
            features = [F.normalize(f, dim=1) for f in features]
        return features

    def fit_centers(self, features):
        # Parallel floating-point reductions can change both KMeans labels and centers.
        with threadpool_limits(limits=1):
            clustering = KMeans(n_clusters=self.model.n_clusters, init="k-means++",
                                n_init=getattr(self.args, "kmeans_n_init", 100), random_state=self.args.seed)
            clustering.fit(features.detach().contiguous().cpu().numpy())
        return torch.from_numpy(clustering.cluster_centers_).to(self.device)

    @staticmethod
    def assignments(features, centers):
        return torch.cat([
            enhance_distribution(student_distribution(batch, centers))
            for batch in features.split(1024)
        ])

    def score(self, assignments):
        labels = assignments.argmax(dim=1).cpu().numpy()
        metrics = {k: float(getattr(Nmetrics, k)(self.y_true, labels)) for k in METRICS}
        return labels, metrics

    def match_centers(self, centers, assignments, reference):
        # KMeans IDs have no inherent ordering. Match memberships, never class labels.
        k = len(centers)
        pairs = (reference.argmax(1) * k + assignments.argmax(1)).cpu().numpy()
        overlap = np.bincount(pairs, minlength=k*k).reshape(k, k)
        _, order = linear_sum_assignment(-overlap)
        order = torch.as_tensor(order, device=centers.device)
        return centers.index_select(0, order), assignments.index_select(1, order)

    @torch.no_grad()
    def update_clusters(self, epoch, best_metrics):
        features = self.extract_features(self.args.normalize)
        fused = torch.stack(features).mean(0)
        new_centers = self.fit_centers(fused)
        targets = self.assignments(fused, new_centers)
        align = getattr(self.args, "align_cluster_ids", False)
        if epoch == 0:
            for feature, layer in zip(features, self.model.cluster_layers):
                centers = self.fit_centers(feature)
                if align:
                    centers, _ = self.match_centers(centers, self.assignments(feature, centers), targets)
                layer.clusters.copy_(centers)
        else:
            old_targets = self.assignments(fused, self.model.unique_center)
            if align:
                new_centers, targets = self.match_centers(new_centers, targets, old_targets)
        labels, metrics = self.score(targets)
        selected_centers = new_centers
        # Compare the training centers with a fresh fit on these exact encoder weights.
        if epoch > 0:
            old_labels, old_metrics = self.score(old_targets)
            if is_better(old_metrics, metrics, self.selection_targets):
                labels, metrics = old_labels, old_metrics
                selected_centers = self.model.unique_center

        winner = None
        if is_better(metrics, best_metrics, self.selection_targets):
            self.model.unique_center.copy_(selected_centers)
            self.model.save_model(epoch, metrics)
            best_metrics = metrics
            winner = labels
        # The next training interval always uses the refreshed pseudo-labels.
        self.model.unique_center.copy_(new_centers)
        return targets, best_metrics, winner

    def train(self, best_metrics=None):
        args = self.args
        check_interval = args.check_interval
        if min(args.update_interval, check_interval) < 1 or args.epochs < 0:
            raise ValueError("Intervals must be positive and epochs must be nonnegative")
        optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        loader = self.loader(args.batch_size, shuffle=True)
        targets, best_metrics, best_labels = self.update_clusters(0, best_metrics)
        for epoch in range(1, args.epochs + 1):
            self.model.train()
            sums = np.zeros(self.views)
            for x, idx in loader:
                optimizer.zero_grad()
                features, reconstructed, assignments = self.model(x)
                if args.normalize:
                    features = [F.normalize(f, dim=1) for f in features]
                z = torch.stack(features).mean(0)
                generated = [generator(z) for generator in self.model.generator]
                losses = mimvc_loss(x, z, features, reconstructed, generated,
                                    targets[idx], assignments, args)
                (sum(losses) / self.views).backward()
                optimizer.step()
                sums += [loss.item() for loss in losses]

            if epoch % args.update_interval == 0 or epoch == args.epochs:
                means = sums / len(loader)
                print(f"epoch: {epoch}")
                print(f"loss: {[float(means.mean()), *means.tolist()]}")
                targets, best_metrics, labels = self.update_clusters(epoch, best_metrics)
                if labels is not None:
                    best_labels = labels
            elif epoch % check_interval == 0:
                with torch.no_grad():
                    fused = torch.stack(self.extract_features(args.normalize)).mean(0)
                    labels, metrics = self.score(self.assignments(fused, self.model.unique_center))
                    if is_better(metrics, best_metrics, self.selection_targets):
                        self.model.save_model(epoch, metrics)
                        best_metrics, best_labels = metrics, labels
        return best_metrics, best_labels

    @torch.no_grad()
    def test(self):
        self.model.load_model(self.device)
        metadata = self.model.selection
        if metadata.get("raw_views", False) != self.dataset.raw_views:
            raise ValueError("Raw view setting differs from the selected checkpoint")
        if "input_scaling" in metadata:
            if (self.dataset.input_scaling, self.dataset.input_power) != (metadata["input_scaling"], metadata["input_power"]):
                raise ValueError("Dataset preprocessing differs from the selected checkpoint")
        normalize = metadata.get("normalize", self.args.normalize)
        fused = torch.stack(self.extract_features(normalize)).mean(0)
        if not self.model.has_saved_centers:
            # Older checkpoints did not serialize their fitted centers.
            print("Legacy checkpoint: reconstructing missing centers with seeded KMeans")
            self.model.unique_center.copy_(self.fit_centers(fused))
        if "epoch" in metadata:
            print(f"Selected epoch {metadata['epoch']}, weights {metadata['loss_weights']}")
        return self.score(self.assignments(fused, self.model.unique_center))
