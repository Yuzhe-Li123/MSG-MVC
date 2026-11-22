import os, sys
import tempfile
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import argparse
import string 
from box import Box
import yaml
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from util import variance_scaling_init
from autoencoders import Encoder, Decoder
from generator import Generator
from cluser_layer import ClusteringLayer

class MSGMVC(nn.Module):
    def __init__ (
            self, 
            num_samples, 
            n_clusters, 
            view_shape,
            alpha = 1.0,
            encoder_dim = [500, 500, 2000],
            generator_dim = [500, 500],             
            args = None
        ):
        super().__init__()
        self.view_shape = view_shape
        self.view = len(view_shape)
        self.num_samples = num_samples
        self.n_clusters = n_clusters

        self.alpha = alpha
        # 实验中保证每个视角的embed_dims的维度相等
        self.embed_dims = args.embed_dim
        self.z_dim = self.embed_dims[0]
        self.register_buffer("unique_center", torch.zeros(self.n_clusters, self.z_dim))
        self.args = args
        decoder_dim = encoder_dim[::-1]
        self.encoders = nn.ModuleList(
            [Encoder([self.view_shape[i]] + encoder_dim + [self.embed_dims[i]]) for i in range(len(self.view_shape))]
        )
        self.decoders = nn.ModuleList(
            [Decoder([self.embed_dims[i]] + decoder_dim + [self.view_shape[i]]) for i in range(len(self.view_shape))]
        )
        self.generator = nn.ModuleList(
            [Generator([self.z_dim] + generator_dim + [self.embed_dims[i]]) for i in range(len(self.view_shape))] 
        )
        # self.generator = Generator([self.z_dim] + generator_dim + [self.z_dim]) 
        self.cluster_layers = nn.ModuleList(
            [ClusteringLayer(self.n_clusters, self.z_dim) for i in range(len(self.view_shape))]
        )
    
    def forward(self, x, is_pretrain = False):
        zis = [self.encoders[i](x[i]) for i in range(len(x))]
        reconstructed_x = [self.decoders[i](zis[i]) for i in range(len(x))]
        if is_pretrain == True:
            return reconstructed_x
        cluster_features = zis
        if self.args.normalize and getattr(self.args, "normalize_cluster_inputs", False):
            cluster_features = [F.normalize(z, dim=1) for z in zis]
        cluster_sp = [layer(z) for layer, z in zip(self.cluster_layers, cluster_features)]
        return zis, reconstructed_x, cluster_sp

    @staticmethod
    def _save_checkpoint(payload, path):
        # Publish a complete checkpoint even if training is interrupted during a write.
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(path) or ".", delete=False) as tmp:
            try:
                torch.save(payload, tmp)
                tmp.close()
                os.replace(tmp.name, path)
            finally:
                if os.path.exists(tmp.name):
                    os.unlink(tmp.name)

    def save_pretrain_model(self):
        self._save_checkpoint({
            "encoders": self.encoders.state_dict(),
            "decoders": self.decoders.state_dict(),
        }, self.args.pretrain_weights)

    def save_model(self, epoch, metrics):
        self._save_checkpoint({
            "model": self.state_dict(),
            "selection": {
                "epoch": epoch,
                "metrics": metrics,
                "normalize": self.args.normalize,
                "input_scaling": getattr(self.args, "input_scaling", "none"),
                "input_power": getattr(self.args, "input_power", 1.0),
                "raw_views": getattr(self.args, "raw_views", False),
                "loss_weights": {name: getattr(self.args, name) for name in
                                 ("dg_weight", "contrastive_weight_row", "contrastive_weight_column")},
            },
        }, self.args.weights)

    def load_pretrain_model(self, device):
        checkpoint = torch.load(self.args.pretrain_weights, map_location=device)
        self.encoders.load_state_dict(checkpoint["encoders"])
        self.decoders.load_state_dict(checkpoint["decoders"])

    def load_model(self, device):
        checkpoint = torch.load(self.args.weights, map_location=device)
        state = checkpoint["model"]
        self.has_saved_centers = "unique_center" in state
        if not self.has_saved_centers:
            state["unique_center"] = self.unique_center
        self.load_state_dict(state)
        self.eval()
        self.selection = checkpoint.get("selection", {})
        return self
