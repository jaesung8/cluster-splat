import torch
import numpy as np
from utils.general_utils import inverse_sigmoid
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation

from .cross_attention import MLP1, SelfAttention, BiDirectionalCrossAttention, PositionEmbeddingSine


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree: int, cluster_feat_dim: int = 64):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        from transformers import CLIPTokenizer, CLIPTextModel

        self.text_encoder = "clip"
        self.text_model_name = "openai/clip-vit-base-patch32"
        self.tokenizer = CLIPTokenizer.from_pretrained(self.text_model_name)
        self.model = CLIPTextModel.from_pretrained(self.text_model_name).to("cuda").eval()
        self.model.requires_grad_(False)
        self.text_feature_dim = self.model.config.hidden_size

        self.cluster_feat_dim = cluster_feat_dim
        self.mlp1 = MLP1(self.text_feature_dim, self.cluster_feat_dim).to("cuda")

        # Instance feature learning (from OpenGaussian)
        self._ins_feat = torch.empty(0)     # Continuous instance features
        self._cluster_ids = torch.empty(0)  # Cluster assignment for each Gaussian
        self.cluster_features = None        # High-dimensional features per cluster

        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.spatial_lr_scale = 0

        self.setup_functions()

        self.cluster_self_attention = SelfAttention(self.cluster_feat_dim).to("cuda")
        self.position_embedding = PositionEmbeddingSine(self.cluster_feat_dim).to("cuda")
        self.cross_attention = BiDirectionalCrossAttention(self.cluster_feat_dim).to("cuda")

    def get_text(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True).to("cuda")
        with torch.no_grad():
            hidden = self.model(**inputs).last_hidden_state
            lengths = inputs["attention_mask"].sum(dim=1)
            positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
            content_mask = (positions > 0) & (positions < (lengths - 1).unsqueeze(1))
            token_features = hidden[:, 1:-1, :]
            return token_features * content_mask[:, 1:-1].unsqueeze(-1).to(token_features.dtype)

    def train(self):
        self.mlp1.train()
        self.cluster_self_attention.train()
        self.cross_attention.train()
        return self

    def eval(self):
        self.mlp1.eval()
        self.cluster_self_attention.eval()
        self.cross_attention.eval()
        return self

    def load_cross_attention_state_dict(self, state_dict):
        return self.cross_attention.load_state_dict(state_dict)

    def load_position_embedding_state_dict(self, state_dict):
        return self.position_embedding.load_state_dict(state_dict)

    def load_soft_cluster_checkpoint(self, checkpoint_data: dict, verbose: bool = True):
        """
        Load attention modules and cluster features from a soft cluster checkpoint.

        Args:
            checkpoint_data: Dictionary loaded from checkpoint file
            verbose: Print loading status messages

        Returns:
            ins_feat: Instance features from checkpoint (or None if not present)
        """
        # Load cluster_features
        if 'cluster_features' in checkpoint_data:
            self.cluster_features = checkpoint_data['cluster_features'].cuda()
            if verbose:
                print(f"  ✓ Loaded cluster_features: {self.cluster_features.shape}")

        # Load attention module state dicts
        module_keys = [
            ('mlp1_state_dict', self.mlp1, 'mlp1'),
            ('cluster_self_attention_state_dict', self.cluster_self_attention, 'cluster_self_attention'),
        ]

        for key, module, name in module_keys:
            if key in checkpoint_data:
                module.load_state_dict(checkpoint_data[key])
                if verbose:
                    print(f"  ✓ Loaded {name}")
        if 'position_embedding_state_dict' in checkpoint_data:
            self.load_position_embedding_state_dict(
                checkpoint_data['position_embedding_state_dict']
            )
            if verbose:
                print(f"  ✓ Loaded position_embedding")
        if 'cross_attention_state_dict' in checkpoint_data:
            self.load_cross_attention_state_dict(checkpoint_data['cross_attention_state_dict'])
            if verbose:
                print(f"  ✓ Loaded cross_attention")

        # Return ins_feat if available
        if 'ins_feat' in checkpoint_data:
            ins_feat = checkpoint_data['ins_feat']
            if verbose:
                print(f"  ✓ Loaded ins_feat: {ins_feat.shape}")
            return ins_feat
        return None


    def capture(self):
        return (
            self.active_sh_degree, self._xyz, self._features_dc, self._features_rest,
            self._scaling, self._rotation, self._opacity, self._ins_feat,
            self._cluster_ids, self.cluster_features, self.max_radii2D,
            self.xyz_gradient_accum, self.denom, self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )

    def restore(self, model_args, training_args, mode='train'):
        if len(model_args) == 24:
            (
                self.active_sh_degree,
                self._xyz,
                self._features_dc,
                self._features_rest,
                self._scaling,
                self._rotation,
                self._opacity,
                _unused_language_features,
                self._ins_feat,
                self._cluster_ids,
                self.cluster_features,
                self.max_radii2D,
                xyz_gradient_accum,
                denom,
                _optimizer_state,
                self.spatial_lr_scale,
                mlp1_params,
                _mlp2_params,
                _mlp3_params,
                cross_attention_params,
                _text_self_attention_params,
                cluster_self_attention_params,
                position_embedding_params,
                _fused_cross_attention_params,
            ) = model_args
            self.mlp1.load_state_dict(mlp1_params)
            self.load_cross_attention_state_dict(cross_attention_params)
            self.cluster_self_attention.load_state_dict(cluster_self_attention_params)
            self.load_position_embedding_state_dict(position_embedding_params)
        elif len(model_args) in (14, 15):
            # The shorter Stage 1 tuple omits the Stage 2 cluster features.
            (self.active_sh_degree, self._xyz, self._features_dc, self._features_rest,
             self._scaling, self._rotation, self._opacity, self._ins_feat,
             stored_ids, *features, self.max_radii2D, xyz_gradient_accum,
             denom, _optimizer_state, self.spatial_lr_scale) = model_args
            self.cluster_features = features[0] if features else None
            # Some upstream checkpoints store a floating-point codebook here.
            # The fixed GMDL labels are supplied separately to the scoring head.
            self._cluster_ids = (
                torch.zeros(len(self._xyz), dtype=torch.long, device=self._xyz.device)
                if stored_ids.is_floating_point() else stored_ids
            )
        elif len(model_args) == 12:
            # A pretrained RGB Gaussian has no instance features yet.
            (self.active_sh_degree, self._xyz, self._features_dc, self._features_rest,
             self._scaling, self._rotation, self._opacity, self.max_radii2D,
             xyz_gradient_accum, denom, _optimizer_state, self.spatial_lr_scale) = model_args
            self._ins_feat = nn.Parameter(torch.rand(
                len(self._xyz), training_args.ins_feat_dim, device=self._xyz.device
            ))
            self._cluster_ids = torch.zeros(len(self._xyz), dtype=torch.long, device=self._xyz.device)
        else:
            raise ValueError(f"Unsupported Gaussian checkpoint layout with {len(model_args)} entries")

        if mode == 'train':
            self.training_setup(training_args)
            self.xyz_gradient_accum = xyz_gradient_accum
            self.denom = denom


    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_ins_feat(self):
        """Get instance features (normalized)"""
        if len(self._ins_feat) == 0:
            return None
        ins_feat = torch.nn.functional.normalize(self._ins_feat, dim=1)
        return ins_feat

    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))


        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))

        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def training_setup(self, training_args):
        """Stage 1 learns instance features. Stage 2 builds its own optimizer."""
        for tensor in (self._xyz, self._features_dc, self._features_rest,
                       self._scaling, self._rotation, self._opacity):
            tensor.requires_grad_(False)
        if len(self._ins_feat) != len(self._xyz):
            raise ValueError("Each Gaussian must have one instance feature vector")
        self.optimizer = torch.optim.Adam(
            [self._ins_feat], lr=training_args.ins_feat_lr, eps=1e-15
        )

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def load_ply(self, path):
        plydata = PlyData.read(path)
        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))
        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        print(self._xyz.shape[0])
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree
