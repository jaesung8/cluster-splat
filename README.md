<h1 align="center">ClusterSplat</h1>

<p align="center">
  <strong>Semantic Cluster Selection for 3D Visual Grounding in Gaussian Splatting</strong><br>
  <strong>NeurIPS 2026 Spotlight</strong>
</p>

<p align="center">
  <a href="https://jaesung8.github.io/">Jaesung Lee</a>, Hyeontaek Hwang, Gabriel Manalu, Daeyoung Kim<br>
  School of Computing, KAIST
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.36462"><strong>Paper</strong></a> &nbsp; / &nbsp;
  <a href="https://jaesung8.github.io/clustersplat/"><strong>Project page</strong></a> &nbsp; / &nbsp;
  <a href="https://jaesung8.github.io/clustersplat/#explore"><strong>Interactive examples</strong></a> &nbsp; / &nbsp;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

<p align="center">
  <em>“This is a rectangular trash can. It is <strong>to the right of another trash can</strong>.”</em>
</p>

<p align="center">
  <img width="32%" src="https://jaesung8.github.io/clustersplat/static/examples/scenes/scene0140_00/black-bin/view-1-rgb.webp" alt="Two rectangular trash cans side by side beneath a window">
  <img width="32%" src="https://jaesung8.github.io/clustersplat/static/examples/scenes/scene0140_00/black-bin/view-1-highlight.webp" alt="ClusterSplat highlights only the right-hand trash can in orange">
  <img width="32%" src="https://jaesung8.github.io/clustersplat/static/examples/scenes/scene0140_00/black-bin/view-3-highlight.webp" alt="A wider view shows the same trash can highlighted beside the other bin">
  <br>
  <em>ScanRefer</em> &nbsp; The orange overlay shows the same 3D cluster from two viewpoints.
</p>

ClusterSplat locates objects in scenes reconstructed with 3D Gaussian Splatting.
It groups Gaussians into clusters once per scene, then ranks the clusters for each
text query. The **highest-scoring cluster** identifies the object in 3D.
Rendering the cluster scores gives a **2D mask** from any camera view.

[Installation](#installation) · [Scene data](#scene-data) · [Training](#training) · [Evaluation](#evaluation) · [Other datasets](#other-datasets)

## Installation

Use Linux with an NVIDIA GPU, a C++ compiler and the CUDA toolkit (`nvcc`).
The commands below use Python 3.10, PyTorch 2.8 and CUDA 12.8.
The Python dependencies are also listed in [environment.yml](environment.yml).

```bash
git clone https://github.com/jaesung8/cluster-splat.git
cd cluster-splat
python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.1.2 pillow==11.0.0 plyfile==1.1.2 tqdm==4.67.1 \
  transformers==4.57.1 ninja packaging setuptools==70.2.0 wheel
```

<details>
<summary><strong>Build both required CUDA extensions</strong></summary>

In the same environment, install `simple_knn` and
[ReferSplat's rasterizer](https://github.com/heshuting555/ReferSplat/tree/b7ddd8bb8ebb67b518bcca940c93c8615b364294/submodules/langsplat-rasterization)
to render language features. The `sed` command adds a missing C++ header to
the temporary copy of the rasterizer before compilation.

```bash
deps=$(mktemp -d)
git clone https://gitlab.inria.fr/bkerbl/simple-knn.git "$deps/simple-knn"
git -C "$deps/simple-knn" checkout --detach 86710c2d4b46680c02301765dd79e465819c8f19
git clone https://github.com/heshuting555/ReferSplat.git "$deps/ReferSplat"
git -C "$deps/ReferSplat" checkout --detach b7ddd8bb8ebb67b518bcca940c93c8615b364294
rasterizer="$deps/ReferSplat/submodules/langsplat-rasterization"
sed -i '/^#include <iostream>/a #include <cstdint>' \
  "$rasterizer/cuda_rasterizer/rasterizer_impl.h"
python -m pip install --no-build-isolation "$deps/simple-knn" "$rasterizer"
```

Check that Python can load the compiled extensions.

```bash
python -c "import torch, simple_knn._C, diff_gaussian_rasterization"
```

</details>

## Scene data

The walkthrough uses **ScanRefer** scene `scene0000_00`. You need an RGB Gaussian
checkpoint, images with camera poses, masks and annotations. The repository
does not include datasets or pretrained checkpoints.

```text
opengs_output/scene0000_00_gs/chkpnt30000.pth   # RGB reconstruction
scannet_data/scene0000_00/                      # Stage 1
    images/
    points3d.ply
    transforms_train.json
    transforms_test.json
    language_features/<image_stem>_s.npy        # SAM masks per training view
scanrefer_data/scene0000_00/                    # Stage 2
    images/
    points3d.ply
    transforms_train.json
    transforms_test.json
    json/train_json/                            # Training descriptions
    pseudo_gt_mask/                             # Training masks
    json/test_json/                             # Held-out descriptions
    gt_mask/                                    # Held-out masks
ref_gs/ScanRefer_filtered.json                  # Descriptions and object IDs
ref_gs/pseudo_labels/scene0000_00.ply           # One label per Gaussian
```

Stage 1 expects a Segment Anything (SAM) mask array of shape `[levels, height, width]`
for each training view. For 3D evaluation, supply a PLY with one vertex per Gaussian.
ScanRefer reads the `object_id` field and ScanNet reads `label`.
**Keep the Gaussian order identical** in the reconstruction, cluster assignments and label PLY.

## Training

Run the following blocks in the same shell from the repository root.
The first model initialization loads [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
through Transformers.

### 1. Learn instance features

Stage 1 uses masks from multiple views to learn which Gaussians belong to the same object.
It runs for 20,000 iterations by default.

```bash
scene=scene0000_00
python train_instance.py --eval \
  -s "scannet_data/$scene" -m "outputs/geometry/$scene" \
  --start_checkpoint "opengs_output/${scene}_gs/chkpnt30000.pth" \
  --output_path outputs/stage1 --exp_name "$scene"
```

### 2. Build scene clusters

The clustering step merges neighboring groups of Gaussians when doing so
shortens the description of their learned features. This lets the number of
clusters vary by scene. ScanRefer and ScanNet can share the assignments.

```bash
python scripts/prepare_stage2_cluster_labels.py --scenes "$scene" \
  --checkpoint_template 'outputs/stage1/{scene}/checkpoint_final.pth' \
  --output_dir outputs/labels
```

### 3. Train the ScanRefer scorer

Stage 2 learns to rank the fixed clusters for each description.
Train a separate scorer for each scene and dataset. Use a new `--output` directory for each run.

```bash
stage1="outputs/stage1/$scene/checkpoint_final.pth"
labels="outputs/labels/gmdl_feat/$scene/cluster_labels.npy"
pseudo="ref_gs/pseudo_labels/$scene.ply"

python train_cluster_splat.py --dataset scanrefer \
  --source "scanrefer_data/$scene" --stage1 "$stage1" --labels "$labels" \
  --pseudo "$pseudo" --annotations ref_gs/ScanRefer_filtered.json \
  --output "outputs/scanrefer/$scene"
```

Training logs loss, query coverage and evaluation metrics in `trace.jsonl`.
It evaluates every 1,000 updates and saves only the **10,000-step checkpoint**.
The random seed is not fixed.

## Evaluation

Use the same scene and dataset as in training. The Stage 2 checkpoint includes
the cluster assignments. Choose a fresh output directory for each evaluation.

```bash
scene=scene0000_00
python train_cluster_splat.py --dataset scanrefer \
  --source "scanrefer_data/$scene" \
  --checkpoint "outputs/scanrefer/$scene/scanrefer_${scene}_i10000.pth" \
  --pseudo "ref_gs/pseudo_labels/$scene.ply" \
  --annotations ref_gs/ScanRefer_filtered.json \
  --output "outputs/eval_scanrefer/$scene"
```

Read the `eval` entry in `outputs/eval_scanrefer/scene0000_00/trace.jsonl`.
`2d_miou` measures mask overlap in held-out views. `3d_miou` measures overlap
between the selected Gaussians and those labeled with the target object ID.
Both are fractions between 0 and 1.

## Other datasets

<details>
<summary><strong>ScanNet v2</strong> — class-name queries</summary>

Reuse the Stage 1 checkpoint and cluster assignments for the same scene.
For Stage 2, also provide class-name annotations and masks under `scannet_data/<scene>/`.

```text
scannet_data/scene0000_00/
    json/train_json/
    pseudo_gt_mask/
    json/test_json/
    gt_mask/
```

ScanNet scores 19 class names for each cluster and reads the `label` field
from the per-Gaussian PLY.

```bash
scene=scene0000_00
python train_cluster_splat.py --dataset scannet \
  --source "scannet_data/$scene" \
  --stage1 "outputs/stage1/$scene/checkpoint_final.pth" \
  --labels "outputs/labels/gmdl_feat/$scene/cluster_labels.npy" \
  --pseudo "ref_gs/pseudo_labels/$scene.ply" \
  --output "outputs/scannet/$scene"
```

</details>

<details>
<summary><strong>Ref-LERF</strong> — referring expressions in small scenes</summary>

For a prepared Ref-LERF scene, use `--dataset lerf` and point `--source` to its
scene directory. Use that scene's own features and cluster assignments.
Evaluation measures 2D mask overlap only. Omit `--pseudo` and `--annotations`.

</details>

## Citation

```bibtex
@inproceedings{lee2026clustersplat,
  title     = {{ClusterSplat}: Semantic Cluster Selection for {3D} Visual Grounding in Gaussian Splatting},
  author    = {Lee, Jaesung and Hwang, Hyeontaek and Manalu, Gabriel and Kim, Daeyoung},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2610.36462}
}
```

## Acknowledgments

Our implementation builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[OpenGaussian](https://github.com/yanmin-wu/OpenGaussian) and [ReferSplat](https://github.com/heshuting555/ReferSplat).

## Third-party licenses

Code adapted from 3D Gaussian Splatting and OpenGaussian is subject to the
[Gaussian-Splatting License](LICENSE.md). The COLMAP routines in
[`scene/colmap_loader.py`](scene/colmap_loader.py) retain the
[COLMAP BSD license](LICENSES/COLMAP.txt). The PlenOctree notice is included in
[`utils/sh_utils.py`](utils/sh_utils.py).
