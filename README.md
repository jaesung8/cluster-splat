# ClusterSplat

ClusterSplat finds the object described by a query in a reconstructed 3D scene.
It groups Gaussians into clusters once per scene and learns to score the clusters
for each query. The model selects one cluster for a 3D referring expression.

[Paper](https://arxiv.org/abs/2610.36462) · [Project page](https://jaesung8.github.io/clustersplat/)

## Environment

The [environment snapshot](environment.yml) lists the Python packages used
with Python 3.10 and PyTorch 2.8.0+cu128. Install PyTorch and a compatible
CUDA toolkit before building the two CUDA extensions. The rasterizer must
support language features.

```bash
deps=$(mktemp -d)
git clone https://gitlab.inria.fr/bkerbl/simple-knn.git "$deps/simple-knn"
git -C "$deps/simple-knn" checkout --detach 86710c2d4b46680c02301765dd79e465819c8f19
git clone https://github.com/heshuting555/ReferSplat.git "$deps/ReferSplat"
git -C "$deps/ReferSplat" checkout --detach b7ddd8bb8ebb67b518bcca940c93c8615b364294
rasterizer="$deps/ReferSplat/submodules/langsplat-rasterization"
python -m pip install --no-build-isolation "$deps/simple-knn" "$rasterizer"
```

If your compiler reports an undefined `uint32_t`, add `#include <cstdint>` to
`cuda_rasterizer/rasterizer_impl.h` in the rasterizer and rebuild it.
Stage 2 loads the `openai/clip-vit-base-patch32` tokenizer and text encoder
through Transformers.

## Inputs

Start with an RGB Gaussian reconstruction, images and camera transforms
(`transforms_train.json` and `transforms_test.json`). Stage 1 reads per-view
SAM masks from `language_features/<image_name>_s.npy`. Stage 2 uses the
prepared masks and descriptions in `json/train_json` and `json/test_json`.
Keep the Gaussian ordering identical across the reconstruction, cluster
labels and 3D evaluation labels. Run all commands from the repository root.

## Prepare one scene

Stage 1 learns instance features from training masks. GMDL then assigns
each Gaussian to a cluster. ScanRefer and ScanNet can share these features
and assignments for the same scene.

```bash
scene=scene0000_00
python train_instance.py --eval -s scannet_data/$scene -m outputs/geometry/$scene \
  --start_checkpoint opengs_output/${scene}_gs/chkpnt30000.pth \
  --output_path outputs/stage1 --exp_name "$scene"
python scripts/prepare_stage2_cluster_labels.py --scenes "$scene" \
  --checkpoint_template 'outputs/stage1/{scene}/checkpoint_final.pth' \
  --output_dir outputs/labels
```

## Train Stage 2

Train a separate scorer for each scene and dataset. Use a new output directory
for each run. Training evaluates the scorer every 1,000 updates and saves only
the final checkpoint at 10,000 updates. The random seed is not fixed.

```bash
scene=scene0000_00
stage1=outputs/stage1/$scene/checkpoint_final.pth
labels=outputs/labels/gmdl_feat/$scene/cluster_labels.npy
pseudo=ref_gs/pseudo_labels/$scene.ply

python train_cluster_splat.py --dataset scanrefer --source scanrefer_data/$scene \
  --stage1 "$stage1" --labels "$labels" --output outputs/scanrefer/$scene \
  --pseudo "$pseudo" --annotations ref_gs/ScanRefer_filtered.json

python train_cluster_splat.py --dataset scannet --source scannet_data/$scene \
  --stage1 "$stage1" --labels "$labels" --output outputs/scannet/$scene \
  --pseudo "$pseudo"
```

`trace.jsonl` records training loss, query coverage and evaluation metrics.
The 2D and 3D scores at each evaluation use the same weights.

## Evaluate saved weights

```bash
python train_cluster_splat.py --dataset scanrefer --source scanrefer_data/$scene \
  --checkpoint outputs/scanrefer/$scene/scanrefer_${scene}_i10000.pth \
  --output outputs/eval_scanrefer/$scene --pseudo "$pseudo" \
  --annotations ref_gs/ScanRefer_filtered.json
```

The evaluation command reads assignments from the checkpoint. Use the same
scene and dataset that produced it. ScanRefer scores the selected cluster
against the object ID for each description. ScanNet assigns each cluster
the highest-scoring of 19 class names. For prepared Ref-LERF scenes, use
`--dataset lerf` and omit `--pseudo` and `--annotations` for 2D evaluation.
