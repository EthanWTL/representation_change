#!/bin/bash
# Re-copy the core files from their working locations on the cluster into this repo, then check `git diff` and commit.
# Only the files listed here belong to the repo (no data, weights or outputs).
set -euo pipefail
cd "$(dirname "$0")"
P=/sfs/gpfs/tardis/project/sds-rise/ethan
S=$P/interaction_aware/scripts
W=$P/world_model
V=$P/interaction_aware/external/VEGA-3D

cp_to() {  # cp_to DEST_DIR SRC...
  local d=$1; shift
  mkdir -p "$d"
  for f in "$@"; do install -m 644 "$f" "$d/"; done
}

# 1. interaction
cp_to interaction/wan_probe                $S/wanfeat.py $S/run_pca.py $S/render.py
cp_to interaction/gridgrasp_data           $S/gridgrasp_v2/{sample_scenes,render_blender,pack,make_dataset,gg_xyz}.py
cp_to interaction/gridgrasp_dit            $W/model.py $W/normuon.py
cp_to interaction/gridgrasp_dit/gridgrasp  $W/gridgrasp/{README.md,gg_model.py,gg_data.py,train.py,train.sh,encode_cache.py,sample.py,infer.py,joint_eval.py}
chmod 755 interaction/gridgrasp_dit/gridgrasp/train.sh

# 2. 3D-aware
cp_to aware3d $S/feat3d/{extract,feat_graph,hssd_views,hssd_clips,prep3d,prep_real,train3d,eval3d,pnp_orient,prep4d,train4d,eval4d}.py \
              $W/dataset/hssd/render_hssd.py
ln -sfn ../interaction/wan_probe/wanfeat.py aware3d/wanfeat.py   # extract.py does `from wanfeat import ...`

# 3. 3D fusion: Wan features into a VLM (VEGA-3D)
cp_to fusion3d/vlm_vega3d               $S/understand/qa/{common,make_sims_subset,train_vsi,eval_vsi,score_vsi}.py
cp_to fusion3d/vlm_vega3d/vega3d_patch  $V/src/qwen_vl/model/generative_encoders/wan_clip_encoder.py
git -C "$V" diff -- src/qwen_vl/model/generative_encoders/builder.py > fusion3d/vlm_vega3d/vega3d_patch/builder.py.patch

echo "synced; now: git status && git diff"
