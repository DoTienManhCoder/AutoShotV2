# AutoShotV2 Merged Report Bundle

This folder is the merged report bundle of:

- `C:\Users\dotie\Documents\GitHub\archive1\autoshotv2`
- `C:\Users\dotie\Documents\GitHub\archive2\autoshotv2`
- `C:\Users\dotie\Documents\GitHub\archive2\inference`

## What Was Kept

- Training code from `archive2\autoshotv2`.
- Kaggle training notes from `archive1\autoshotv2`, because that copy contains the newer `--stop-after-minutes 660` and `--no-resume` guidance.
- Kaggle notebooks from `archive2\autoshotv2`, including the extra smoke-only notebook.
- Inference/evaluation code from `archive2\inference`.

## Included Run Artifacts

This report bundle includes the source code plus the run artifacts needed to
inspect or reproduce the completed training/evaluation outputs:

- final checkpoints: `ckpt_phase2_shot_clipshots_best.pth`, `phase2_shot_clipshots_resume.pt`
- epoch checkpoints: `phase2_shot_clipshots_checkpoints/`
- train/eval result files: `phase2_shot_clipshots_results.pkl`, `phase2_eval_gt_scenes_dict_baseline_v2_results.json`
- metadata and sample caches: `shot_clipshots_trainval.pickle`, `shot_clipshots_phase2_sample_cache.pkl`, `*.parts/`
- inference artifacts under `inference/`, including SHOT, ClipShots, and BBC result JSON files
- cached logits under `eval_cache_*`

The original artifact copies are still available in the archive folders.

## Main Result Files

- `phase2_eval_gt_scenes_dict_baseline_v2_results.json`: SHOT 200-video evaluation summary.
- `phase2_shot_clipshots_results.pkl`: phase2 training result payload.
- `inference/inference_results.json`: SHOT inference/evaluation result.
- `inference/clipshot_test_inference_results.json`: ClipShots test result.
- `inference/bbc_shot_inference_results.json`: BBC result.

## Main Commands

Prepare train/validation metadata:

```powershell
python prepare_shot_clipshots_trainval.py --shot-root <DatasetShot> --clipshots-root <ClipShots> --out shot_clipshots_trainval.pickle
```

Train phase 2:

```powershell
python train_phase2_shot_clipshots.py --meta shot_clipshots_trainval.pickle --base-ckpt ckpt_0_200_0.pth
```

Run inference/evaluation:

```powershell
cd inference
python run_inference_eval.py --checkpoint ..\ckpt_phase2_shot_clipshots_best.pth --videos-dir <videos>
```
