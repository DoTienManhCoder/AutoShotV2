# AutoShot Phase2 Inference Folder

Run from this folder:

```powershell
python run_inference_eval.py
```

The default command evaluates the included cached SHOT logits against the
included ground truth file.

To run inference again from videos, put videos anywhere and pass the folder:

```powershell
python run_inference_eval.py --videos-dir .\videos
```

For evaluation, video file stems must match the ground-truth keys, for example
`31602670982.mp4` maps to key `31602670982`.

Files kept here:

- `supernet_flattransf_3_8_8_8_13_12_0_16_60.py`: model definition.
- `linear.py`: model helper layer.
- `run_inference_eval.py`: main inference/evaluation command.

Generated files included for cached evaluation:

- `ckpt_phase2_shot_clipshots_best.pth`: final model checkpoint.
- `gt_scenes_dict_baseline_v2.pickle`: ground truth for evaluation.
- `eval_cache_shot_clipshots/shot_test_logits.pkl`: cached logits for the 200-video test set.

Runtime dependencies: Python, PyTorch, NumPy, SciPy, einops, and the `ffmpeg`
command-line tool when using `--videos-dir`.
