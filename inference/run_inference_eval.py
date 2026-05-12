import argparse
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d


DEFAULT_THRESHOLDS = np.array(
    [
        0.02,
        0.06,
        0.1,
        0.15,
        0.2,
        0.21,
        0.22,
        0.23,
        0.24,
        0.25,
        0.255,
        0.26,
        0.265,
        0.27,
        0.275,
        0.28,
        0.2833,
        0.2867,
        0.29,
        0.292,
        0.294,
        0.296,
        0.298,
        0.3,
        0.302,
        0.304,
        0.306,
        0.308,
        0.31,
        0.3133,
        0.3167,
        0.32,
        0.325,
        0.33,
        0.335,
        0.34,
        0.345,
        0.35,
        0.36,
        0.37,
        0.38,
        0.39,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    ],
    dtype=np.float32,
)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def get_frames(video_path: Path, width: int = 48, height: int = 27) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"scale={width}:{height}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(proc.stdout, np.uint8).reshape([-1, height, width, 3])


def get_batches(frames: np.ndarray):
    reminder = 50 - len(frames) % 50
    if reminder == 50:
        reminder = 0
    frames = np.concatenate([frames[:1]] * 25 + [frames] + [frames[-1:]] * (reminder + 25), 0)
    for i in range(0, len(frames) - 50, 50):
        yield frames[i : i + 100]


def load_checkpoint_config(checkpoint_path: Path) -> dict:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return ckpt.get("phase2_config", {})


def load_model(checkpoint_path: Path, device: str):
    from supernet_flattransf_3_8_8_8_13_12_0_16_60 import TransNetV2Supernet

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = TransNetV2Supernet().eval().to(device)
    model.load_state_dict(ckpt["net"])
    return model


def predict_video_logits(model, video_path: Path, device: str) -> np.ndarray:
    frames = get_frames(video_path)
    if len(frames) == 0:
        raise RuntimeError(f"No decoded frames: {video_path}")

    chunks = []
    with torch.no_grad():
        for batch in get_batches(frames):
            tensor = torch.from_numpy(batch.transpose((3, 0, 1, 2))[np.newaxis, ...]).float().to(device)
            out = model(tensor)
            if isinstance(out, tuple):
                out = out[0]
            chunks.append(out[0].detach().cpu().numpy()[25:75])

    logits = np.concatenate(chunks, 0)[: len(frames)]
    if logits.ndim == 1:
        logits = logits[:, np.newaxis]
    return logits.astype(np.float32)


def video_files(videos_dir: Path) -> list[Path]:
    return sorted(p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def run_video_inference(checkpoint_path: Path, videos_dir: Path, out_logits_path: Path, device: str) -> dict:
    files = video_files(videos_dir)
    if not files:
        raise FileNotFoundError(f"No video files found under {videos_dir}")

    model = load_model(checkpoint_path, device)
    logits = {}
    for index, video_path in enumerate(files, 1):
        pct = 100.0 * index / len(files)
        print(f"inference {pct:6.2f}% [{index}/{len(files)}] {video_path.name}", flush=True)
        logits[video_path.stem] = predict_video_logits(model, video_path, device)

    out_logits_path.parent.mkdir(parents=True, exist_ok=True)
    with out_logits_path.open("wb") as f:
        pickle.dump({"config": {"source": str(videos_dir)}, "logits": logits}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"logits saved -> {out_logits_path}")
    return logits


def load_logits(logits_path: Path) -> dict:
    with logits_path.open("rb") as f:
        payload = pickle.load(f)
    return payload["logits"] if isinstance(payload, dict) and "logits" in payload else payload


def clean_key(key: str) -> str:
    return str(key).split(":", 1)[-1]


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def logits_to_predictions(logits: dict, temperature: float, sigma: float) -> dict:
    pred = {}
    for key, arr in logits.items():
        probs = sigmoid_np(np.asarray(arr, dtype=np.float32) / temperature).squeeze()
        if sigma > 0:
            probs = gaussian_filter1d(probs, sigma=sigma)
        pred[clean_key(key)] = probs[:, np.newaxis].astype(np.float32)
    return pred


def predictions_to_scenes(predictions: np.ndarray) -> np.ndarray:
    predictions = np.asarray(predictions).reshape(-1)
    scenes = []
    t, t_prev, start = -1, 0, 0
    for i, t in enumerate(predictions):
        if t_prev == 1 and t == 0:
            start = i
        if t_prev == 0 and t == 1 and i != 0:
            scenes.append([start, i])
        t_prev = t
    if t == 0:
        scenes.append([start, i])
    if len(scenes) == 0:
        return np.array([[0, len(predictions) - 1]], dtype=np.int32)
    return np.array(scenes, dtype=np.int32)


def evaluate_scenes(gt_scenes: np.ndarray, pred_scenes: np.ndarray, tolerance: int = 2):
    shift = tolerance / 2
    gt_scenes = gt_scenes.astype(np.float32) + np.array([[-0.5 + shift, 0.5 - shift]])
    pred_scenes = pred_scenes.astype(np.float32) + np.array([[-0.5 + shift, 0.5 - shift]])

    gt_trans = np.stack([gt_scenes[:-1, 1], gt_scenes[1:, 0]], 1)
    pred_trans = np.stack([pred_scenes[:-1, 1], pred_scenes[1:, 0]], 1)

    i = j = tp = fp = fn = 0
    while i < len(gt_trans) or j < len(pred_trans):
        if j == len(pred_trans):
            fn += 1
            i += 1
        elif i == len(gt_trans):
            fp += 1
            j += 1
        elif pred_trans[j, 1] < gt_trans[i, 0]:
            fp += 1
            j += 1
        elif pred_trans[j, 0] > gt_trans[i, 1]:
            fn += 1
            i += 1
        else:
            tp += 1
            i += 1
            j += 1
    return tp, fp, fn


def eval_at_threshold(pred: dict, gt: dict, threshold: float) -> dict:
    tp = fp = fn = 0
    for key, scores in pred.items():
        if key not in gt:
            continue
        binary = (scores.squeeze() > threshold).astype(np.uint8)
        pred_scenes = predictions_to_scenes(binary)
        tp_i, fp_i, fn_i = evaluate_scenes(np.asarray(gt[key]), pred_scenes)
        tp += int(tp_i)
        fp += int(fp_i)
        fn += int(fn_i)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate(pred: dict, gt_path: Path, threshold: float) -> dict:
    with gt_path.open("rb") as f:
        gt = pickle.load(f)

    common_keys = sorted(set(pred) & set(gt))
    common_pred = {key: pred[key] for key in common_keys}
    common_gt = {key: gt[key] for key in common_keys}
    sweep = [eval_at_threshold(common_pred, common_gt, thr) for thr in DEFAULT_THRESHOLDS]
    best = max(sweep, key=lambda item: item["f1"])
    deploy = eval_at_threshold(common_pred, common_gt, threshold)
    return {
        "videos_evaluated": len(common_pred),
        "gt_videos": len(gt),
        "missing_prediction_keys": sorted(set(gt) - set(pred)),
        "extra_prediction_keys": sorted(set(pred) - set(gt)),
        "best_sweep": best,
        "deploy": deploy,
        "top_thresholds": sorted(sweep, key=lambda item: item["f1"], reverse=True)[:8],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AutoShot phase2 inference/evaluation.")
    parser.add_argument("--checkpoint", default="ckpt_phase2_shot_clipshots_best.pth")
    parser.add_argument("--videos-dir", default="")
    parser.add_argument("--logits-cache", default="eval_cache_shot_clipshots/shot_test_logits.pkl")
    parser.add_argument("--out-logits", default="eval_cache_shot_clipshots/inference_logits.pkl")
    parser.add_argument("--gt", default="gt_scenes_dict_baseline_v2.pickle")
    parser.add_argument("--results", default="inference_results.json")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    config = load_checkpoint_config(checkpoint_path)
    temperature = float(args.temperature if args.temperature is not None else config.get("temperature", 1.0))
    sigma = float(args.sigma if args.sigma is not None else config.get("sigma", 0.0))
    threshold = float(args.threshold if args.threshold is not None else config.get("threshold", 0.1))

    if args.videos_dir:
        logits = run_video_inference(checkpoint_path, Path(args.videos_dir), Path(args.out_logits), args.device)
        logits_source = str(Path(args.out_logits))
    else:
        logits_path = Path(args.logits_cache)
        if not logits_path.exists():
            raise FileNotFoundError(
                f"Missing logits cache: {logits_path}. Provide --videos-dir to run inference from videos."
            )
        logits = load_logits(logits_path)
        logits_source = str(logits_path)

    pred = logits_to_predictions(logits, temperature=temperature, sigma=sigma)
    result = {
        "checkpoint": str(checkpoint_path),
        "logits_source": logits_source,
        "postprocess": {
            "temperature": temperature,
            "sigma": sigma,
            "threshold": threshold,
        },
    }

    if not args.no_eval:
        result.update(evaluate(pred, Path(args.gt), threshold))

    results_path = Path(args.results)
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    if not args.no_eval:
        deploy = result["deploy"]
        best = result["best_sweep"]
        print(
            "deploy: "
            f"F1={deploy['f1']:.6f} P={deploy['precision']:.6f} R={deploy['recall']:.6f} "
            f"thr={deploy['threshold']:.4f} TP={deploy['tp']} FP={deploy['fp']} FN={deploy['fn']}"
        )
        print(
            "best sweep: "
            f"F1={best['f1']:.6f} P={best['precision']:.6f} R={best['recall']:.6f} "
            f"thr={best['threshold']:.4f} TP={best['tp']} FP={best['fp']} FN={best['fn']}"
        )
    print(f"results saved -> {results_path}")


if __name__ == "__main__":
    main()
