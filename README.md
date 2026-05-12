# AutoShotV2 Phase2 Report Bundle

Thư mục này là bundle báo cáo đầy đủ cho AutoShotV2: có source train, source inference/evaluation, checkpoint, cache, logit cache và các file kết quả đã chạy. Bundle được ghép từ `archive1/autoshotv2`, `archive2/autoshotv2` và `archive2/inference`.

## Mục Tiêu

AutoShotV2 dùng để phát hiện ranh giới cảnh quay trong video ngắn. Bài toán là Shot Boundary Detection: với một video đầu vào, mô hình dự đoán tại frame nào có chuyển cảnh, sau đó chuyển chuỗi dự đoán thành danh sách scene `[start_frame, end_frame]`.

Bundle này tập trung vào phase2 fine-tuning/evaluation:

- Dùng checkpoint AutoShot gốc `ckpt_0_200_0.pth` làm backbone.
- Train thêm classification head trên dữ liệu Shot train + ClipShots train.
- Cache feature/logits để resume được trên Kaggle và tránh chạy lại từ đầu.
- Tối ưu post-process bằng temperature scaling, Gaussian smoothing và threshold sweep.
- Đánh giá trên SHOT test, ClipShots test và BBC.

## Mô Hình

Model chính nằm trong:

- `supernet_flattransf_3_8_8_8_13_12_0_16_60.py`
- `linear.py`
- `train_phase2_shot_clipshots.py`

Kiến trúc dựa trên AutoShot/TransNetV2-style supernet, kết hợp 3D ConvNet và Transformer blocks để xử lý chuỗi frame video. Input video được decode bằng `ffmpeg`, resize về `48x27`, chia thành batch 100 frame với padding đầu/cuối, sau đó mô hình trả về logits theo frame.

Phase2 bổ sung head phân loại:

- `ClassificationHead`: một hidden layer `1024` chiều, dropout và hai output heads.
- Loss chính: focal loss cho boundary/one-hot targets.
- Optimizer: `ManualAdam`, viết thủ công để tránh lỗi import `torch._dynamo/onnx` trong một số môi trường Kaggle.
- Checkpoint cuối: `ckpt_phase2_shot_clipshots_best.pth`.

## Cải Tiến Trong Bản Này

- Train phase2 trên tập kết hợp `Shot train + ClipShots train` thay vì chỉ dùng checkpoint gốc.
- Có resume state: `phase2_shot_clipshots_resume.pt`.
- Có checkpoint từng epoch trong `phase2_shot_clipshots_checkpoints/`.
- Có sample cache lớn `shot_clipshots_phase2_sample_cache.pkl` và thư mục `.parts/` để resume khi Kaggle bị ngắt.
- Có eval cache `eval_cache_shot_clipshots/` để không phải chạy inference lại khi chỉ cần đánh giá.
- Có notebook Kaggle với cấu hình P100/T4, timeout an toàn và cơ chế resume.
- Có inference folder riêng cho SHOT, ClipShots và BBC.
- Có smoke test artifacts để kiểm tra nhanh pipeline.

## Dataset

### SHOT / AutoShot Dataset

SHOT là dataset video ngắn được giới thiệu trong paper AutoShot CVPRW 2023. Dataset gốc có 853 video ngắn và 11,606 annotation shot, trong đó test split có 200 video với 2,716 boundary annotation chất lượng cao.

Trong bundle này:

- `DatasetShot/train` được dùng cho train/validation.
- `DatasetShot/test` được giữ riêng để final test.
- Ground truth SHOT test đã có trong `gt_scenes_dict_baseline_v2.pickle`.

### ClipShots

ClipShots được dùng để tăng độ đa dạng dữ liệu khi train phase2:

- `ClipShots/train` được đưa vào training pool.
- `ClipShots/test` không đưa vào train, dùng cho evaluation riêng.
- Ground truth inference nằm trong `inference/clipshots_test_gt_scenes.pickle`.

### BBC

BBC được dùng để kiểm tra khả năng generalize trên dataset khác:

- Ground truth nằm trong `inference/bbc_shots_gt_scenes.pickle`.
- Kết quả đã chạy nằm trong `inference/bbc_shot_inference_results.json`.

## Cấu Trúc Quan Trọng

```text
.
├── train_phase2_shot_clipshots.py              # Train phase2
├── prepare_shot_clipshots_trainval.py          # Chuẩn bị metadata train/val
├── supernet_flattransf_3_8_8_8_13_12_0_16_60.py # Model definition
├── utils.py                                    # Evaluation + scene conversion utils
├── ckpt_0_200_0.pth                            # Checkpoint gốc
├── ckpt_phase2_shot_clipshots_best.pth         # Checkpoint phase2 tốt nhất
├── phase2_shot_clipshots_results.pkl           # Kết quả train phase2
├── phase2_eval_gt_scenes_dict_baseline_v2_results.json
├── phase2_shot_clipshots_checkpoints/          # Checkpoint từng epoch
├── eval_cache_shot_clipshots/                  # Cached logits SHOT val/test
├── shot_clipshots_phase2_sample_cache.pkl      # Feature/sample cache
├── KAGGLE_AUTOSHOT_PHASE2.md                   # Ghi chú chạy Kaggle
└── inference/
    ├── run_inference_eval.py                   # Script inference/eval
    ├── inference_results.json                  # SHOT result
    ├── shot_test_inference_results.json        # SHOT result copy
    ├── clipshot_test_inference_results.json    # ClipShots result
    ├── bbc_shot_inference_results.json         # BBC result
    ├── eval_cache_shot_clipshots/
    ├── eval_cache_clipshots/
    └── eval_cache_bbc/
```

## Kết Quả Đã Chạy

Các kết quả dưới đây đã được đọc trực tiếp từ artifact trong bundle.

| Dataset | Videos | Threshold | F1 | Precision | Recall | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SHOT test | 200 | 0.10 | 0.8545 | 0.8557 | 0.8533 | 2147 | 362 | 369 |
| ClipShots test | 500 | 0.15 best sweep | 0.7557 | 0.7127 | 0.8041 | 5797 | 2337 | 1412 |
| ClipShots deploy | 500 | 0.10 | 0.7530 | 0.6662 | 0.8659 | 6242 | 3128 | 967 |
| BBC | 11 | 0.10 | 0.9656 | 0.9750 | 0.9564 | 4633 | 119 | 211 |

Post-process chính:

- temperature: `0.38780461844336944`
- Gaussian sigma: `2.0`
- deploy threshold: `0.1`

Train result trong `phase2_shot_clipshots_results.pkl`:

- Validation no-temperature F1: `0.7986`
- Validation with temperature F1: `0.8400`
- Sample count: `365,963`
- One-hot positive rate: `0.0729`
- Boundary positive rate: `0.2169`

## Cài Đặt

Python dependencies tối thiểu:

```powershell
pip install -r requirements.txt
```

Ngoài Python packages, cần có `ffmpeg` command-line tool nếu chạy inference trực tiếp từ video.

## Chuẩn Bị Metadata Train

```powershell
python prepare_shot_clipshots_trainval.py `
  --shot-root <DatasetShot> `
  --clipshots-root <ClipShots> `
  --out shot_clipshots_trainval.pickle `
  --val-ratio 0.10 `
  --max-val-videos 200
```

Output chính:

- `shot_clipshots_trainval.pickle`

## Train Phase2

Chạy train đầy đủ:

```powershell
python train_phase2_shot_clipshots.py `
  --meta shot_clipshots_trainval.pickle `
  --base-ckpt ckpt_0_200_0.pth `
  --sample-cache shot_clipshots_phase2_sample_cache.pkl `
  --resume-state phase2_shot_clipshots_resume.pt `
  --checkpoint-dir phase2_shot_clipshots_checkpoints `
  --out-ckpt ckpt_phase2_shot_clipshots_best.pth `
  --results phase2_shot_clipshots_results.pkl `
  --eval-cache-dir eval_cache_shot_clipshots `
  --epochs 20 `
  --batch-size 512 `
  --max-samples-per-video 160 `
  --save-every-videos 25 `
  --save-every-epochs 1 `
  --log-every-batches 100 `
  --stop-after-minutes 660 `
  --no-resume
```

Ghi chú Kaggle chi tiết nằm trong `KAGGLE_AUTOSHOT_PHASE2.md`.

## Inference Và Evaluation

Chạy lại evaluation SHOT từ cached logits:

```powershell
cd inference
python run_inference_eval.py
```

Chạy inference từ video mới:

```powershell
cd inference
python run_inference_eval.py `
  --checkpoint ckpt_phase2_shot_clipshots_best.pth `
  --videos-dir <folder_video> `
  --out-logits eval_cache_custom/inference_logits.pkl `
  --results custom_inference_results.json
```

Nếu có ground truth để eval, truyền thêm:

```powershell
python run_inference_eval.py `
  --checkpoint ckpt_phase2_shot_clipshots_best.pth `
  --videos-dir <folder_video> `
  --gt <gt_scenes.pickle> `
  --results custom_eval_results.json
```

Tên file video phải khớp key ground truth. Ví dụ `31602670982.mp4` tương ứng key `31602670982`.

## Artifact Và Dung Lượng

Bundle hiện bao gồm cả source và artifact đã chạy, dung lượng khoảng `8.7 GB`. Các file nặng nhất là:

- `shot_clipshots_phase2_sample_cache.pkl`
- `shot_clipshots_phase2_sample_cache.pkl.parts/`
- `phase2_shot_clipshots_checkpoints/`
- checkpoint `.pth`/`.pt`
- cached logits trong `eval_cache_*`

Nếu cần bản source-only để nộp code nhẹ hơn, có thể bỏ các nhóm artifact này và giữ lại script `.py`, notebook, `README.md`, `KAGGLE_AUTOSHOT_PHASE2.md`, `MERGE_NOTES.md`, `requirements.txt`.

## Nguồn Gốc AutoShot

Repo/paper gốc:

- AutoShot: A Short Video Dataset and State-of-the-Art Shot Boundary Detection, CVPRW 2023
- Paper/source: https://github.com/wentaozhu/AutoShot

Citation:

```bibtex
@inproceedings{zhuautoshot,
  title={AutoShot: A Short Video Dataset and State-of-the-Art Shot Boundary Detection},
  author={Zhu, Wentao and Huang, Yufang and Xie, Xiufeng and Liu, Wenxian and Deng, Jincan and Zhang, Debing and Wang, Zhangyang and Liu, Ji},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  year={2023}
}
```
