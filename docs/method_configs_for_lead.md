# Cấu hình các phương pháp đề xuất (gửi lead)

Nguồn: `configs/*.yaml`, `src/training/adversary.py`, `src/training/erasing.py`, `src/training/trainer.py`, và `config.json` ghi trong từng run thật trên HPC (`experiments/runs/<run>/config.json`).
Mọi run dùng chung baseline: EfficientNet-B0 pretrained, ảnh 224x224, batch 16, AdamW (lr 1e-4, weight decay 1e-4), cosine, 30 epoch, early stopping patience 7, seed 42, flip ngang + xoay 10 độ. Chỉ khác đúng phần phương pháp.

## 1. DANN: trọng số loss và lịch (schedule)

Cấu hình (`configs/adversarial.yaml`, khối `adversarial`):

```yaml
adversarial:
  enabled: true
  targets: [variety, age_bin]   # target có dưới 2 giá trị trong tập train thì bị bỏ qua
  weight: 0.3                   # cường độ đảo gradient tối đa (tăng dần 0 -> weight)
  hidden: 256
```

Cách hoạt động:

- Đầu phụ (adversary) đọc vector đặc trưng 1280 chiều sau `avgpool`. Mỗi target có một đầu riêng: `Linear(1280, 256) -> ReLU -> Linear(256, số giá trị)`.
- Giữa backbone và đầu phụ có lớp đảo gradient (gradient reversal): đầu phụ học đoán giống/tuổi, còn backbone nhận gradient ngược dấu để làm thông tin đó khó đoán.
- Loss tổng = cross-entropy bệnh + tổng cross-entropy của các đầu phụ. **Hệ số lambda nằm trong lớp đảo gradient** (backbone nhận `-lambda * gradient`), còn đầu phụ luôn học với trọng số đầy đủ.
- Tuổi chia 4 nhóm: `<=50`, `51-60`, `61-70`, `>=71`. Giống dùng nguyên giá trị.

Lịch lambda theo chuẩn DANN (Ganin et al. 2016), cập nhật mỗi epoch:

```
p      = (epoch - 1) / (epochs - 1)          # epochs = 30
lambda = weight * (2 / (1 + exp(-10 * p)) - 1)
```

| Tiến độ p | 0 | 0,1 | 0,2 | 0,3 | 0,5 | 1,0 |
|---|---|---|---|---|---|---|
| lambda (weight 0,3) | 0 | 0,14 | 0,23 | 0,27 | 0,30 | 0,30 |

Lưu ý:
- `p` tính theo tổng 30 epoch, không phụ thuộc early stopping.
- Đầu phụ có optimizer và scheduler riêng, cùng cấu hình với model chính (AdamW lr 1e-4, weight decay 1e-4, cosine).
- Loss bệnh được log vẫn là cross-entropy thuần nên so sánh được với baseline.
- Trên split `variety` target `variety` bị bỏ vì tập huấn luyện chỉ có một giống, nên DANN chỉ chạy trên `age_old` và `age_young`.
- Weight 0,3 và hidden 256 là giá trị chọn trước, **chưa tinh chỉnh**.

## 2. Chiến lược chọn vùng xóa của Grad-CAM Erasing

Cấu hình (`configs/proposed_method.yaml`, khối `augmentation`):

```yaml
augmentation:
  method: cam        # cam | random | none
  p: 0.5             # tỉ lệ ảnh bị xóa trong mỗi batch
  area_min: 0.03     # diện tích xóa, tỉ lệ so với ảnh, lấy đều trong [min, max]
  area_max: 0.12
```

Chọn vùng xóa (`BatchEraser`, mode `cam`), chỉ áp dụng lúc huấn luyện, sau khi batch đã qua flip và xoay:

1. Mỗi ảnh được chọn xóa với xác suất `p = 0,5`.
2. Với ảnh được chọn, lấy diện tích `a` ngẫu nhiên đều trong [0,03; 0,12] của diện tích ảnh.
3. Tính Grad-CAM của **lớp đúng (nhãn thật)** bằng model hiện tại ở chế độ `eval`, lấy từ lớp cuối `model.features[-1]`, trọng số là trung bình gradient theo không gian, ReLU, rồi nội suy bilinear lên kích thước ảnh.
4. Xóa **các pixel nóng nhất** theo CAM, đúng `a * H * W` pixel. Vùng xóa **không phải hình vuông** mà là tập pixel nóng nhất (có thể rời rạc).
5. Pixel bị xóa gán bằng 0 sau chuẩn hóa, tức màu trung bình ImageNet. Các phép đánh giá che bằng bản làm mờ của chính ảnh, nên màu điền lúc huấn luyện khác màu điền lúc đo.

Lưu ý:
- CAM được tính lại ở **mỗi batch** bằng trọng số model tại thời điểm đó, không có giai đoạn khởi động (warm-up). Ở epoch đầu, đầu phân loại còn mới nên CAM chưa đáng tin; phần này chưa được thử riêng.
- Chỉ dùng ảnh và nhãn, không dùng metadata.
- Diện tích và `p` là giá trị chọn trước, chưa tinh chỉnh.

## 3. Cấu hình Random Erasing (đối chứng)

Dùng chung file `configs/proposed_method.yaml`, chỉ đổi `method`:

```yaml
augmentation:
  method: random
  p: 0.5
  area_min: 0.03
  area_max: 0.12
```

Cách làm: cùng `p` và cùng phân bố diện tích như `cam`, nhưng xóa **một hình vuông** (`sqrt(a) * H` x `sqrt(a) * W`) ở vị trí ngẫu nhiên đều, điền cùng giá trị 0. Chỉ khác duy nhất cách chọn vị trí, nên chênh lệch kết quả so với `cam` quy được về việc dùng Grad-CAM.

Run HPC tương ứng: `camerase_varietyT` (`method: cam`) và `randomerase_varietyT` (`method: random`), cả hai trên split `variety`.

## 4. Các cấu hình YAML thực tế

Các file nằm trong `configs/` của nhánh `feature/proposed-method`:

| File | Dùng cho |
|---|---|
| `configs/baseline.yaml` | baseline (cross-entropy, 224x224) |
| `configs/proposed_method.yaml` | xóa vùng nóng (`method: cam`) và xóa ngẫu nhiên (`method: random`) |
| `configs/adversarial.yaml` | DANN theo giống/tuổi |
| `configs/keep_aspect.yaml` | giữ tỉ lệ ảnh 256x192 |

Các run thật trên HPC ghi lại cấu hình trong `config.json`. Khác biệt so với file YAML trên:

- `image_root` là `data/train_images` (đường dẫn trên HPC), không phải `data/raw/...`.
- `split` được đặt bằng tham số dòng lệnh (`--split variety|age_old|age_young`), không dùng giá trị `random` trong file.
- Không có khác biệt nào khác ở khối `augmentation`, `adversarial`, `training`.

| Run | Config | Split | Khối đáng chú ý |
|---|---|---|---|
| `camerase_varietyT` | `proposed_method.yaml` | `variety` | `augmentation: cam, p 0,5, area 0,03 đến 0,12` |
| `randomerase_varietyT` | `proposed_method.yaml` | `variety` | `augmentation: random, p 0,5, area 0,03 đến 0,12` |
| `adv_age_old` | `adversarial.yaml` | `age_old` | `weight 0,3, hidden 256, targets [variety, age_bin]` |
| `adv_age_young` | `adversarial.yaml` | `age_young` | giống dòng trên |
| `keepaspect_variety` | `keep_aspect.yaml` | `variety` | `image_height 256, image_width 192` |

Lệnh chạy mẫu: `python scripts/train_baseline.py --config configs/adversarial.yaml --split age_old --image-root data/train_images --device cuda --output-dir experiments/runs/adv_age_old`.

Kết quả (F1 OOD, một seed) nằm trong báo cáo tiến độ, mục 4: xóa vùng nóng 0,3082, xóa ngẫu nhiên 0,3211, giữ tỉ lệ 0,3294 (baseline `variety` 0,3308); DANN 0,3170 (`age_old`, baseline 0,3206) và 0,4194 (`age_young`, baseline 0,3929, kèm F1 trong phân phối giảm 0,032).
