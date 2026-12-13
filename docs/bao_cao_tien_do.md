# Báo cáo tiến độ: Spurious features trong phân loại bệnh lúa

## 1. Tóm tắt

**Câu hỏi:** EfficientNet-B0 có học đặc trưng của bệnh, hay dựa vào đặc điểm giả (nền, hình dáng lá, giống lúa, tuổi cây) khi phân loại bệnh lúa?

**Trả lời tính đến hiện tại:** model học được đặc trưng đủ để phân loại rất tốt trong cùng phân phối (macro-F1 0,95 đến 0,97) nhưng **không khái quát hóa khi giống hoặc tuổi cây thay đổi** (macro-F1 0,32 đến 0,39). Chúng tôi chưa tìm ra nguyên nhân cụ thể của khoảng cách này: mọi giả thuyết "shortcut" đã kiểm tra đều không giải thích được nó, và mọi phương pháp giảm shortcut đã thử đều không cải thiện OOD.

- **Chắc chắn:** F1 tụt hơn 0,56 trên giống/tuổi chưa thấy, và model vẫn tự tin khi sai (độ tin cậy trung bình khoảng 0,71 đến 0,78).
- **Khá chắc:** model dựa vào vùng ảnh hẹp và rất nhạy với che khuất, màu, độ sáng, làm mờ, ở cả miền quen lẫn miền lạ.
- **Không giải thích được lỗi OOD:** shortcut theo giống/tuổi, kích thước ảnh, lệch thống kê BatchNorm, độ nhạy ngoại hình, và vùng nóng Grad-CAM.
- **Năm phương pháp đề xuất / chẩn đoán** (xóa vùng nóng, xóa ngẫu nhiên, huấn luyện đối kháng, giữ tỉ lệ ảnh, AdaBN) đều không tăng OOD vượt dao động giữa các lần chạy (khoảng 0,02 đến 0,03).
- **Đã đo thêm (gán nhãn 55 ảnh, mục 6):** model baseline `variety` **có nhìn vào vết bệnh**: Grad-CAM tập trung vào vùng bệnh gấp khoảng 2,3 đến 3,3 lần mức ngẫu nhiên, nên giả thuyết "chỉ dựa vào nền" không được ủng hộ. Còn chưa rõ vì sao đặc trưng đó không chuyển sang giống lạ; gợi ý là hình bệnh khác nhau giữa các giống.

Tất cả kết quả là một seed (42), một kiến trúc; xem mục 5 về độ tin cậy.

## 2. Thiết lập

**Dữ liệu:** Paddy Doctor, 10 lớp (9 bệnh và `normal`), kèm metadata giống lúa và tuổi cây. Metadata chỉ dùng để phân tích và làm nhãn phụ lúc huấn luyện; lúc dự đoán chỉ cần ảnh.

**Mô hình:** EfficientNet-B0 pretrained, ảnh 224x224, cross-entropy, AdamW (lr 1e-4, weight decay 1e-4), cosine, 30 epoch, early stopping patience 7, batch 16, seed 42. Mọi thí nghiệm so sánh dùng cùng cấu hình này, chỉ đổi đúng điều cần thử.

**Bốn split** (chia không rò rỉ theo cụm ảnh gần giống nhau), mỗi split huấn luyện một model riêng:

| Split | Huấn luyện | Tập OOD (`test_ood`) | Số ảnh OOD |
|---|---|---|---|
| `random` | ngẫu nhiên | không có | n/a |
| `variety` | chỉ giống ADT45 | 9 giống khác | 3347 |
| `age_old` | tuổi 45 đến 70 | tuổi 72 đến 82 | 1708 |
| `age_young` | tuổi 55 đến 82 | tuổi 45 đến 50 | 1660 |

**Cách đo:** macro-F1 trên các lớp có mặt trong tập đó. `test` là trong phân phối, `test_ood` là giống hoặc tuổi chưa từng thấy.

**Tiêu chí thành công của một phương pháp đề xuất:** F1 OOD cao hơn baseline và đối chứng tương ứng vượt dao động giữa các lần chạy (khoảng 0,02 đến 0,03), và F1 trong phân phối không tụt quá 0,01.

## 3. Phân tích baseline: model dựa vào điều gì

### 3.1 Khoảng cách trong phân phối so với OOD

| Split | F1 `test` | F1 `test_ood` | Chênh |
|---|---|---|---|
| `variety` | 0,9548 | 0,3308 | −0,62 |
| `age_old` | 0,9680 | 0,3206 | −0,65 |
| `age_young` | 0,9618 | 0,3929 | −0,57 |

Model không chuyển được sang giống hoặc tuổi lạ, và độ tin cậy trung bình của dự đoán sai trên OOD vẫn cao (0,71 đến 0,78).

### 3.2 Che vùng nóng Grad-CAM

Thay vùng chiếm 5% diện tích bằng bản làm mờ của chính ảnh rồi phân loại lại. Phần trăm macro-F1 còn lại so với ảnh gốc:

| Split | Tập | Vùng nóng | Ô ngẫu nhiên | Vùng lạnh |
|---|---|---|---|---|
| `variety` | test | 47% | 65% | 95% |
| `variety` | test_ood | 42% | 57% | 90% |
| `age_old` | test | 86% | 91% | 99% |
| `age_old` | test_ood | 66% | 82% | 97% |
| `age_young` | test | 55% | 68% | 95% |
| `age_young` | test_ood | 34% | 75% | 93% |

Cả 6 tập đều cho cùng thứ tự: che vùng nóng hại nhất, rồi ô ngẫu nhiên, rồi vùng lạnh, nên Grad-CAM phản ánh đúng vùng model dùng. Model rất nhạy với che khuất: che 5% ngẫu nhiên đã đưa F1 `variety/test` từ 0,955 xuống 0,620. Phép thử này chưa cho biết vùng nóng là vết bệnh hay bối cảnh.

### 3.3 Shortcut theo giống và tuổi

Dữ liệu có shortcut sẵn: chỉ cần (giống, tuổi) mà không cần ảnh đã đoán đúng 44% (macro-F1 0,35). Trong phân phối, model chính xác hơn một chút khi quy tắc tra (giống, tuổi) đoán đúng nhãn: chênh +0,066 ở `random`, +0,038 ở `age_young`, +0,026 ở `variety`, +0,010 (không chắc) ở `age_old`. Dấu hiệu nhẹ và không nhất quán. **Trên OOD, shortcut không giải thích lỗi:** ở `variety/test_ood` (3347 ảnh) tỉ lệ model chọn đúng lớp mà quy tắc đưa ra là 0,077, bằng mức ngẫu nhiên (0,078).

### 3.4 Linear probe

Vector đặc trưng 1280 chiều mã hóa nhiều thông tin giống (độ chính xác probe 0,89 đến 0,93) và tuổi (0,83 đến 0,87), cao hơn hẳn mức mà nhãn bệnh giải thích được. Nhưng model ImageNet chưa fine-tune cũng đoán gần bằng (giống chênh 1 đến 3 điểm, tuổi 4 đến 8 điểm), nên thông tin này có sẵn trong đặc trưng của bất kỳ CNN nào. Probe chỉ cho thấy thông tin *có mặt*, không chứng minh model *dùng* nó.

### 3.5 Phép thử ngoại hình

Mỗi ảnh được phân loại lại sau khi đổi màu, độ sáng hoặc làm mờ. Model tụt rất mạnh với mọi thay đổi (làm mờ nhẹ mất 72 đến 97% F1, đổi màu mất khoảng 30 đến 70%), nhưng mức tụt tương đối trên OOD gần bằng trên test. Vậy model phụ thuộc mạnh vào màu, độ sáng và texture mịn ở cả hai miền, nhưng điều đó không riêng gây ra khoảng cách OOD. (Phụ thuộc vào màu có thể hợp lý: tổn thương bệnh có màu.)

## 4. Các phương pháp đã thử và kết quả

Mỗi phương pháp được thử để kiểm chứng một giả thuyết về nguyên nhân của khoảng cách OOD:

- **Xóa vùng nóng Grad-CAM khi huấn luyện** (với đối chứng xóa ô ngẫu nhiên cùng diện tích): nếu model dựa vào một vùng hẹp, ép nó tìm bằng chứng ở nhiều nơi sẽ chuyển giống tốt hơn.
- **Huấn luyện đối kháng (DANN) theo giống/tuổi:** loại thông tin giống/tuổi khỏi đặc trưng để kiểm chứng nhân quả của shortcut. Metadata chỉ là nhãn phụ lúc huấn luyện.
- **Giữ tỉ lệ ảnh gốc** (256x192 thay vì bóp vào 224x224): xem việc bóp ảnh có gây một phần lỗi OOD không.
- **AdaBN** (chỉ chẩn đoán, không huấn luyện lại): tính lại thống kê BatchNorm trên ảnh OOD không nhãn để xem khoảng cách có phải lệch thống kê mức thấp không. Cần ảnh đích nên không phải phương pháp triển khai.

Không thử augmentation màu/độ sáng vì màu là dấu hiệu của bệnh, có thể làm hỏng dữ liệu.

| Phương pháp | Split | F1 `test` | F1 `test_ood` | F1 OOD baseline | Chênh OOD |
|---|---|---|---|---|---|
| Baseline | `variety` | 0,9548 | 0,3308 | | |
| Xóa ô ngẫu nhiên (đối chứng) | `variety` | 0,9514 | 0,3211 | 0,3308 | −0,010 |
| Xóa vùng nóng | `variety` | 0,9601 | 0,3082 | 0,3308 | −0,023 |
| Giữ tỉ lệ ảnh | `variety` | 0,9511 | 0,3294 | 0,3308 | −0,001 |
| Đối kháng | `age_old` | 0,9575 | 0,3170 | 0,3206 | −0,004 |
| Đối kháng | `age_young` | 0,9301 | 0,4194 | 0,3929 | +0,026 |
| AdaBN (chẩn đoán) | `variety` | giữ nguyên | 0,3110 | 0,3303 | −0,019 |
| AdaBN (chẩn đoán) | `age_old` | giữ nguyên | 0,3300 | 0,3212 | +0,009 |
| AdaBN (chẩn đoán) | `age_young` | giữ nguyên | 0,3590 | 0,3929 | −0,034 |

- **Không phương pháp nào đạt tiêu chí thành công.** Chênh OOD nằm trong khoảng −0,034 đến +0,026, cùng cỡ dao động giữa các lần chạy. Trường hợp duy nhất tăng (đối kháng, `age_young`, +0,026) đi kèm F1 trong phân phối mất 0,032, nên không đáng tin.
- **Xóa vùng có tác dụng phụ có thật:** cả hai model huấn luyện bằng xóa chịu che khuất tốt hơn hẳn (làm mờ nửa ảnh ngoài chỉ mất 6 đến 20% F1, so với 77% của baseline), nhưng OOD không tăng. Vậy độ mong manh trước che khuất không phải nguyên nhân của lỗi OOD.
- **Giảm shortcut giống/tuổi thành công nhưng OOD không đổi:** đầu phụ không còn đoán được giống ngoài mức đoán lớp đông nhất, thông tin tuổi còn sót ít. Nên kết quả OOD không tăng là có ý nghĩa, không phải do phương pháp hỏng. (Trên `variety` không chạy được vì tập huấn luyện chỉ có một giống.)

## 5. Kết luận, độ tin cậy và hạn chế

| Ý | Bằng chứng | Độ chắc chắn |
|---|---|---|
| Model không khái quát hóa sang giống/tuổi lạ | F1 0,96 xuống 0,32 đến 0,39, sai nhưng vẫn tự tin | Chắc chắn |
| Model dựa vào vùng hẹp, rất nhạy với che khuất, màu, độ sáng, làm mờ | Phép che Grad-CAM, phép thử ngoại hình | Khá chắc (một seed) |
| Shortcut giống/tuổi gây lỗi OOD | Tỉ lệ bám shortcut ngẫu nhiên; huấn luyện đối kháng không giúp | Khá chắc là không |
| Màu, ánh sáng, thống kê ảnh gây riêng lỗi OOD | Phụ thuộc như nhau ở hai miền; AdaBN không giúp | Khá chắc là không |
| Bóp ảnh vào hình vuông gây lỗi OOD | Giữ tỉ lệ: 0,329 so với 0,331 | Khá chắc là không (chỉ `variety`) |
| Độ mong manh trước che khuất gây lỗi OOD | Model huấn luyện bằng xóa chịu che tốt nhưng OOD không tăng | Khá chắc là không |
| Model nhìn vào vết bệnh hay bối cảnh | Gán nhãn 55 ảnh OOD: Grad-CAM trùng vùng bệnh gấp 2,3 đến 3,3 lần ngẫu nhiên (khoảng tin cậy 95% trên 1,0) | **Có nhìn vết bệnh** (một checkpoint, một người gán nhãn, 55 ảnh; mục 6) |

**Không nên viết** "model dựa vào nền" (không được ủng hộ bởi phép đo gán nhãn) hay "model không học đặc trưng bệnh" (trái với F1 0,95 trong phân phối). Điều có thể nói là: các đặc trưng model học đủ để phân loại bệnh khi giống/tuổi quen, nhưng không chuyển được sang giống/tuổi lạ, và nguyên nhân đó chưa phải là bất kỳ shortcut nào đã kiểm tra.

**Hạn chế:**

- Một seed (42) và một kiến trúc (EfficientNet-B0). Dao động giữa các lần chạy ước lượng khoảng 0,02 đến 0,03 F1 OOD từ chênh lệch giữa các run tương đương (baseline, đối chứng ngẫu nhiên, hai lần chạy CPU/GPU), chưa đo bằng nhiều seed; mọi chênh lệch nhỏ hơn mức đó không kết luận được.
- Phương pháp xóa vùng và keep-aspect chỉ chạy trên `variety`, đối kháng chỉ trên hai split tuổi (vì `variety` chỉ có một giống khi huấn luyện).
- Phép che có thể tạo viền giả và vùng nóng khác vùng lạnh về vị trí (giữa so với rìa). Shortcut chỉ đo qua metadata giống và tuổi; nền, màu và ánh sáng chỉ được thử qua phép biến đổi ảnh, không phải bằng nhãn nền.
- Linear probe dao động ±3 điểm giữa hai lần chạy (CPU và GPU).

### 5.1 Bảng giả thuyết: giả định, bằng chứng và thí nghiệm cần làm

Cột "Giải thích sinh học" là **giả thuyết cần chuyên gia bệnh cây xác nhận**, chưa được dữ liệu kiểm chứng.

| Giả định ban đầu | Bằng chứng ủng hộ | Bằng chứng phản bác | Giải thích sinh học khả dĩ | Thí nghiệm cần làm |
|---|---|---|---|---|
| Model dựa vào nền, không dựa vào vết bệnh | Chưa có bằng chứng trực tiếp; F1 OOD chỉ 0,32 đến 0,39 | Grad-CAM tập trung vào vùng bệnh gấp 2,3 đến 3,3 lần ngẫu nhiên (55 ảnh, khoảng tin cậy 95% trên 1,0); F1 trong phân phối 0,95 | Không áp dụng (giả định bị bác trên mẫu hiện có) | Che riêng vùng bệnh rồi xem F1 tụt bao nhiêu; chạy lại phép đo với nhiều checkpoint |
| Model dựa vào shortcut giống/tuổi | Chỉ cần (giống, tuổi) đã đoán đúng 44%; trong phân phối chính xác hơn 0,01 đến 0,07 khi quy tắc đoán đúng | Trên OOD tỉ lệ bám quy tắc 0,077, bằng ngẫu nhiên (0,078); huấn luyện đối kháng bỏ được thông tin giống nhưng OOD không tăng | Giống và tuổi cây tương quan với loại bệnh phổ biến theo vùng và mùa, nên metadata mang thông tin thật về tần suất bệnh | Đa seed cho cặp đối kháng so với baseline; huấn luyện cân bằng bệnh theo giống nếu có đủ dữ liệu |
| Model dựa vào màu và ánh sáng | Đổi màu mất khoảng 30 đến 70% F1; làm mờ nhẹ mất 72 đến 97% | Mức tụt tương đối trên OOD gần bằng trên test; AdaBN không cải thiện OOD | Màu là dấu hiệu bệnh thật (vết nâu, vàng, cháy), nên phụ thuộc vào màu là hợp lý, chưa phải shortcut | Đo thống kê màu của vết bệnh theo từng giống; thử chuẩn hóa màu theo ảnh nhưng không dùng augmentation màu |
| Bóp ảnh vào hình vuông làm méo vết bệnh | Vết dài như `bacterial_leaf_streak` có thể bị méo khi bóp | Giữ tỉ lệ ảnh: F1 OOD 0,329 so với 0,331 (chỉ split `variety`) | Hình dạng vết (vệt dài, đốm tròn) là đặc điểm phân loại quan trọng của nhiều bệnh | Chạy giữ tỉ lệ trên hai split tuổi và nhiều seed |
| Model quá mong manh trước che khuất nên không tổng quát | Che 5% ngẫu nhiên làm F1 `variety/test` từ 0,955 xuống 0,620 | Hai model huấn luyện bằng xóa chịu che tốt hơn hẳn nhưng OOD không tăng | Không áp dụng | Không cần thêm; đã kết luận khá chắc là không |
| Model học đặc trưng bệnh riêng của giống ADT45, không chuyển sang giống khác (giả thuyết còn lại) | Model nhìn đúng vết bệnh mà vẫn sai trên giống lạ; `tungro` bị dự đoán 15 lần trên 55 ảnh dù không có ảnh `tungro`; độ chính xác theo giống từ 0% đến 80% (Ponni: enrichment 4,9 nhưng chỉ đúng 30%) | Mẫu nhỏ (3 đến 19 ảnh mỗi giống), một người gán nhãn, chưa so sánh hình bệnh giữa các giống bằng mắt | Cùng một bệnh có thể khác về kích thước, màu và hình vết giữa các giống do cấu trúc lá và mức kháng bệnh khác nhau | Xem ảnh overlay theo giống; hai người cùng gán 15 ảnh để đo đồng thuận; gán thêm nhãn cho giống ít ảnh; huấn luyện với nhiều giống rồi đo lại; hỏi chuyên gia bệnh cây |

## 6. Gán nhãn vùng bệnh: kết quả và bước tiếp theo

Các giả thuyết shortcut đã kiểm tra đều cho kết quả null, nên câu hỏi còn lại là: model có nhìn vào vết bệnh hay không, và vì sao đặc trưng đó không chuyển sang giống lạ. Cách trả lời trực tiếp là **gán nhãn vùng bệnh** và đo mức trùng với Grad-CAM.

**Đã làm:** 60 ảnh `test_ood` của split `variety`, thuộc 5 lớp có vết bệnh cục bộ (blast, brown_spot, bacterial_leaf_blight, bacterial_leaf_streak, hispa). Khoảng một nửa model đoán đúng, một nửa đoán sai, xáo ngẫu nhiên. Người gán nhãn chỉ biết bệnh thật của ảnh, không biết model đúng hay sai (gán mù). Dùng LabelMe vẽ vùng bệnh.

**Cách đo:** với mỗi ảnh, phần năng lượng Grad-CAM (lớp dự đoán) rơi vào vùng bệnh chia cho diện tích vùng bệnh (1,0 = model bỏ qua vết bệnh), tách theo đoán đúng và đoán sai, có khoảng tin cậy bootstrap.

| Nếu thấy | Diễn giải |
|---|---|
| Đúng cao hơn 1 rõ, sai gần 1 | Model nhìn đúng bệnh khi đúng, nhìn chỗ khác khi sai |
| Cả hai gần 1 | Model không nhìn vết bệnh ngay cả khi đúng (dựa vào bối cảnh) |
| Cả hai cao hơn 1 rõ | Model nhìn đúng chỗ nhưng đặc trưng bệnh không chuyển sang giống lạ |

Với 60 ảnh, một checkpoint và người gán nhãn không phải chuyên gia bệnh cây, đây là chỉ dấu. Nên có hai người cùng gán 15 ảnh để đo mức đồng thuận.

### 6.1 Kết quả

Gán nhãn xong 55 trong 60 ảnh (5 ảnh chưa gán: a022, a024, a030, a037, a050), đo trên checkpoint baseline `variety`. Vùng bệnh chiếm trung bình 4,3% diện tích ảnh. Enrichment 1,0 là mức ngẫu nhiên.

| Nhóm | n | Enrichment (khối CAM) | Enrichment (10% pixel nóng nhất) | Điểm nóng nhất trúng vết bệnh |
|---|---|---|---|---|
| Tất cả | 55 | 2,34 (1,96 đến 2,74) | 3,28 (2,55 đến 4,04) | 23,6% |
| Model đoán đúng | 24 | 2,52 (1,81 đến 3,29) | 3,47 (2,31 đến 4,71) | 37,5% |
| Model đoán sai | 31 | 2,20 (1,77 đến 2,61) | 3,14 (2,23 đến 4,08) | 12,9% |

- **Model có nhìn vào vết bệnh.** Khoảng tin cậy 95% đều trên 1,0 ở cả hai nhóm. Theo bảng diễn giải ở trên, đây là trường hợp "cả hai cao hơn 1 rõ": model nhìn đúng chỗ nhưng đặc trưng bệnh không chuyển sang giống lạ. Giả thuyết "model dựa vào nền" không được ủng hộ trên mẫu này.
- **Đoán đúng và đoán sai khó phân biệt qua enrichment**: các khoảng tin cậy chồng lên nhau. Điểm nóng nhất trúng vết bệnh ít hơn ở ảnh sai (12,9% so với 37,5%), nhưng mẫu nhỏ nên chỉ là gợi ý.
- **Lỗi lặp lại một kiểu.** Lớp `tungro` được dự đoán 15 lần trên 55 ảnh dù bộ này không có ảnh `tungro`; 8 trong 12 ảnh `bacterial_leaf_blight` bị đoán thành `tungro`. Model có xu hướng gán hình bệnh lạ vào một "kiểu bệnh" quen thuộc từ ADT45.
- **Độ chính xác khác nhau nhiều giữa các giống, còn việc nhìn đúng chỗ thì ít liên quan** (bảng dưới). Ponni có enrichment cao nhất (4,9) nhưng chỉ đúng 30%: model nhìn đúng vết mà vẫn sai.
- Kích thước vùng bệnh không phân biệt đúng với sai (4,3% so với 4,4%); độ tự tin trung bình lại cao hơn ở ảnh sai (0,81 so với 0,73).

| Giống | n | Đúng | Enrichment (10% pixel nóng nhất) |
|---|---|---|---|
| AndraPonni | 5 | 80% | 4,7 |
| Onthanel | 4 | 75% | 2,1 |
| Zonal | 8 | 62% | 1,9 |
| AtchayaPonni | 6 | 50% | 2,7 |
| KarnatakaPonni | 19 | 32% | 3,3 |
| Ponni | 10 | 30% | 4,9 |
| IR20 | 3 | 0% | 2,1 |

**Diễn giải và độ chắc chắn.** Cách giải thích phù hợp nhất với toàn bộ bằng chứng: model học được đặc trưng bệnh nhưng là dạng đặc trưng của giống ADT45, và dạng bệnh ở giống khác trông khác. Đây là suy luận từ việc loại trừ các nguyên nhân khác, chưa được kiểm chứng trực tiếp (chưa so sánh hình dạng và kích thước vết giữa các giống trên ảnh overlay).

**Hạn chế riêng của phép đo này:** một checkpoint (baseline `variety`), một người gán nhãn nên chưa đo được mức đồng thuận, mỗi giống chỉ có 3 đến 19 ảnh, nên các so sánh theo giống và theo đúng/sai chỉ là gợi ý. Ba hình được vẽ dạng hình chữ nhật xoay và hai hình gán nhãn "uncertain" vẫn được tính là vùng bệnh. Lớp `bacterial_leaf_streak` có enrichment thấp nhất (1,57), có thể do vết dài và mảnh khó tô chính xác.

**Chưa làm, theo thứ tự ưu tiên:**

- Đa seed cho các cặp so sánh để có khoảng tin cậy theo seed.
- Chạy các phương pháp còn thiếu trên các split khác (xóa vùng và keep-aspect trên hai split tuổi).
- Linear probe trên checkpoint huấn luyện đối kháng, để biết đầu phụ nhỏ không đọc được có nghĩa là thông tin đã bị loại hay không.
- Giả thuyết còn lại: model học đặc trưng gắn với từng giống (hình dáng, kiểu tổn thương) chứ không phải đặc trưng bệnh tổng quát; phép gán nhãn ở trên đã cho thấy model nhìn đúng vết bệnh, nên giả thuyết này còn lại; bước kiểm chứng tiếp theo là xem hình bệnh khác nhau giữa các giống trên ảnh overlay và gán nhãn thêm.

## 7. Mã nguồn và cách tái lập

Mã nằm trên nhánh `feature/proposed-method` (3 commit, chưa push lên remote). Đường dẫn tính từ thư mục gốc project.

| Thành phần | File |
|---|---|
| Huấn luyện baseline và các biến thể | `scripts/train_baseline.py`, `configs/proposed_method.yaml`, `configs/adversarial.yaml`, `configs/keep_aspect.yaml` |
| Xóa vùng Grad-CAM / ngẫu nhiên | `src/training/erasing.py` |
| Huấn luyện đối kháng (DANN) | `src/training/adversary.py`, `src/training/trainer.py` |
| Phân tích | `scripts/analyze_shortcut.py`, `scripts/gradcam_baseline.py`, `scripts/linear_probe.py`, `scripts/occlusion_gradcam.py`, `scripts/appearance_test.py`, `scripts/adabn_test.py` |
| Gán nhãn vùng bệnh | `scripts/make_annotation_set.py`, `scripts/lesion_overlap.py`, `docs/lesion_annotation.md` |
| Mô tả phương pháp | `docs/proposed_method.md`, `docs/adversarial_method.md` |

**Chạy trên HPC (Slurm):** mỗi job gọi `python scripts/train_baseline.py --config <cấu hình> --split <split> --image-root data/train_images --device cuda --output-dir experiments/runs/<tên>`, ví dụ `--config configs/adversarial.yaml --split age_old` cho đối kháng. Mỗi run ghi `history.csv`, `test_metrics.json`, `test_ood_metrics.json`, `summary.json` và `best.pt`.

**Giữ công bằng:** mọi run dùng cùng cấu hình baseline (kiến trúc, kích thước ảnh, siêu tham số, seed 42), chỉ đổi đúng thành phần cần thử. Không commit dữ liệu, checkpoint hay kết quả chạy.
