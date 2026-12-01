# Kịch Bản Phỏng Vấn Tuần 12 — COS30082 (10 Điểm)

**Người trình bày:** Nguyễn Lâm Minh Huy  
**Đề tài:** Smart Biometric Attendance & Workplace Emotion Recognition System  
**Cải tiến cá nhân (Individual Innovation):** `AdaptiveSecurityFusion` (`src/innovations/adaptive_fusion.py`)

---

## 1. Phần Trình Bày 60 Giây & Kiến Trúc Hệ Thống

> "Nhóm em đã xây dựng một hệ thống **Điểm Danh Sinh Trắc Học & Nhận Diện Cảm Xúc Nơi Làm Việc** theo thời gian thực (real-time), chạy đồng thời trên cả **OpenCV Desktop HUD** và **FastAPI Web Dashboard**.
>
> Mỗi khung hình đầu vào đi qua một pipeline tuần tự 6 bước chặt chẽ:
> 1. **Haar Cascade Face Detection** định vị khuôn mặt chính.
> 2. **Proximity Gate (`min(w, h) >= 110 px`)** loại bỏ các khuôn mặt ở quá xa (`FACE_TOO_FAR`) trước khi chạy các mô hình nặng.
> 3. **Anti-Spoofing Gatekeeper (`AntiSpoofNet`)** đánh giá vùng ảnh ngữ cảnh **$2.2\times$ per-face context crop** quanh khuôn mặt. Nếu phát hiện giả mạo (spoof), pipeline sẽ **ngắt mạch ngay lập tức (short-circuit)** — bỏ qua bước trích xuất đặc trưng danh tính, tra cứu gallery và nhận diện cảm xúc.
> 4. **Face Verification (`Triplet` / `Softmax` / `ArcFace`)** trích xuất embedding chuẩn hóa L2 để xác thực 1:1 hoặc tìm kiếm 1:N bằng cosine similarity trong gallery đã đăng ký (ngưỡng vận hành mặc định `0.62`).
> 5. **Distilled Emotion Recognition (`ResNet18`)** phân loại khuôn mặt thật thành 7 biểu cảm RAF-DB trong `1.05 ms` trên GPU.
> 6. **`AdaptiveSecurityFusion`** áp dụng làm mượt liveness qua 5 khung hình, làm mượt cảm xúc bằng EMA, và cập nhật template trực tuyến có kiểm soát ngưỡng trước khi ghi log điểm danh."

**Vì sao phải short-circuit khi phát hiện spoof?**  
Cơ chế này đảm bảo bảo mật fail-closed (tấn công giả mạo không bao giờ chạm tới bước đối chiếu gallery hay ghi log điểm danh) và tiết kiệm chi phí tính toán cho embedding và emotion trên các khung hình bị từ chối.

---

## 2. Đóng Góp Chính Trong Nhóm (Anti-Spoofing & Tích Hợp Hệ Thống)

- **Mô hình & Dữ liệu:** Huấn luyện `AntiSpoofNet` (ResNet18 tùy biến cho $64\times 64$ + MLP 2 lớp) trên tập **MSU-MFSD**, đạt **100.0% validation ROC-AUC** (`0.00%` APCER/BPCER/ACER tại $\tau = 0.65$).
- **Vì sao dùng $2.2\times$ Context Crop thay cho crop sát mặt:** Crop Haar $64 \times 64$ sát mặt làm mất viền điện thoại, mép giấy và vân moiré nền — khiến điểm liveness trên webcam thật tụt xuống `0.05–0.13`. Mở rộng thành **$2.2\times$ per-face context crop** giúp giữ lại các dấu hiệu giả mạo xung quanh mà vẫn giữ khuôn mặt ở trung tâm.
- **Hiệu chỉnh ngưỡng do domain shift (`0.25–0.28`):** Do cảm biến webcam thực tế khác với dữ liệu MSU-MFSD, hệ thống hiệu chỉnh $\tau_{\text{live}} = 0.25$ (trước đó là `0.28`), nằm tách biệt rõ ràng giữa ảnh phát lại trên màn hình điện thoại ở cự ly gần (`0.23`) và khung hình webcam thật có phản chiếu kính (`0.27–0.34`).
- **Hiện tượng Optical Low-Pass Aliasing & Proximity Gate (`min(w, h) >= 110 px`):** Khi đưa màn hình điện thoại ra tầm trung, quang học camera và nén MJPEG làm mờ lưới điểm ảnh OLED, khiến điểm liveness tăng lên `0.61`. Việc áp dụng `min(w, h) >= 110 px` buộc người dùng đứng đủ gần để vân moiré/kết cấu bề mặt còn rõ nét, đồng thời chặn sớm các cuộc tấn công tầm xa.
- **Pipeline thống nhất & Giao diện Desktop:** Xây dựng `FaceAnalysisPipeline` (`src/pipeline.py`) và giao diện OpenCV Desktop HUD (`frontend/app.py`).

---

## 3. So Sánh Mô Hình & Đánh Đổi Kỹ Thuật (Các Module Của Nhóm)

| Module | Mô hình | Params | Chỉ số Val / Test | Độ trễ | Đánh đổi chính (Trade-Off) |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Verification** | **Triplet (`MetricFaceNet`)** | 11.30M | **96.52% AUC, 9.46% EER** ($\tau_{\text{EER}}=0.3333$) | Real-time | Stem stride-1 gốc $64\times 64$ tránh mờ do upsample; tổng quát hóa open-set tốt |
| Verification | Softmax (`FaceEmbedder`) | 11.44M | 89.94% AUC, 17.57% EER ($\tau_{\text{EER}}=0.2008$) | Real-time | Cross-entropy tập đóng (closed-set); upsample $112\times 112$ làm giảm độ nét ảnh $64\times 64$ |
| Verification | ArcFace (`FaceEmbedder`) | 11.44M | 87.29% AUC, 20.66% EER ($\tau_{\text{EER}}=0.2392$) | Real-time | Additive angular margin ($m=0.35, s=32$), cũng bị ảnh hưởng bởi upsample $64\to 112$ |
| **Emotion** | ConvNeXt-Tiny (Teacher) | 27.91M | 69.35% Acc, 68.27% F1 | 1.69 ms | Dung lượng lớn, suy luận chậm hơn |
| Emotion | **ResNet18 (Distilled)** | **11.24M** | **69.94% Acc, 68.59% F1** | **1.05 ms** | **Nhỏ hơn $2.48\times$, nhanh hơn $1.61\times$**, tăng +0.59% độ chính xác nhờ KD ($\alpha=0.7, T=4.0$) |

**Vì sao chọn Metric Learning (`Triplet` / `ArcFace`) thay vì `Softmax`?**  
`Softmax` tập đóng chỉ tối ưu ranh giới cho 4,000 danh tính trong tập huấn luyện; muốn thêm nhân viên mới sẽ phải huấn luyện lại lớp phân loại cuối. Ngược lại, Metric Learning (`Triplet` / `ArcFace`) cấu trúc trực tiếp không gian siêu cầu đơn vị (unit hypersphere), cho phép **đăng ký nhân viên mới chỉ với một lần chụp (one-shot)** thông qua cosine similarity.

---

## 4. Cải Tiến Cá Nhân (`AdaptiveSecurityFusion`, 10 Điểm)

**Vấn đề:** Suy luận từng khung hình độc lập (stateless) gặp 3 lỗi: (1) tụt liveness tức thời do rung mờ hoặc lóa kính, (2) nhãn cảm xúc nhấp nháy liên tục giữa các khung hình, và (3) trôi template (template drift) khi ánh sáng hoặc ngoại hình thay đổi theo thời gian.

**Giải pháp 3 giai đoạn (`src/innovations/adaptive_fusion.py`, phụ phí CPU chỉ `8.78 µs`):**
1. **Ổn định hóa Liveness hai điều kiện ($W = 5$):** Duy trì trung bình trượt FIFO 5 khung hình $\bar{s}_t = \frac{1}{k_t}\sum r_i$. Hệ thống chỉ cho phép đi tiếp khi **cả** điểm tức thời lẫn điểm làm mượt đều vượt $\tau_{\text{live}}$ (`0.25`), giúp triệt tiêu nhiễu nhất thời mà không cho phép khung hình giả mạo "ăn theo" khung hình thật trước đó.
2. **Làm mượt Cảm xúc bằng EMA đệ quy ($\alpha = 0.6$):** Cập nhật $\mathbf{p}_t = 0.6\,\hat{\mathbf{p}}_t + 0.4\,\mathbf{p}_{t-1}$, loại bỏ hiện tượng nhảy nhãn liên tục nhưng vẫn phản ứng kịp thời với thay đổi biểu cảm thật trong 2–3 khung hình.
3. **Cập nhật Template trực tuyến hai cổng nghiêm ngặt ($\beta = 0.05$):** Cập nhật centroid đã đăng ký bằng EMA chuẩn hóa L2 $\tilde{\mathbf{e}} = (1 - \beta)\mathbf{e}_{\text{old}} + \beta\mathbf{e}_{\text{probe}}$ **chỉ khi** `should_update_template()` thỏa mãn **đồng thời** $\text{liveness} \ge 0.70$ và $\text{sim} \ge 0.75$.
   - **Kết quả thực nghiệm (Ablation):** Cosine similarity trên ảnh probe bị lệch (drifted) tăng từ **`0.7819` $\rightarrow$ `0.8011`**, giữ nguyên chuẩn đơn vị tuyệt đối (`1.000000`) và **`0.00%` độ trôi (drift)** trước tấn công spoof (`0.54 < 0.70`) hoặc kẻ mạo danh (`0.40 < 0.75`).

---

## 5. Kịch Bản Demo Trực Tiếp & Hỏi Đáp Nhanh Với Giảng Viên

### Thứ tự Demo Trực Tiếp (FastAPI Web Dashboard / OpenCV HUD)
1. **Điểm danh ở khoảng cách ngồi bàn bình thường (`Live check-in`):** Đứng/ngồi ở khoảng cách chuẩn ($\ge 110\text{ px}$). Chỉ ra khung xanh, nhận diện đúng danh tính (`0.90–0.97` $\ge 0.62$), điểm liveness và nhãn cảm xúc trực tiếp.
2. **Từ chối kẻ mạo danh 1:1 (`Verify 1:1`):** So sánh hai người khác nhau (kể cả khi cùng đeo kính/cùng ánh sáng phòng đạt khoảng `~0.51`). Nhấn mạnh rằng `0.51 < 0.62` bị từ chối sạch sẽ thành `UNKNOWN` / không khớp.
3. **Tấn công giả mạo màn hình điện thoại tầm gần (`Live check-in`):** Đưa màn hình điện thoại chứa ảnh/video lại gần webcam. Chỉ ra cảnh báo **`SPOOF?`** theo thời gian thực (`liveness ~0.23 < 0.25`) ngắt mạch ngay trước bước nhận diện danh tính.
4. **Nhật ký Điểm danh (`Attendance` tab):** Mở tab `Attendance` để xem bản ghi CSV có kiểm soát cooldown gồm thời gian, tên nhân viên, độ tương đồng và cảm xúc.

### Hỏi Đáp Nhanh Với Giảng Viên (6 Câu Hỏi Dự Kiến)

1. **Hỏi: Vì sao em nâng ngưỡng khớp Triplet từ `0.3333` (EER) lên `0.62`?**  
   *Đáp:* `0.3333` là điểm EER trên ảnh crop $64 \times 64$ đã căn chỉnh của tập CMU 11-785. Trên webcam thực tế, người thật thường đạt `0.90–0.97`, trong khi người lạ đeo kính tương tự dưới cùng ánh sáng phòng có thể đạt `~0.51`. Mức `0.62` nằm an toàn ở khoảng giữa, loại bỏ các trường hợp `0.51` mà không ảnh hưởng độ nhạy nhận diện người thật, và vẫn chỉnh được qua thanh trượt trên Web UI.

2. **Hỏi: Vì sao `min_liveness_for_update = 0.70` lại cao hơn ngưỡng cho phép truy cập trực tiếp `0.25`?**  
   *Đáp:* Ảnh phát lại trên điện thoại trong cùng căn phòng chia sẻ chung màu tường và ánh sáng nền trong vùng crop $2.2\times$, có thể đẩy điểm liveness 2D RGB lên `~0.54`. Việc tách biệt **cổng truy cập** (`0.25`) khỏi **cổng cập nhật template** (`liveness >= 0.70` và `sim >= 0.75`) đảm bảo các khung hình phát lại hoặc sát ngưỡng không bao giờ kích hoạt EMA làm nhiễm độc gallery.

3. **Hỏi: Vì sao `Triplet` (`96.52%`) vượt trội hơn `ArcFace` (`87.29%`) và `Softmax` (`89.94%`)?**  
   *Đáp:* `MetricFaceNet` được khởi tạo từ backbone supervised 4,000 lớp với stem stride-1 gốc $64 \times 64$, còn `FaceEmbedder` (`Softmax`/`ArcFace`) dùng stem ImageNet chuẩn nên phải upsample $64 \times 64 \rightarrow 112 \times 112$, gây mờ nội suy trên ảnh gốc độ phân giải thấp.

4. **Hỏi: Làm sao student `ResNet18` sau chưng cất (distillation) lại đạt độ chính xác cao hơn cả teacher `ConvNeXt-Tiny` lớn hơn?**  
   *Đáp:* Soft logits từ teacher ($\alpha=0.7, T=4.0$) đóng vai trò điều chuẩn (dark-knowledge regularization) trước nhãn nhiễu của tập RAF-DB, giúp ResNet18 (11.24M) tổng quát hóa tốt hơn một chút (`69.94%` so với `69.35%`) đồng thời giảm độ trễ GPU từ `1.69 ms` xuống `1.05 ms`.

5. **Hỏi: Điều gì xảy ra nếu kẻ tấn công cầm điện thoại ra xa để vân moiré biến mất?**  
   *Đáp:* Khi thử nghiệm ở tầm trung, màn hình điện thoại có thể đạt điểm `0.61` do hiệu ứng lọc thông thấp quang học (optical low-pass anti-aliasing). Để chặn lỗ hổng này, Giai đoạn 0 áp dụng proximity gate `min(w, h) >= 110 px` (`FACE_TOO_FAR`), buộc chủ thể phải ở đủ gần để các dấu hiệu màn hình còn nhận biết được.

6. **Hỏi: `AdaptiveSecurityFusion` tránh trộn lẫn trạng thái (state bleed) khi có người mới bước vào khung hình như thế nào?**  
   *Đáp:* Cả hai frontend đều gọi `fusion.reset_session()` ngay khi không phát hiện khuôn mặt nào (hoặc có nhiều hơn 1 khuôn mặt trong Web API), hoặc khi nhấn phím `[R]` trên HUD, để xóa sạch `_liveness_history` và `_emotion_ema`.
