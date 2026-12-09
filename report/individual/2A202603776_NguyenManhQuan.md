# Day 23 · Báo cáo · nhánh ROBOT

- Họ tên: Nguyễn Mạnh Quân
- MSSV: `2A202603776`
- Nhánh chính: ROBOT
- Môi trường chạy: `python 3.10.22 · numpy 2.2.6 · Windows AMD64` (conda env `VIN_env`)
- Dùng AI thế nào (nếu có): Dùng trợ lý AI để giải thích tổng quan từng cụm thuật toán (Kalman Filter, IoU/Hungarian/ByteTrack, BoT-SORT ReID/CMC/Re-ID gallery), hỗ trợ cài đặt theo từng cụm kèm chú thích, đề xuất giả thuyết trước khi chạy thí nghiệm, kiểm tra lại từng con số trích từ `results.json` và `results/*.csv`, và soát lại lỗi lập luận trong báo cáo. Toàn bộ mã trong `solution.py` và kết quả chạy đều được tự kiểm tra và tái lập bằng `pytest` và `verify.py --rerun`.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối):
`27 passed in 0.45s` (đạt toàn bộ 8 TODO bắt buộc và phần BONUS `reid_lookup`).

Một TODO thấy khó nhất và lỗi đầu tiên dễ mắc: **TODO 4 (`associate`)** kết hợp với **TODO 6 (`two_stage_associate`)**. Lỗi điển hình ở TODO 4 là lọc ngưỡng `cost > max_cost` *sau* khi gọi `linear_sum_assignment` thay vì thay các ô vượt ngưỡng bằng `INF_COST` *trước* khi giải — làm mất cặp hợp lệ trên ma trận như `[[0.49, 0.51], [0.0, 0.49]]` với `max_cost = 0.5`. Ở TODO 6, cần ánh xạ chính xác chỉ số trong danh sách con (`high_dets`, `low_dets`, `rem_tracks`) ngược về chỉ số gốc và tuyệt đối không trả về detection điểm thấp chưa ghép.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`):
> Toi doan tren mat do normal (chua bat CMC), HOTA cao nhat se roi vao cau hinh co q lon (1.2-2.4) va r vua (0.03-0.06) vi khi robot quay anh truot ngang manh hon mo hinh van toc khong doi nen can q/r lon de bo loc bam kip phep do; con r nho (0.015) se lam bo loc qua tu tin voi NIS_mean >> 4.

Số liệu trung bình 4 seed, mật độ `normal` (trích từ `results.json → A`):

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | `q 0.6 · r 0.06` | 0.3060 | 0.2846 | 2.5255 |
| chọn | `q 2.4 · r 0.03` | 0.3396 | 0.3030 | 3.6757 |

- **NIS trung bình (các lần update đã ghép) và ảnh hưởng của gate / ghép cặp:**
  - Ở cấu hình chọn `q 2.4 · r 0.03`, `NIS_mean = 3.6757` (`eval, normal`, trung bình 4 seed; `tuning`: `3.1338`), gần nhưng **thấp hơn 4** (số chiều phép đo $z = [c_x, c_y, w, h]$), tức trên tập các cặp đã ghép bộ lọc hơi **thiếu tự tin** (khai báo độ bất định $S$ hơi lớn hơn bình phương sai lệch trung bình quan sát được).
  - Tuy nhiên cần chú ý **thiên lệch chọn lọc do gate và ghép cặp**: `NIS` chỉ được ghi nhận ở các lần `kf_update` sau khi cặp `(track, detection)` vượt qua gate `IoU >= 0.2` và được ghép thành công. Những khung hình mà dự đoán lệch mạnh (như lúc robot quay nhanh khi chưa bật CMC) bị gate loại ngay từ đầu nên không đóng góp vào `NIS_mean`, làm `NIS_mean` quan sát bị **kéo thấp xuống** so với sai số dự đoán thực sự của bộ lọc.
- **So sánh các ô có cùng tỉ lệ `q / r` trên lưới A (`tuning, normal`, trung bình 4 seed):**
  - Nhóm $q/r = 80$: `q 1.2 · r 0.015` cho `HOTA 0.3393`, `NIS_mean 11.9712`; còn `q 2.4 · r 0.03` cho `HOTA 0.3396`, `NIS_mean 3.1338`.
  - Nhóm $q/r = 40$: `q 0.6 · r 0.015` (`HOTA 0.3370`, `NIS_mean 18.8920`), `q 1.2 · r 0.03` (`HOTA 0.3371`, `NIS_mean 4.9055`), và `q 2.4 · r 0.06` (`HOTA 0.3369`, `NIS_mean 1.2945`).
  - **Giải thích:** Trong nhánh Robot, chi phí ghép cặp là `1 - IoU`, chỉ phụ thuộc **trạng thái dự đoán $x$** mà không dùng ma trận hiệp phương sai $P$. Khi nhân đồng thời $q$ và $r$ với hệ số $c = 2$, cả $Q$ và $R$ đều tăng $c^2 = 4$ lần, nên hệ số Kalman $K = P H^\top (H P H^\top + R)^{-1}$ gần như **bất biến** (chỉ chênh cực nhỏ ở vài khung khởi tạo vì vận tốc ban đầu trong $P_0$ cố định) → quỹ đạo ước lượng và **HOTA gần như không đổi**. Trái lại, hiệp phương sai innovation $S = H P H^\top + R$ tăng khoảng $c^2 = 4$ lần nên $\text{NIS} = y^\top S^{-1} y$ **giảm xấp xỉ 4 lần** mỗi bước nhân đôi $(q, r)$.
- **Đối chiếu dự đoán ban đầu:** Dự đoán **đúng cả hai ý**: cấu hình tốt nhất rơi đúng vào vùng $q$ lớn, $r$ vừa (`q 2.4 · r 0.03`, `HOTA eval 0.3030` vs mặc định `0.2846`), và nhóm `r = 0.015` đều có `NIS_mean` rất cao (`8.9217` đến `26.6605`, vượt xa 4). Điểm tinh tế phát hiện thêm sau khi chạy là ngay cả `q 1.2 · r 0.015` cũng đạt HOTA tuning gần bằng (`0.3393` vs `0.3396`) do bất biến theo tỉ lệ $q/r$, nhưng `q 2.4 · r 0.03` có `NIS_mean` chuẩn hơn nhiều (`3.1338` vs `11.9712`).

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`):
> Toi doan tren ca normal va dense eval, buoc bat CMC (+ bu chuyen dong camera) se tang HOTA va AssA manh nhat va giam IDSW nhieu nhat vi khi robot quay toan bo anh truot ngang hang chuc pixel lam dut gate IoU cua moi nguoi cung luc; Hungarian chi hon greedy rat it do ma tran cost sau gate IoU thua; con ByteTrack va ReID giup them khi che khuat va cat nhau (ro hon o dense), nen + ReID + CMC se dat HOTA cao nhat.

Số liệu trên **4 seed eval** (trích từ `results.json → B.eval_means`, dùng `q = 2.4, r = 0.03` từ A):

| bậc | HOTA eval normal | IDF1 (eval normal) | IDSW (eval normal) | HOTA eval dense |
|---|---:|---:|---:|---:|
| `IoU · greedy · 1 tầng` | 0.2999 | 0.3420 | 152.00 | 0.2654 |
| `IoU · Hungarian · 1 tầng` | 0.2990 | 0.3414 | 147.25 | 0.2620 |
| `+ ByteTrack 2 tầng` | 0.3030 | 0.3414 | 153.00 | 0.2702 |
| `+ ngoại hình (ReID)` | 0.3091 | 0.3470 | 143.25 | 0.2738 |
| `+ bù chuyển động camera` | 0.3664 | 0.3907 | 92.50 | 0.3249 |
| `+ ReID + CMC` | 0.3755 | 0.4042 | 85.00 | 0.3290 |

- **Bậc tăng HOTA nhiều nhất và cơ chế:** Bước bật **`+ bù chuyển động camera` (CMC)** tăng HOTA mạnh nhất trên `eval, normal`: từ `0.3030` (`+ ByteTrack 2 tầng`) lên `0.3664` (**`+0.0634`**), đồng thời đẩy `DetA` từ `0.4696 → 0.5551`, `AssA` từ `0.1968 → 0.2431`, `IDF1` từ `0.3414 → 0.3907`, và giảm `IDSW` từ `153.00 → 92.50`. Cơ chế: khi robot quay (ví dụ `0.05 rad/khung`), mọi vật trong ảnh đều trượt ngang hàng chục pixel (`f · tan(0.05) ≈ 30 px`), làm box dự đoán của Kalman trượt khỏi người thật và bị gate `min_iou = 0.2` cắt đứt đồng loạt; `cmc_warp` dời tâm box theo `H_yaw` đưa dự đoán về khớp lại khung ảnh mới. Kết hợp thêm ngoại hình (`+ ReID + CMC`) đưa HOTA eval lên cao nhất `0.3755` (`IDSW` giảm thêm xuống `85.00`).
- **Hungarian so với greedy:** Chênh lệch gần như bằng 0, thậm chí greedy nhỉnh hơn cực nhẹ (`0.2999` vs `0.2990` trên `eval, normal`, tức Hungarian `-0.0009`; `0.2654` vs `0.2620` trên `eval, dense`, tức `-0.0034`; tuy nhiên Hungarian giảm nhẹ `IDSW` trên `normal` từ `152.00 → 147.25`). Nguyên nhân: sau khi áp gate `min_iou = 0.2`, ma trận chi phí rất **thưa** — đa số mỗi hàng chỉ còn 0 hoặc 1 ứng viên hợp lệ, ít xảy ra xung đột dây chuyền; trong số ít cặp 2×2 chồng lấn nhau, việc cực tiểu hóa tổng `1 - IoU` tại một khung ảnh đơn lẻ cũng không chắc trùng khớp danh tính thật tốt hơn greedy.
- **`dense` có đổi kết luận không:** **Không đổi kết luận chính.** Trên `eval, dense`, CMC vẫn là bước nhảy áp đảo (`0.2702 → 0.3249`, `+0.0547`, `IDSW` giảm từ `225.50 → 138.50`) và `+ ReID + CMC` vẫn đạt HOTA cao nhất (`0.3290`, `IDF1 0.3716`, `IDSW 132.50`). Mọi chỉ số tuyệt đối đều giảm do đông người và che khuất nhiều hơn; đồng thời đóng góp của ByteTrack 2 tầng rõ nét hơn ở `dense` (`+0.0082` HOTA so với `+0.0040` ở `normal`) vì có nhiều box bị che một phần điểm thấp cần được cứu.
- **Đối chiếu dự đoán:** Khớp dự đoán về vai trò áp đảo của CMC, mức chênh rất nhỏ của Hungarian/greedy và vị trí số 1 của `+ ReID + CMC`; điểm thú vị ngoài dự đoán là `Hungarian` không hơn mà hơi thấp hơn `greedy` ở mức `0.001–0.003` HOTA.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`):
> Toi doan tren mat do normal (tu cau hinh + ReID + CMC), n_init=1 se tang FP nhung giam FN (tang DetA) do xac nhan track ngay khung dau, trong khi n_init=5 lam tre xac nhan 0.5s nen giam DetA va HOTA; con max_age=5 (0.5s) xoa track qua som khi bi cot/nguoi che nen IDSW tang manh va HOTA/IDF1 giam, trong khi max_age=30 hoac 60 giu track du qua che khuat ngan nen dat HOTA cao nhat (nhung 60 kho tang nhieu hon 30 do box du doan da troi xa gate IoU).

- **Cấu hình chọn, FP và IDSW so với mặc định (`eval, normal`, trung bình 4 seed, trích từ `results.json → C.eval_means`):**
  - Mặc định `n_init 3 · max_age 30`: `HOTA 0.3755`, `DetA 0.5560`, `AssA 0.2551`, `IDF1 0.4042`, `MOTA 0.6222`, `FP 3.25`, `IDSW 85.00`.
  - Chọn `n_init 1 · max_age 30`: `HOTA 0.3955` (`+0.0200`), `DetA 0.5921` (`+0.0361`), `AssA 0.2657`, `IDF1 0.4135`, `MOTA 0.6638`, `FP 2.75` (`-0.50`), `IDSW 95.25` (`+10.25`).
  - Lưu ý trên `tuning, normal`, khi giảm `n_init` từ `3 → 1` (ở `max_age = 30`), `FP` tăng mạnh từ `1.75 → 26.25` (do nhận ngay các detection nhiễu đơn lẻ) và `IDSW` tăng từ `82.25 → 91.00`, nhưng nhờ `FN` giảm sâu (`1603.25 → 1387.25`) nên `HOTA tuning` vẫn tăng từ `0.4010 → 0.4139`. Trên `eval`, detector ít detection giả đạt ngưỡng `new_thresh = 0.7` nên `FP` không tăng (`3.25 → 2.75`), còn `IDSW` vẫn tăng (`85.00 → 95.25`) đúng như xu hướng tuning.
  - **Giải thích `WARN` ngưỡng của verifier ở C:** `IDF1 eval` đạt `0.4135` (thấp hơn ngưỡng khuyến nghị `0.42` đúng `0.0065`, trong khi `IDF1 tuning` là `0.4388` và `HOTA eval` đạt `0.3955 >= 0.38`). Nguyên nhân do 4 seed eval của MSSV `2A202603776` có nhiều khoảng mất dấu dài vượt `max_age = 30` khi robot quay (`IDSW eval = 95.25` cao hơn `91.00` ở tuning), và khi bổ sung Re-ID dài hạn ở thí nghiệm D thì `IDF1 eval` lập tức tăng vọt lên `0.5677`.
- **Đánh đổi quan sát được (`tuning, normal`, trung bình 4 seed):**
  - `n_init` nhỏ (`1` so với `3` và `5` ở `max_age = 30`): giảm mạnh độ trễ xuất track khi người vừa vào khung (`DetA`: `0.6120` vs `0.5772` vs `0.5349`), nhưng đổi lại `FP` tăng (`26.25` vs `1.75` vs `1.50`) và `IDSW` tăng (`91.00` vs `82.25` vs `74.50`) vì các track ngắn chưa ổn định đã bị xuất ngay.
  - `max_age` ngắn (`5` khung = 0.5 s): xóa track quá sớm khi bị che bởi cột/người khác làm `IDSW` vọt lên (`109.75` ở `n_init=1`) và `IDF1` tụt mạnh (`0.3842` vs `0.4388` ở `max_age=30`). Tăng `max_age` lên `30` (3 s) khôi phục tốt che khuất ngắn; tăng tiếp lên `60` (6 s) gần như không cải thiện thêm (`HOTA 0.4132` vs `0.4139`, `IDSW 93.00` vs `91.00`) vì sau hơn 3 giây trôi tự do với `q = 2.4`, box dự đoán đã trôi lệch xa khỏi vị trí xuất hiện lại và trượt gate IoU. Dự đoán ban đầu hoàn toàn khớp kết quả.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` trên **4 seed tuning, mật độ `normal`**, cấu hình chọn ở C (`n_init 1 · max_age 30`, trích từ `results/diagnose_tuning.csv`):

| seed | id_changes | swap_0gap | gap_2_29 | reentry_30plus | while_turning | lookalike | lost_tracks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `383942` | 82 | 6 | 33 | 43 | 53 | 7 | 203 |
| `179243` | 84 | 5 | 38 | 41 | 59 | 12 | 194 |
| `989545` | 105 | 5 | 49 | 51 | 70 | 7 | 242 |
| `72521` | 109 | 9 | 59 | 41 | 66 | 14 | 230 |
| **Tổng (4 seed tuning)** | **380** | **25** | **179** | **176** | **248** | **40** | **869** |

- **Loại đổi ID nhiều nhất và giải thích:**
  - Hai nhóm mất dấu gián đoạn chiếm tới **93.4%** tổng số lần đổi ID: `gap_2_29` (`179/380 = 47.1%`, bị cột hoặc người khác che khuất ngắn từ 0.2–2.9 s khiến box dự đoán trôi lệch khỏi gate IoU dù track chưa bị xóa) và `reentry_30plus` (`176/380 = 46.3%`, mất dấu từ 3 s trở lên — vượt hẳn `max_age = 30`, nên track đã bị xóa và khi người đó quay lại khung hình phải cấp ID mới). Trong khi đó `swap_0gap` (đổi trực tiếp khi cắt nhau) chỉ còn `25/380 (6.6%)` nhờ đã bật ngoại hình BoT-SORT.
  - Về cờ ngữ cảnh, **`while_turning`** đi kèm tới **`248/380 (65.3%)`** số lần đổi ID: khi robot quay đầu, nhiều người đi ra khỏi trường nhìn (FOV) rồi quay lại sau 5–30 s, đồng thời phép xấp xỉ `cmc_warp` chỉ dời tâm theo góc quay (bỏ qua tịnh tiến và thay đổi kích thước/phối cảnh) khiến box dự đoán dễ trượt gate trong lúc mất dấu. Cờ **`lookalike`** chiếm `40/380 (10.5%)`.
- **Một ví dụ cụ thể từ `results/diagnose_tuning_events.csv` (kiểm tra trên `results/view_tuning0_normal.html`):**
  - `seed = 383942`, `t = 10.1 s`, `person = 8`, **`old_id = 15 → new_id = 21`**, `gap_frames = 34`, `turning = True`, `lookalike = False`.
  - Diễn biến quan sát trong trình xem (`view_tuning0_normal.html`, khung 66–102): ở `t = 6.6–8.0 s`, người số 8 đi ở phía trái ảnh (`x ≈ 304–346 px`) và được bám ổn định bởi track `#15`. Từ `t = 8.0 s`, robot quay liên tục (`yaw_rate` tăng từ `0.32` lên `0.52 rad/s`), đồng thời người số 8 bị che mất trong khoảng `t = 8.5–9.5 s`. Khi người này xuất hiện lại lúc `t = 9.9–10.1 s`, vị trí box trên ảnh đã dịch sang tận mép phải (`x ≈ 862–959 px`, lệch hơn 600 px); track `#15` đã mất dấu quá lâu/trượt khỏi gate IoU nên bị ngắt, và người số 8 nhận track mới `#21`.
- **Tracker cần thêm thông tin gì để sửa lỗi này:**
  1. **Thư viện ngoại hình dài hạn (long-term Re-ID gallery)** lưu đặc trưng EMA của các track `confirmed` đã bị xóa để nhận lại người cũ khi họ quay lại khung hình sau hơn `max_age` (sửa trực tiếp nhóm `reentry_30plus`).
  2. **Thông tin 3D trong hệ tọa độ world** (ước lượng độ sâu từ camera RGB-D / LiDAR hoặc chiếu mặt phẳng sàn kết hợp odometry đủ cả vận tốc tịnh tiến lẫn góc quay) thay vì chỉ bám hộp 2D ảnh và bù góc quay thuần túy — giúp dự đoán chính xác vị trí người lúc đi sau cột hoặc khi robot vừa chạy vừa quay (sửa nhóm `gap_2_29` và `while_turning`).

## 6. Thí nghiệm D (mở)

- **Giả thuyết** (chép nguyên văn `predictions.D.text` trong `results.json`):
  > Gia thuyet: vi diagnose cho thay reentry_30plus chiem 176/380 (46.3%) so lan doi ID (mat dau 50-300 khung khi robot quay ra roi quay lai, vuot max_age=30), bat Re-ID dai han bang reid_memory (>0) voi reid_lookup se giup nguoi quay lai khung hinh lay lai ID cu, lam giam manh IDSW va tang AssA, IDF1, HOTA tren ca normal va dense eval; tuy nhien reid_memory qua dai co nguy co nhan nham ID giua cac cap nguoi mac giong nhau (lookalike).

- **Các lần thử trên tuning** (chỉ thay đổi duy nhất khóa `reid_memory`, so với `C-chosen` có `HOTA tuning normal = 0.4139`, `dense = 0.3617`, trích từ `results.json → D.tuning_runs`):

| nhãn | thay đổi | HOTA tuning normal | IDF1 tuning normal | IDSW tuning normal | HOTA tuning dense |
|---|---|---:|---:|---:|---:|
| `C-chosen` | `reid_memory: 0` | 0.4139 | 0.4388 | 91.00 | 0.3617 |
| `reid-60` | `reid_memory: 60` (6 s) | 0.4430 | 0.4967 | 76.00 | 0.3887 |
| `reid-150` | `reid_memory: 150` (15 s) | 0.4714 | 0.5487 | 67.50 | 0.4106 |
| `reid-300` | `reid_memory: 300` (30 s) | 0.4891 | 0.5809 | 64.25 | 0.4261 |
| **`reid-600`** | `reid_memory: 600` (60 s) | **0.4926** | **0.5829** | **63.75** | **0.4293** |

- **Lý do chọn nhãn `reid-600` để `--final`:** `HOTA tuning` tăng đơn điệu theo `reid_memory` ở cả hai mật độ (`normal`: `0.4139 → 0.4926`, `dense`: `0.3617 → 0.4293`) và đạt đỉnh tại `reid-600` (phủ trọn toàn bộ các khoảng vắng mặt 100–400 khung đã thấy trong `diagnose_tuning_events.csv`).
- **Thay đổi** (nội dung tệp `src/robot/configs/D-reid600.json`):
```json
{
  "reid_memory": 600
}
```

- **Kết quả tổng hợp tuning và eval (`D --final`, trung bình 4 seed, trích từ `results.json → D.final.means`):**

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| `C-chosen` | 0.4139 | 0.3617 | 0.3955 | 0.3476 | 95.25 |
| **`reid-600`** | **0.4926** | **0.4293** | **0.4814** | **0.4261** | **66.50** |

  Các chỉ số bổ sung trên `eval` (trung bình 4 seed):
  - `normal`: `AssA` tăng `0.2657 → 0.3925` (`+0.1268`), `IDF1` tăng `0.4135 → 0.5677` (`+0.1542`), `MOTA` `0.6638 → 0.6696`, `IDSW` giảm `95.25 → 66.50` (`-30.2%`).
  - `dense`: `AssA` tăng `0.2253 → 0.3388` (`+0.1135`), `IDF1` tăng `0.3811 → 0.5225` (`+0.1414`), `MOTA` `0.5981 → 0.6039`, `IDSW` giảm `151.00 → 110.00` (`-27.2%`).

- **Kết luận và cơ chế:** Giả thuyết được kiểm chứng rõ rệt trên cả `normal` và `dense` eval. Khi bật `reid_memory = 600`, phân tích `diagnose` lại trên 4 seed tuning cho thấy nhóm **`reentry_30plus` giảm từ 176 xuống còn 69** (`-60.8%`), kéo tổng số lần đổi ID từ `380` xuống `273` (`while_turning` giảm từ `248` xuống `148`), trong khi `swap_0gap` (`25`) và `gap_2_29` (`179`) giữ nguyên (vì `reid_lookup` chỉ tác động khi sinh track mới sau khi track cũ đã bị xóa). Điều này chứng minh phần tăng HOTA (`+0.0859` eval normal, `+0.0785` eval dense) đến hoàn toàn từ `AssA` (giữ danh tính dài hạn), còn `DetA` giữ nguyên (`0.5921` vs `0.5913`).

## 7. Metric

**Một chỗ MOTA và IDF1 / HOTA kể hai câu chuyện khác nhau trong số liệu của bài:**

1. **Ví dụ rõ nhất — Thí nghiệm D (`eval, normal`, trung bình 4 seed):** so giữa `C-chosen` và `reid-600`:
   - **`IDF1`** tăng vọt **`+0.1542`** (`0.4135 → 0.5677`) và **`HOTA`** tăng **`+0.0859`** (`0.3955 → 0.4814`, nhờ `AssA` nhảy từ `0.2657 → 0.3925`).
   - Nhưng **`MOTA`** gần như đứng yên: chỉ tăng **`+0.0058`** (`0.6638 → 0.6696`).
   - **Vì sao:** $\text{MOTA} = 1 - (\text{FN} + \text{FP} + \text{IDSW})/\text{GT}$ chủ yếu đo chất lượng phát hiện. Ở đây `TP` (`3422.25`), `FN` (`1590.75`) và `FP` (`2.75`) hoàn toàn không đổi; giảm được `28.75` lần `IDSW` trên tổng `GT = 5013` khung-người chỉ làm MOTA tăng $28.75 / 5013 \approx 0.0057$. Trong khi đó, `IDF1` ghép mỗi người với **một** ID duy nhất trên toàn chuỗi 60 giây và `HOTA` lấy trung bình nhân $\sqrt{\text{DetA}\cdot\text{AssA}}$, nên phản ánh trung thực bước tiến lớn về duy trì danh tính dài hạn.
2. **Ví dụ bổ sung — Thí nghiệm B (`eval, normal`, trung bình 4 seed):** khi bật ByteTrack (`IoU · Hungarian · 1 tầng` → `+ ByteTrack 2 tầng`), `MOTA` tăng khá rõ **`+0.0229`** (`0.4903 → 0.5132`) nhờ cứu thêm `125.5` phát hiện bị che (`FN: 2410 → 2284.5`), nhưng `IDF1` **không hề tăng** (`0.3414 → 0.3414`) và `AssA` còn giảm nhẹ (`0.1995 → 0.1968`) vì `IDSW` tăng (`147.25 → 153.00`) do các detection điểm thấp đôi khi ghép lệch khi chưa có CMC.

## 8. Bonus · Re-ID dài hạn (`reid_lookup`)

- **Kiểm thử hàm:** `reid_lookup` đã cài đặt trong `src/robot/robot_lab/solution.py` và vượt qua `test_bonus_reid_lookup` trong `python -m pytest -q tests` (`27 passed`).
- **Tác động định lượng khi bật `reid_memory = 600` (trong thí nghiệm D, `reid_dist = 0.15` mặc định, trung bình 4 seed eval):**
  - `eval, normal`: `IDSW` giảm `95.25 → 66.50` (`-28.75`), `IDF1` tăng `0.4135 → 0.5677` (`+0.1542`), `HOTA` tăng `0.3955 → 0.4814` (`+0.0859`), tổng số track sinh ra `n_tracks` giảm mạnh từ `106.50 → 53.75` (sát với số người thật `gt_tracks = 29.75` hơn nhiều).
  - `eval, dense`: `IDSW` giảm `151.00 → 110.00` (`-41.00`), `IDF1` tăng `0.3811 → 0.5225` (`+0.1414`), `HOTA` tăng `0.3476 → 0.4261` (`+0.0785`), `n_tracks` giảm `154.50 → 75.75`.
- **Soi trường hợp hai người mặc giống nhau (`lookalike` / twins trên 4 seed tuning, mật độ `normal`):**
  - Trong mô phỏng có 2 cặp người mặc giống nhau ở mỗi seed (ví dụ `seed 383942` có các cặp `(24, 25)` và `(0, 1)`). Khi kiểm tra các sự kiện **cùng một `track_id` bị gán chéo giữa hai người trong cùng cặp sinh đôi**, số lần nhầm chéo trên 4 seed tuning **tăng từ 9 lần** (`C-chosen`, chủ yếu xảy ra lúc hai người cắt sát nhau) lên **15 lần** (`reid-600`).
  - Cụ thể, `reid_lookup` tạo ra các ca "cướp ID từ gallery" mới giữa hai người sinh đôi: tại `seed 383942, t = 33.9 s`, track `#31` (trước đó của `person 25`, đã bị xóa vào gallery) bị gán lại cho người mặc giống là `person 24`; tương tự tại `seed 179243, t = 40.5 s`, track `#30` (`person 25`) bị gán nhầm cho `person 24`. Điều này cũng lý giải vì sao `AssPr` giảm nhẹ trên `eval, normal` (`0.8194 → 0.7927`) và `eval, dense` (`0.8129 → 0.7729`) dù `AssRe` tăng vọt (`0.2802 → 0.4162` ở `normal`).
  - **Nhận xét đánh đổi:** `reid_lookup` không có ràng buộc không gian nên chắc chắn đánh đổi một lượng nhỏ độ chính xác ghép cặp (`AssPr`) ở các cặp mặc giống nhau; tuy vậy, do chỉ có 2 cặp sinh đôi trong khoảng 30 người còn lỗi `reentry_30plus` xảy ra phổ biến (`176 → 69`), mức lợi về `AssRe`, `IDF1`, `HOTA` và `IDSW` vẫn vượt trội hoàn toàn. Nếu mở rộng thực tế, cần siết `reid_dist` nhỏ hơn hoặc bổ sung điều kiện khoảng cách/vùng khả dĩ theo thời gian mất dấu để giảm nhầm chéo `lookalike`.

---

# Nhánh phụ · AV (giờ cao điểm trên AI20K-AV-SIM)

- MSSV: `2A202603776` (seed tuning `[767819, 505941, 675889, 293776]`, seed eval `[469080, 735078, 438314, 651082]`)
- Kiểm thử `src/av/`: `python -m pytest -q tests` → **`24 passed in 0.52s`** (7 TODO bắt buộc + Bonus `oru_reupdate`).

## 2. Bộ lọc · thí nghiệm A (AV)

**Dự đoán ban đầu** (`predictions.A.text` trong `src/av/results.json`):
> Toi doan o mac dinh (sigma_a=1, r_scale=1) tren mat do normal, bo loc se qua tu tin (overconfident, NIS_mean >> 2) vi nhieu do LiDAR thuc lon hon danh dinh va xe may luon nhanh, khien cong Mahalanobis 9.21 loai nham phep do dung va giam HOTA; tang r_scale len 2-3 va sigma_a len 2-4 se dua NIS_mean ve gan 2 (consistent) va tang HOTA ro ret.

| | cấu hình | HOTA tuning (normal) | HOTA eval (normal) | NIS_mean eval (normal) | IDSW eval (normal) |
|---|---|---:|---:|---:|---:|
| mặc định | `σa 1 · σR×1` | 0.4351 | 0.3739 | 2.7200 (`overconfident`) | 56.00 |
| chọn | `σa 4 · σR×3` | 0.5883 | 0.5481 | 0.6030 (`underconfident`) | 9.50 |

- **NIS và đồng tỉ lệ $\sigma_a / \sigma_R$:** Ở mặc định `σa 1 · σR×1`, bộ lọc `overconfident` (`NIS_mean eval = 2.7200 > 2.4`), làm cổng Mahalanobis $\chi^2_{0.99} = 9.21$ loại nhầm nhiều phép đo thật khi xe máy lượn hoặc LiDAR bị nhiễu lệch tâm (`IDSW = 56.00`). Khi chọn `σa 4 · σR×3`, `HOTA eval` tăng vọt `+0.1742` (`0.3739 → 0.5481`) và `IDSW` giảm mạnh xuống `9.50`, dù `NIS_mean` giảm xuống `0.6030` (`underconfident < 1.6`): bộ lọc phải nới rộng $S$ hơn nhiễu trung bình để tránh cắt đuôi các ngoại lệ không Gauss. Khác hẳn nhánh Robot (IoU không phụ thuộc $P$), trên AV hai ô cùng tỉ lệ $\sigma_a/\sigma_R$ như `σa 1 · σR×1` (`HOTA tuning 0.4351`, `NIS 2.6553`) và `σa 2 · σR×2` (`HOTA tuning 0.5678`, `NIS 1.0637`) cho **HOTA chênh tới `+0.1327`** vì cổng Mahalanobis $y^\top S^{-1} y \le 9.21$ phụ thuộc trực tiếp vào độ lớn tuyệt đối của $S$.

## 3. Liên kết · thí nghiệm B (AV)

**Dự đoán ban đầu** (`predictions.B.text` trong `src/av/results.json`):
> Toi doan tren ca normal va dense eval (voi sigma_a=4, r_scale=3 tu A), buoc bat + ByteTrack 2 tang se tang HOTA ro nhat nho giu lai cac phep do LiDAR diem thap cua xe bi xe buyt che mot phan hoac o xa; Hungarian va greedy chenh rat it vi xe trong he world khong chong len nhau nen ma tran cost sau gate rat thua; con Mahalanobis se nhinh hon hoac ngang Euclid 2m nho cong thich ung theo do bat dinh P.

Số liệu trung bình 4 seed **eval** (`src/av/results.json → B.eval_means`):

| bậc | HOTA eval normal | IDF1 (eval normal) | IDSW (eval normal) | HOTA eval dense |
|---|---:|---:|---:|---:|
| `Euclid 2 m · greedy · 1 tầng` | 0.5060 | 0.5650 | 11.50 | 0.4902 |
| `Mahalanobis · greedy · 1 tầng` | 0.5160 | 0.5801 | 11.00 | 0.4912 |
| `Mahalanobis · Hungarian · 1 tầng` | 0.5195 | 0.5824 | 11.00 | 0.4668 |
| **`+ ByteTrack 2 tầng`** *(chọn trên tuning)* | **0.5481** | **0.6254** | **9.50** | **0.5142** |
| `Euclid 2 m · Hungarian · 2 tầng` | 0.5536 | 0.6311 | 8.00 | 0.5331 |

- **Nhận xét:** Bậc tăng HOTA lớn nhất trên thang B là **`+ ByteTrack 2 tầng`** (`+0.0286` trên `eval, normal`: `0.5195 → 0.5481`; và `+0.0474` trên `eval, dense`: `0.4668 → 0.5142`) nhờ cứu các tia LiDAR điểm thấp (`0.1–0.5`) của xe bị xe buýt che một phần hoặc ở tầm xa. Hungarian và greedy chênh rất nhỏ ở `normal` (`0.5195` vs `0.5160`, `+0.0035`) do xe tách nhau trong hệ world nên ma trận sau gate thưa. Đáng chú ý, khi đã chọn `σa = 4, σR×3` (làm cổng Mahalanobis mở khá rộng và `FP` tăng lên `15.75` ở `normal`, `11.75` ở `dense`), `Euclid 2 m · Hungarian · 2 tầng` trên eval đạt HOTA nhỉnh hơn nhẹ (`0.5536` normal, `0.5331` dense) do cổng cứng 2 m chặn bớt bóng ma/xe lân cận.

## 4. Vòng đời · thí nghiệm C & D (ORU) (AV)

- **Thí nghiệm C** (`predictions.C.text`: dự đoán `n_init` nhỏ giảm trễ nhưng tăng FP, `max_age=3` làm tăng IDSW còn `10/40` giữ track qua che khuất): cấu hình chọn trên tuning là `n_init 1 · max_age 40` (`HOTA tuning 0.6014` vs mặc định `0.5883`; `HOTA eval 0.5503` vs `0.5481`, `MOTA eval 0.5883` vs `0.5231`, nhưng đổi lại `FP eval` tăng mạnh `15.75 → 52.25` và `IDSW eval` tăng `9.50 → 21.00` do giữ track "bóng ma" tới 4 s khi $P$ phình to).
- **Thí nghiệm D (`oru: true`, tệp `src/av/configs/D-oru.json`, nhãn `oru-on`):**
  - Trên `eval, normal`: `HOTA` tăng `0.5503 → 0.5660` (`+0.0157`), `AssA` tăng `0.5383 → 0.5764`, `IDF1` tăng `0.6189 → 0.6476`, `FP` giảm `52.25 → 45.75`, `RMSE_pos` giảm nhẹ `0.3000 → 0.2955` (`RMSE_vel`: `1.3130 → 1.3075`), `IDSW` gần như giữ nguyên (`21.00 → 22.00`).
  - Trên `eval, dense`: `HOTA` đi ngang (`0.5326 → 0.5334`), `IDF1` tăng `0.6212 → 0.6358`, nhưng `IDSW` tăng `37.50 → 57.00` do các phép đo ảo thu nhỏ hiệp phương sai $P$ sau che khuất khiến những cú lượn gấp của xe máy ở mật độ dày dễ trượt cổng hơn.

## 5. Lỗi còn lại · `diagnose` (AV)

Tổng hợp 4 seed tuning (`normal`, cấu hình C, trích từ `src/av/results/diagnose_tuning.csv`):
`id_changes = 59`, trong đó `swap_0gap = 25` (`42.4%`), `gap_2_10 = 16` (`27.1%`), `gap_11plus = 18` (`30.5%`); theo loại vật: `bike = 39` (`66.1%`), `car_bus = 20` (`33.9%`); cờ ngữ cảnh: `pair_bikes = 23` (`39.0%`), `after_occlusion = 20` (`33.9%`), `lost_tracks = 1647`.
- **Ví dụ cụ thể từ `src/av/results/diagnose_tuning_events.csv` (kiểm tra trên `src/av/results/view_tuning0_normal.html`):** `seed = 767819`, `t = 16.2 s`, `actor = 7` (`car`), `old_id = 13 → new_id = 6`, `gap_steps = 20`, `after_occlusion = True` — ô tô bị xe buýt dừng đón khách che mất 2 s, khi ló ra bị đổi ID vì mô hình vận tốc không đổi chỉ dùng vị trí tâm 2D không có kích thước/hướng xe hay nhận diện ngoại hình LiDAR.

## So sánh hai nhánh (ROBOT vs AV)

Thang B của hai nhánh tăng mạnh ở **những bước khác nhau** vì **nguyên nhân gốc rễ phá hỏng liên kết ở hai bài toán hoàn toàn khác nhau**:
- Ở **nhánh ROBOT (camera 2D gắn trên robot di chuyển)**, bước tăng HOTA áp đảo nhất là **`+ bù chuyển động camera (CMC)`**: trên `eval, normal`, bật CMC kéo `HOTA` nhảy từ `0.3030` (`+ ByteTrack 2 tầng`) lên `0.3664` (**`+0.0634`**) và cắt `IDSW` từ `153.00 → 92.50` (trên `dense`: `0.2702 → 0.3249`, `+0.0547`), trong khi bật ByteTrack 2 tầng trước đó chỉ tăng `+0.0040` (`0.2990 → 0.3030`). Lý do là tracker chạy trong hệ **tọa độ ảnh 2D**: mỗi cú quay của robot làm toàn bộ khung ảnh trượt ngang hàng chục pixel, cắt đứt đồng loạt chồng lấn IoU của tất cả người đi bộ trước khi các cơ chế khác kịp phát huy.
- Ngược lại, ở **nhánh AV (LiDAR đã chuyển sang hệ tọa độ world cố định)**, chuyển động tự quay của xe ego đã được khử hoàn toàn nhờ phép biến đổi `to_world` từ tư thế ego, nên không có lỗi "trượt khung ảnh". Điểm nghẽn chính phá vỡ liên kết ở AV là **che khuất một phần sau xe buýt dừng và tầm xa** khiến điểm tin cậy LiDAR rơi xuống mức thấp (`0.1–0.5`). Do đó, bước tăng HOTA lớn nhất trên thang B của AV lại là **`+ ByteTrack 2 tầng`**: trên `eval, normal`, HOTA nhảy từ `0.5195` (`Mahalanobis · Hungarian · 1 tầng`) lên `0.5481` (**`+0.0286`**, `IDF1: 0.5824 → 0.6254`), và trên `eval, dense` nhảy tới **`+0.0474`** (`0.4668 → 0.5142`, `IDF1: 0.5395 → 0.6098`).
