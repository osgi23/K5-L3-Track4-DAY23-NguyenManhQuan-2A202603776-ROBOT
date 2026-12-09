"""Day 23 · Robot · các hàm bạn viết (TODO 1-8).

Mỗi TODO là một hàm nhỏ (5-20 dòng). ``tracker.py`` (given) gọi các hàm này theo đúng
vòng lặp tracking-by-detection: predict → (bù chuyển động camera) → cost → gán → update →
vòng đời. Chạy test của từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước trong file này
* Box ảnh: ``[x1, y1, x2, y2]`` (pixel). Trạng thái KF của một track:
  ``x = [cx, cy, w, h, vcx, vcy, vw, vh]`` (tâm, kích thước, và vận tốc của chúng, px và px/s).
* Phép đo: ``z = [cx, cy, w, h]``, nên ``H = [I4 | 0]``.
* Cost càng nhỏ càng giống. ``INF_COST`` nghĩa là "cặp này bị gate loại, không được ghép".
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6

__all__ = ["kf_predict", "kf_update", "iou_cost", "associate", "lifecycle_step", "two_stage_associate",
           "fuse_appearance", "ema_update", "cmc_warp", "INF_COST"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict của Kalman filter với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái gồm ``n`` đại lượng vị trí rồi ``n`` vận tốc tương ứng: ``x = [p (n), v (n)]``.
    Mô hình: ``p' = p + v dt``, ``v' = v`` và một gia tốc trắng chưa biết, độ lệch chuẩn
    ``sigma_a`` mỗi trục (discrete white-noise acceleration).

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,) trạng thái. P: (2n, 2n) hiệp phương sai. dt: bước thời gian (s).
        sigma_a: số hoặc mảng (n,) độ lệch chuẩn gia tốc mỗi trục.

    Returns:
        ``(x_pred, P_pred)``, mảng mới (không sửa ``x``, ``P`` đầu vào).
    """
    # >>> TODO 1
    # Chuyển đầu vào sang float để tránh sửa trực tiếp mảng gốc
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    n = x.shape[0] // 2
    I = np.eye(n)

    # Ma trận chuyển trạng thái F (vận tốc không đổi: p' = p + v*dt, v' = v)
    F = np.block([[I, dt * I], [np.zeros((n, n)), I]])

    # Ma trận nhiễu quá trình Q từ gia tốc trắng sigma_a theo từng trục
    G = np.vstack([0.5 * (dt ** 2) * I, dt * I])
    sig = np.broadcast_to(np.asarray(sigma_a, dtype=float), (n,))
    Q = G @ np.diag(sig ** 2) @ G.T

    # Dự đoán trạng thái và hiệp phương sai (độ bất định tăng thêm Q)
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred
    # <<< TODO 1


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H):
    """Bước update: trộn dự đoán với phép đo theo độ bất định của từng bên.

    * innovation ``y = z - H x``, ``S = H P H^T + R``, gain ``K = P H^T S^-1``
    * ``x' = x + K y``
    * dạng Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T`` (luôn đối xứng, xác định dương)
    * ``NIS = y^T S^-1 y``: nếu bộ lọc trung thực, trung bình NIS ≈ số chiều của z.

    Returns:
        ``(x_new, P_new, nis)``.
    """
    # >>> TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    H = np.asarray(H, dtype=float)

    # Sai lệch dự đoán (innovation) y và hiệp phương sai sai lệch S
    y = z - H @ x
    S = H @ P @ H.T + R

    # Hệ số Kalman K = P H^T S^{-1} (giải hệ tuyến tính ổn định hơn nghịch đảo trực tiếp)
    K = np.linalg.solve(S.T, (P @ H.T).T).T

    # Cập nhật trạng thái và hiệp phương sai theo dạng Joseph (giữ đối xứng, xác định dương)
    x_new = x + K @ y
    I_KH = np.eye(x.shape[0]) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T

    # Tính NIS = y^T S^{-1} y để kiểm tra mức độ trung thực của bộ lọc
    nis = float(y @ np.linalg.solve(S, y))
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def iou_cost(track_boxes, det_boxes, min_iou=0.2):
    """Ma trận cost ``1 - IoU`` giữa box dự đoán của track và box detection, có gate.

    ``IoU = diện tích giao / diện tích hợp``. Cặp có ``IoU < min_iou`` nhận ``INF_COST``.

    Args:
        track_boxes: (T, 4). det_boxes: (D, 4). Box ``[x1, y1, x2, y2]``.

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    tb = np.asarray(track_boxes, dtype=float).reshape(-1, 4)
    db = np.asarray(det_boxes, dtype=float).reshape(-1, 4)
    if tb.shape[0] == 0 or db.shape[0] == 0:
        return np.zeros((tb.shape[0], db.shape[0]), dtype=float)

    # Tọa độ hình chữ nhật giao nhau giữa mọi cặp (track, detection)
    x1 = np.maximum(tb[:, None, 0], db[None, :, 0])
    y1 = np.maximum(tb[:, None, 1], db[None, :, 1])
    x2 = np.minimum(tb[:, None, 2], db[None, :, 2])
    y2 = np.minimum(tb[:, None, 3], db[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    # Diện tích hợp và IoU
    area_t = np.maximum(0.0, tb[:, 2] - tb[:, 0]) * np.maximum(0.0, tb[:, 3] - tb[:, 1])
    area_d = np.maximum(0.0, db[:, 2] - db[:, 0]) * np.maximum(0.0, db[:, 3] - db[:, 1])
    union = area_t[:, None] + area_d[None, :] - inter
    iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)

    # Áp gate min_iou: cặp quá ít chồng lấn nhận INF_COST
    return np.where(iou < min_iou, INF_COST, 1.0 - iou)
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp: lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột đó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép (đó là gate).

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``: ``matches`` là list ``(row, col)``
        tăng dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    c = np.asarray(cost, dtype=float)
    n_rows, n_cols = c.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    if method == "hungarian":
        # Áp gate TRƯỚC khi gọi Hungarian để ưu tiên ghép tối đa số cặp hợp lệ
        gated = np.where(c > max_cost, INF_COST, c)
        rows, cols = linear_sum_assignment(gated)
        matches = [(int(r), int(k)) for r, k in zip(rows, cols) if c[r, k] <= max_cost]
        matches.sort(key=lambda pair: pair[0])
    elif method == "greedy":
        # Lặp chọn cặp có cost nhỏ nhất còn lại (<= max_cost), rồi loại hàng và cột đó
        work = c.copy()
        matches = []
        while True:
            idx = int(np.argmin(work))
            r, k = divmod(idx, n_cols)
            if work[r, k] > max_cost:
                break
            matches.append((r, k))
            work[r, :] = np.inf
            work[:, k] = np.inf
        matches.sort(key=lambda pair: pair[0])
    else:
        raise ValueError(f"Unsupported association method: {method}")

    matched_rows = {r for r, _ in matches}
    matched_cols = {k for _, k in matches}
    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [k for k in range(n_cols) if k not in matched_cols]
    return matches, unmatched_rows, unmatched_cols
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=30):
    """Cập nhật vòng đời của một track sau một khung (sửa tại chỗ và trả lại ``track``).

    ``track`` có ``state`` ∈ {"tentative", "confirmed", "deleted"}, ``hits`` (số lần được ghép)
    và ``time_since_update`` (số khung liên tiếp không được ghép).

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; track "tentative" đủ ``n_init``
      lần ghép thì thành "confirmed".
    * Không được ghép: ``time_since_update += 1``; track "tentative" bị xoá ngay (DeepSORT);
      track "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    # >>> TODO 5
    if matched:
        track["hits"] += 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"
    else:
        track["time_since_update"] += 1
        if track["state"] == "tentative":
            # Track mới chưa xác nhận mà bị trượt ngay thì loại bỏ để giảm FP
            track["state"] = "deleted"
        elif track["state"] == "confirmed" and track["time_since_update"] > max_age:
            # Track đã xác nhận chỉ bị xóa khi mất dấu vượt quá max_age khung liên tiếp
            track["state"] = "deleted"
    return track
    # <<< TODO 5


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.6, low=0.1, method="hungarian",
                        max_cost_1=0.8, max_cost_2=0.5):
    """Ghép hai tầng kiểu ByteTrack: detection điểm thấp vẫn có giá trị.

    1. Tầng 1: mọi track trong ``track_idx`` với detection có ``score >= high``,
       gate ``max_cost_1``.
    2. Tầng 2: track còn lại của tầng 1 với detection ``low <= score < high``, gate chặt hơn
       ``max_cost_2`` (detection điểm thấp dễ là nhiễu, nên chỉ nhận khi rất khớp).
    3. Detection điểm thấp không được ghép thì bỏ (không sinh track mới).

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.
        track_idx: list chỉ số track tham gia. det_scores: (D,) điểm của mọi detection.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc (không phải chỉ số
        trong list con); ``matches`` là list ``(track, det)``.
    """
    # >>> TODO 6
    scores = np.asarray(det_scores, dtype=float)
    track_idx = list(track_idx)
    high_dets = [int(j) for j, s in enumerate(scores) if s >= high]
    low_dets = [int(j) for j, s in enumerate(scores) if low <= s < high]

    # Tầng 1: ghép mọi track với detection điểm cao (score >= high)
    if track_idx and high_dets:
        m1, ur1, uc1 = associate(cost_fn(track_idx, high_dets), method=method, max_cost=max_cost_1)
        matches_1 = [(track_idx[r], high_dets[k]) for r, k in m1]
        rem_tracks = [track_idx[r] for r in ur1]
        unmatched_high = [high_dets[k] for k in uc1]
    else:
        matches_1 = []
        rem_tracks = list(track_idx)
        unmatched_high = list(high_dets)

    # Tầng 2: ghép các track còn dư với detection điểm thấp (low <= score < high) bằng gate chặt hơn
    if rem_tracks and low_dets:
        m2, ur2, _ = associate(cost_fn(rem_tracks, low_dets), method=method, max_cost=max_cost_2)
        matches_2 = [(rem_tracks[r], low_dets[k]) for r, k in m2]
        unmatched_tracks = [rem_tracks[r] for r in ur2]
    else:
        matches_2 = []
        unmatched_tracks = list(rem_tracks)

    # Trả chỉ số gốc; detection điểm thấp dư bị bỏ (không sinh track mới)
    matches = sorted(matches_1 + matches_2, key=lambda pair: pair[0])
    return matches, unmatched_tracks, unmatched_high
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
def fuse_appearance(iou_c, track_emb, det_emb, proximity=0.5, app_thresh=0.25):
    """Trộn cost vị trí (1 - IoU) với cost ngoại hình theo luật của BoT-SORT.

    ``d_app = 1 - cos(track_emb, det_emb)`` (vector đã chuẩn hoá độ dài 1).
    * ``d_app`` bị đặt = 1 (vô dụng) khi ``d_app > app_thresh`` **hoặc** ``iou_c > proximity``
      (hai box ở quá xa nhau thì không tin ngoại hình);
    * còn lại ``d_app = d_app / 2``;
    * ``cost = min(iou_c, d_app)``. Giữ ``INF_COST`` của ``iou_c`` nếu gate IoU đã loại cặp đó.

    Args:
        iou_c: (T, D) cost từ TODO 3. track_emb: (T, E). det_emb: (D, E).
    """
    # >>> TODO 7
    iou_c = np.asarray(iou_c, dtype=float)
    if iou_c.size == 0:
        return iou_c.copy()

    # Chuẩn hóa vector đặc trưng và tính khoảng cách cosine: d_app = 1 - cos(e, f)
    te = np.asarray(track_emb, dtype=float)
    de = np.asarray(det_emb, dtype=float)
    te = te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-12)
    de = de / np.maximum(np.linalg.norm(de, axis=1, keepdims=True), 1e-12)
    d_app = 1.0 - np.clip(te @ de.T, -1.0, 1.0)

    # Luật BoT-SORT: chỉ tin ngoại hình khi box đủ gần (<= proximity) và đủ giống (<= app_thresh)
    invalid = (d_app > app_thresh) | (iou_c > proximity)
    d_app = np.where(invalid, 1.0, d_app / 2.0)

    # Lấy min(iou_c, d_app), đồng thời giữ nguyên INF_COST cho các cặp đã bị gate IoU loại
    cost = np.minimum(iou_c, d_app)
    return np.where(iou_c >= INF_COST, INF_COST, cost)
    # <<< TODO 7


def ema_update(track_emb, det_emb, alpha=0.9):
    """Cập nhật đặc trưng ngoại hình của track: ``e = alpha e + (1 - alpha) f``, rồi chuẩn hoá.

    Track chưa có đặc trưng (``track_emb is None``) lấy ``det_emb``. Kết quả luôn được chuẩn hoá về độ dài 1,
    kể cả lần đầu. (Thuộc TODO 7.)
    """
    # >>> TODO 7b
    f = np.asarray(det_emb, dtype=float)
    e = f.copy() if track_emb is None else alpha * np.asarray(track_emb, dtype=float) + (1.0 - alpha) * f
    norm = float(np.linalg.norm(e))
    return e / norm if norm > 0.0 else e
    # <<< TODO 7b


# ----------------------------------------------------------------------------- TODO 8
def cmc_warp(x, Hmat):
    """Bù chuyển động camera: dời tâm box dự đoán theo homography ``Hmat`` (3x3).

    Robot quay → cả ảnh trượt ngang. ``Hmat`` (cho sẵn, từ yaw odometry) biến điểm ảnh khung
    trước sang khung này. Dời tâm ``(cx, cy)`` theo ``Hmat`` (toạ độ thuần nhất, chia cho
    thành phần thứ ba); giữ nguyên ``w, h`` và vận tốc. Trả trạng thái mới, không sửa ``x``.

    Đây là phép **xấp xỉ chỉ dời tâm** (đủ cho cú quay nhỏ mỗi khung). BoT-SORT dời cả trạng thái và
    hiệp phương sai theo phép biến đổi ảnh ước lượng từ feature; ở đây yaw lấy từ odometry.
    """
    # >>> TODO 8
    x_new = np.asarray(x, dtype=float).copy()
    Hmat = np.asarray(Hmat, dtype=float)

    # Chiếu tâm box (cx, cy, 1) qua ma trận homography Hmat rồi chia cho thành phần thứ ba
    p = Hmat @ np.array([x_new[0], x_new[1], 1.0])
    x_new[0] = p[0] / p[2]
    x_new[1] = p[1] / p[2]
    return x_new
    # <<< TODO 8


# ============================================================================= BONUS (không bắt buộc)
def reid_lookup(gallery, det_emb, max_dist=0.15):
    """BONUS · Re-ID dài hạn: người ra khỏi khung hình rồi quay lại có lấy lại được ID cũ không?

    ``gallery`` là list ``(track_id, emb)`` của các track "confirmed" đã bị xoá gần đây (đặc trưng EMA,
    độ dài 1). Tìm phần tử có ``1 - cos(emb, det_emb)`` nhỏ nhất; trả ``track_id`` nếu khoảng cách đó
    ``<= max_dist``, ngược lại ``None``. Bật bằng ``Config(appearance=True, reid_memory=...)``.
    Cảnh báo: hai người mặc giống nhau sẽ bị nhận nhầm. Đo cả IDSW lẫn HOTA trước khi kết luận.
    """
    # >>> BONUS
    if not gallery:
        return None

    f = np.asarray(det_emb, dtype=float)
    fn = float(np.linalg.norm(f))
    if fn > 0.0:
        f = f / fn

    # Tìm track đã xóa gần nhất theo khoảng cách cosine 1 - cos(emb, det_emb)
    best_id = None
    best_dist = np.inf
    for tid, emb in gallery:
        e = np.asarray(emb, dtype=float)
        en = float(np.linalg.norm(e))
        if en > 0.0:
            e = e / en
        dist = float(1.0 - np.clip(np.dot(e, f), -1.0, 1.0))
        if dist < best_dist:
            best_dist = dist
            best_id = tid

    return best_id if best_dist <= max_dist else None
    # <<< BONUS
