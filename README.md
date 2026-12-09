# Super Saiyan AR – biến hình real-time qua webcam

## Biến hình thành người trong ảnh (mặc định)

Gồng (hét / 2 nắm đấm / phím `t`) → biến thành người trong ảnh, gương mặt và tóc cử động theo bạn.
Gồng thêm lần nữa → đổi sang kiểu kế tiếp, quay vòng mãi. Phím `1`–`8` chọn thẳng kiểu:

1 Nguyên bản · 2 Super Saiyan · 3 Nữ hoàng băng · 4 Tiên lửa · 5 Thiên thần · 6 Mèo hồng · 7 Ác quỷ · 8 Hoa anh đào

Phím `p` đổi qua lại với kiểu Super Saiyan gốc.

| Trò (khi đã biến hình) | Cách làm |
|---|---|
| Bắn tim | Tim ngón tay (đầu cái + đầu trỏ chạm nhau) |
| Tim khổng lồ | Hai tay ghép thành hình trái tim, giữ một chút |
| Tự chụp ảnh | Giơ chữ V, đếm ngược 3 giây |
| Viết trong không khí | Chỉ ngón trỏ rồi vẽ, nét tan sau 6 giây |
| Cầu phép | Xòe bàn tay |
| Pháo hoa | Giơ ngón cái (like) |
| Phân thân | Tay rock (trỏ + út), làm lại để hợp nhất |
| Hôn gió | Đưa ngón tay lên miệng rồi đưa ra |
| Lấp lánh | Cười tươi |

Xử lý hoàn toàn trên máy; ảnh/video có dấu "AI filter".
Ảnh mẫu: tự đặt ảnh chân dung của bạn vào `assets/nguoi_yeu.jpg`, `nguoi_yeu_2.jpg`, `nguoi_yeu_3.jpg` (không kèm trong repo vì lý do riêng tư). Thêm/sửa kiểu trong `saiyan/looks.py`, các trò trong `saiyan/tricks.py`.
Chỉnh trong `saiyan/config.py`: `PERSONA_SHAPE` (giống khuôn mặt trong ảnh, 0–1), `PERSONA_COLOR` (màu da theo ánh sáng phòng, 0–1).

OpenCV + MediaPipe (Pose, Face Mesh, Hands, Selfie Segmentation) + Pygame mixer.
Chơi được cả khi **ngồi gần camera chỉ thấy mặt và tay**, lẫn khi đứng xa thấy toàn thân.

## 1. Cài đặt

> MediaPipe bản có `mp.solutions` cần **Python 3.9 – 3.12** (máy này dùng `/usr/bin/python3` = 3.9).

```bash
cd <repo-folder> && /usr/bin/python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## 2. Chạy

```bash
cd <repo-folder> && source .venv/bin/activate && python super_saiyan.py
```

macOS: lần đầu cần cấp quyền Camera (System Settings → Privacy & Security → Camera).

## 3. Các chiêu

| Chiêu | Cách làm |
|---|---|
| **Biến hình** | **HÉT TO** (há miệng thật rộng) · hoặc giơ **2 nắm đấm** trước camera · hoặc tư thế gồng toàn thân (nắm tay ở hông, khuỷu gập). Giữ ~1 giây để bắt đầu gồng, há miệng to thì gồng nhanh hơn |
| **Lên cấp** | Đã biến hình → gồng tiếp: Super Saiyan → **Super Saiyan 2** → **Super Saiyan Blue** |
| **Kamehameha** | Chụm **2 lòng bàn tay** sát nhau → quả cầu xanh lớn dần (KA… ME… HA… ME…). Bắn bằng cách **đẩy hai tay về phía camera**, hoặc **HÉT**, hoặc (toàn thân) duỗi thẳng tay sang ngang |
| **Genki Dama** | Giơ **2 bàn tay xòe lên cao quá đầu** → năng lượng từ khắp nơi đổ về quả cầu khổng lồ. **Hạ tay xuống** để ném → cầu lao vào camera và nổ tung |
| **Ki blast** | **Đẩy nhanh 1 bàn tay xòe** về phía camera → quả cầu năng lượng bay vào ống kính và nổ. **Vung tay thật nhanh** → bắn ngang theo hướng vung |
| **Bóng ảo** | Đang biến hình mà di chuyển nhanh → để lại các bóng mờ phía sau |
| **Kính đo sức mạnh** | Phím `c`: kính xanh gắn lên mắt hiện chỉ số sức mạnh, vượt 9000 thì vỡ kính |

Dòng chữ nhỏ dưới tên trạng thái cho biết đang thiếu gì. Bấm `d` để xem máy nhận bàn tay ra sao (FIST / OPEN).

## 4. Phím tắt

| Phím | Tác dụng |
|---|---|
| `h` | Hiện / ẩn bảng hướng dẫn chiêu (tự hiện 15 giây đầu) |
| `t` | Biến hình ngay / lên cấp tiếp |
| `k` / `g` / `b` | Bắn thử Kamehameha / Genki Dama / Ki blast |
| `c` | Bật / tắt kính đo sức mạnh |
| `a` | Bật / tắt bóng ảo |
| `f` | Đổi chất lượng hình: HIGH → MEDIUM → LOW (máy yếu thì giảm) |
| `v` | Bắt đầu / dừng quay video (không có HUD, không có tiếng) |
| `s` | Chụp ảnh (không có HUD) |
| `d` | Debug: hiện landmark mặt, tay, cơ thể |
| `r` | Reset |
| `q` / `ESC` | Thoát |

Video và ảnh lưu trong `recordings/`.

## 5. Hiệu ứng 3D

| Hiệu ứng | Mô tả | Chất lượng |
|---|---|---|
| Xóa phông + tối nền | Hậu cảnh nhòe và tối đi khi biến hình / tung chiêu → người nổi khối như chụp chân dung | MEDIUM+ |
| Chiếu sáng năng lượng | Hào quang, quả cầu, tia bắn hắt ánh sáng màu lên mặt và người | MEDIUM+ |
| Tia sáng thể tích | Các tia sáng tỏa ra từ nguồn năng lượng như xuyên qua khói bụi | HIGH |
| Méo nhiệt | Không khí lăn tăn quanh hào quang như hơi nóng | HIGH |
| Lệch màu, vignette, giật ống kính | Khi biến hình / nổ / bắn | MEDIUM+ |
| Quả cầu plasma 3D | Gradient, vòng năng lượng nghiêng xoay quanh, điểm phản chiếu, tia điện | luôn bật |
| Đá khối 3D | Mặt đá được chiếu sáng theo nguồn năng lượng, một số bay về phía ống kính | luôn bật |
| Hạt có chiều sâu | Hạt gần ống kính to và nhòe (bokeh), hạt xa nhỏ và chậm | luôn bật |
| Sóng xung kích mặt đất | Vòng elip lan trên sàn theo phối cảnh | luôn bật |

## 6. Cấu trúc thư mục

```
Ảo thuật/
├── super_saiyan.py        # file chạy
├── saiyan/
│   ├── config.py          # mọi thông số (ngưỡng cử chỉ, màu, chất lượng...)
│   ├── tracking.py        # webcam + MediaPipe
│   ├── gestures.py        # nhận cử chỉ: hét, nắm đấm, chụm tay, giơ tay...
│   ├── controllers.py     # logic: biến hình, Kamehameha, Genki Dama, Ki blast
│   ├── effects.py         # hạt, đá, hào quang, tia sét, tóc, bóng ảo, kính đo
│   ├── fx3d.py            # hiệu ứng chiều sâu kiểu điện ảnh
│   ├── moves_fx.py        # hình ảnh các chiêu
│   ├── renderer.py        # ghép mọi hiệu ứng
│   ├── hud.py             # thanh power, hướng dẫn
│   ├── audio.py           # âm thanh (tự tổng hợp nếu thiếu file)
│   └── app.py             # vòng lặp chính, phím tắt, quay video
├── assets/                # TẤT CẢ đều tùy chọn
│   ├── saiyan_hair.png    # tóc PNG nền trong suốt
│   ├── charge.mp3  transform.mp3  aura_loop.mp3
│   ├── kame_charge.mp3  kame_fire.mp3
│   └── genki_charge.mp3  genki_throw.mp3  kiblast.mp3  explosion.mp3
└── recordings/            # video + ảnh chụp
```

Thiếu file nào thì chương trình tự thay thế: tóc vẽ bằng OpenCV, âm thanh tổng hợp bằng numpy.

**Ảnh tóc `saiyan_hair.png`:** chỉnh `HAIR_ANCHOR` (vị trí chân tóc giữa trán trong ảnh) và `HAIR_WIDTH_RATIO` trong `saiyan/config.py`.

## 7. Tinh chỉnh (trong `saiyan/config.py`)

| Vấn đề | Chỉnh |
|---|---|
| Hét mà không gồng | giảm `SHOUT_MOUTH` (mặc định 0.45) |
| Nắm đấm không nhận | tăng `FIST_OPEN_MAX` (mặc định 1.05) |
| Kamehameha khó bắn khi đẩy tay | giảm `KAME_PUSH_SCALE` (mặc định 1.25) |
| Ki blast bắn lung tung | tăng `KIBLAST_PUSH_RATE` và `KIBLAST_SWIPE_SPEED` |
| Giật / FPS thấp | bấm `f`, hoặc giảm `WORK_W` (640), `INFER_W` (384), tăng `POSE_EVERY` (3) |
