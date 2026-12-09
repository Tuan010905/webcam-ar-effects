# Người Mèo AR – biến hình qua webcam mà vẫn giữ mặt mình

Nhân vật tự thiết kế, hình và tiếng tạo 100% bằng code.

```bash
cd <repo-folder> && .venv/bin/python mochi_kitty.py
```

Máy yếu: thêm `--width 960`. Tắt tiếng: `--mute`.

## Hai chế độ (phím `m`)

- **Người Mèo** (mặc định): giữ mặt thật; lông từng sợi bám lưới mặt, tai mọc từ tóc, tóc nhuộm màu, mắt mèo, mũi, ria, nanh, đuôi. Màu và độ sáng tự khớp ánh sáng phòng.
- **Mochi**: đầu mèo bông hoạt hình.

## Cử chỉ

| Cử chỉ | Tác dụng |
|---|---|
| Áp 2 tay lên má (hoặc che mặt) 1,6 giây | Biến hình: lông mọc dần trong 3 giây |
| Áp 2 tay lên má lần nữa | Đổi giống mèo |
| Há miệng | Lộ nanh, tai cụp, kêu "Meo~!" |
| Nhướng mày | Tai vểnh, đồng tử giãn |
| Nhắm mắt khoảng 1 giây | Kêu gừ gừ |
| Nháy một mắt | Bắn tim |
| Trái tim hai tay / tim ngón tay | Mưa tim |

## Phím

`t` biến hình / trở lại · `1`–`6` giống mèo (vằn cam, tam thể, xám Anh, mun, Xiêm, tuyết hai màu mắt) · `l` lông thưa/vừa/dày · `b` nền thật/xoá phông/mộng mơ · `m` đổi chế độ · `s` chụp · `v` quay · `r` làm lại · `h` hướng dẫn · `d` FPS · `q` thoát

Chế độ Mochi: `1`–`3` bộ lông, `b` nền, `o` nhuộm áo.

Lông được lưu sẵn ở `mochi/cache` (xoá đi thì app tự vẽ lại).
