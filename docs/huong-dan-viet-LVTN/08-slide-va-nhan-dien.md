# 08. Slide, Beamer và bộ nhận diện thương hiệu ĐHBK

[← Mục lục](README.md) · liên quan: [05b rubric slide/thuyết trình](05b-rubric-LVTN-CS.md)

## 1. Các template có sẵn trong kho (chỉ liệt kê, các file lớn không được giải nén)

| Loại | File | Ghi chú |
|---|---|---|
| **Beamer (LaTeX)** | `Sample Beamer Slides following HCMUT Theme/` gồm `main.tex`, `oist_presentation.cls`, `ref.bib`, `frame.png`, `slideStart.png`, `image/*`, `main_original.pdf` | Xem §2 |
| PowerPoint 16:9 | `PP temple size 16-9 HCMUT.pptx`, `PP Temple size 16-9 ĐHBK.pptx`, `Updated/PP template size 16-9 HCMUT.pptx`, `Updated/PP template  size 16-9 ĐHBK.pptx`, `Updated/PP template size 16-9 HCMUT(1).pptx` | Bản "HCMUT" có chữ tiếng Anh, bản "ĐHBK" có chữ tiếng Việt. Thư mục `Updated/` là bản mới hơn |
| PowerPoint 4:3 | `PP temple size 4-3 HCMUT.pptx`, `PP temple chuan 4-3 ĐHBK.pptx`, `Updated/PP template  size 4-3 HCMUT.pptx`, `Updated/PP template  chuan 4-3 ĐHBK.pptx` | |
| Theme Office | `PP Temple size 16-9 ĐHBK.thmx` | |
| Sổ tay nhận diện | `BỘ NHẬN DIỆN THƯƠNG HIỆU … .pdf/.docx/.pptx`, `A4 Cover.pdf/.png`, `A4 Cover new.png` | Ảnh "A4 Cover" thực chất là trang 44 của sổ tay (mẫu bìa *quyết định*), **không phải** bìa luận văn |
| Giấy viết thư | `04_giayviethuA4_tiengviet.docx`, `04_giayviethuA4_tienganh.docx` | |

Bản `Updated/PP template size 16-9 HCMUT.pptx` gồm các layout: slide mở đầu (Name / Subtitles), tiêu đề (TITLE OF PRESENTATION), nội dung, **Comparison** (hai cột Content 1 và Content 2) và **Title picture**. Mỗi layout có hai phương án logo ("SLIDE 1 LOGO" và "SLIDE 2 LOGO").

## 2. Mẫu Beamer "following HCMUT Theme"

- Đây là **template OIST (Okinawa Institute of Science and Technology), giấy phép MIT**. Nó được chỉnh lại để dùng ảnh nền của ĐHBK:
  - `slideStart.png`: trang tiêu đề, có logo ĐHQG-HCM và logo BK ở trên, dòng "ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH / TRƯỜNG ĐẠI HỌC BÁCH KHOA" ở dưới, motif tam giác xanh-xám hai bên;
  - `frame.png`: nền cho các slide còn lại.
- Cấu hình trong `main.tex`:
  - `\documentclass[8pt, light, aspectratio=169]{oist_presentation}`, có thể đổi sang chế độ `dark`;
  - `\usepackage[utf8]{vietnam}`, `\usetheme{Madrid}`, font `helvet`;
  - tắt navigation symbols; footline chỉ hiện "trang / tổng số trang";
  - trích dẫn bằng `biblatex` với `\footnote{\citetitle{…}}` ngay dưới hình;
  - ảnh nền đặt bằng `\setbeamertemplate{background}{\includetitlebackground}` cho trang tiêu đề và `{\includebackground}` cho phần còn lại.
- **Trang tiêu đề** gồm tên đề tài (in hoa, màu xanh), các dòng **HỘI ĐỒNG**, **GVHD** (liệt kê đủ người), **GVPB**, **SVTH** (kèm MSSV) và ngày.
- **Dàn slide mẫu** (bảo vệ LVTN về tấn công đối kháng):
  1. Mục lục.
  2. **Giới thiệu:** đặt vấn đề → hướng tiếp cận (dẫn các bài báo chính) → mô hình hộp trắng và hộp đen → **giới hạn bài toán** → **phát biểu bài toán** → ngữ cảnh và kịch bản.
  3. **Chuẩn bị thực nghiệm:** mô hình mục tiêu, mô tả dữ liệu, xử lý dữ liệu, kết quả huấn luyện.
  4. **Phương thức đề xuất:** phương pháp cơ bản, cải biến, cải tiến, kết quả.
  5. **Tổng kết:** ý nghĩa luận văn, vấn đề nghiên cứu tương lai.
  6. **Một số tài liệu tham khảo chính.**
  7. Slide cảm ơn.
  8. **Phụ lục:** nhiều slide kết quả chi tiết, dùng làm backup khi trả lời phản biện.
- Các section dùng `\sectionpage` (slide ngăn chương có số và tên).
- Repo gốc để trong `README.md`: "LaTeX-template-OIST-presentation". README ghi rằng template mô phỏng một phiên bản cũ của template OIST. Nếu dùng, **giữ file LICENSE (MIT)**.

## 3. Quy tắc logo và nhận diện (sổ tay "Bộ nhận diện thương hiệu ĐHBK – ĐHQG-HCM", 04/2021)

- **Logo:** khối không gian 3 chiều, lục giác đều nội tiếp đường tròn, cấu trúc tổ ong. Logo **đã đăng ký bản quyền**.
- **Hai phiên bản được phép dùng:**
  1. **bản chuẩn trên nền trắng**;
  2. **bản có viền trắng bên ngoài để dùng trên nền tối.**

  Dùng đúng màu và kiểu dáng, **không tự chế biến thể**.
- **Màu chuẩn:**
  - xanh sáng `#1488DB` (RGB 20/136/219; CMYK 78/40/0/0);
  - xanh đậm `#030391` (RGB 3/43/145; CMYK 100/93/10/3).

  Lưu ý: mã hex `#030391` không khớp với RGB 3/43/145 ghi trong sổ tay. RGB 3/43/145 tương ứng `#032B91`, nên kiểm tra lại trước khi dùng.
- **Font logo và tên trường:** Arial Bold. Ấn phẩm văn phòng dùng Myriad Pro (Semibold/Regular).
- **Motif:** lưới tam giác ghép thành lục giác, đồng nhất với logo. Các biến thể: lưới xanh trơn trên nền trắng, lưới trắng trên nền tối, lưới đa giác nhiều màu.
- **Mẫu PowerPoint:** gồm các layout cơ bản (mở đầu, đề mục phụ, danh sách…), song ngữ Việt và Anh, có **hai phối màu**.
- **Banner bảo vệ luận văn:** khổ ngang **2,2 m × 0,6 m**, song ngữ, ghi bộ môn và ngày.
- Tên trường song ngữ dùng trên ấn phẩm: "ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH / TRƯỜNG ĐẠI HỌC BÁCH KHOA" và "VIETNAM NATIONAL UNIVERSITY HO CHI MINH CITY / HO CHI MINH CITY UNIVERSITY OF TECHNOLOGY".

## 4. Áp dụng cho slide của nhóm (gắn với rubric)

- Hội đồng chấm slide **10 điểm** và thuyết trình **10 điểm**. Mức cao nhất đòi hỏi hình và bảng **"sáng tạo và sinh động"** và **quản lý tốt thời gian**. Đề cương D1 trừ điểm khi **lạm dụng hiệu ứng**.
- Nên dùng mẫu Beamer ở trên (giữ ảnh nền ĐHBK) hoặc template PowerPoint trong thư mục `Updated/`. Logo dùng bản chuẩn trên nền trắng.
- Trang tiêu đề có đủ Hội đồng, GVHD, GVPB và SVTH.
- Chuẩn bị **slide phụ lục** cho các câu hỏi dễ gặp. Với đề tài này là: leakage, purge/embargo, multi-seed, baseline, chi phí giao dịch, chọn mô hình trên OOS. Mục đích là trả lời "có minh chứng".

## Nguồn

- `HD viết ĐA, ĐC, LV, LA/Sample Beamer Slides following HCMUT Theme/main.tex` (#9), `oist_presentation.cls` (#22), `README.md` (#3), `LICENSE` (#2), `slideStart.png` (#31), `frame.png` (#18), `ref.bib` (#1); `main_original.pdf` (#191, không mở)
- `HD viết ĐA, ĐC, LV, LA/Bo nhan dien thuong hieu moi DHBK (slides, logos,...)/BỘ NHẬN DIỆN THƯƠNG HIỆU TRƯỜNG ĐẠI HỌC BÁCH KHOA - ĐHQG-HCM.docx` (#171); bản `.pdf` (#160) và `.pptx` (#209) không mở
- `HD viết ĐA, ĐC, LV, LA/Bo nhan dien thuong hieu moi DHBK (slides, logos,...)/Updated/PP template size 16-9 HCMUT.pptx` (#156, chỉ đọc chữ trong XML)
- `HD viết ĐA, ĐC, LV, LA/Bo nhan dien thuong hieu moi DHBK (slides, logos,...)/A4 Cover new.png` (#120)
- Chỉ liệt kê tên, không mở: #129, #136, #147, #153, #161, #166, #167, #182, #190, #101, #226, #110, #114
