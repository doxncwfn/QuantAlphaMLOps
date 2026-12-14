# 04. Quy định trình bày: trang, font, trích dẫn, hình/bảng, ngôn ngữ, độ dài

[← Mục lục](README.md) · liên quan: [06 dặn dò](06-dan-do-cua-thay.md), [09 checklist](09-checklist-cho-thesis-nay.md)

> **Điểm cần lưu ý đầu tiên:** kho tài liệu **không có quy định trình bày riêng của khoa CSE**. Các quy tắc cụ thể về trang và font đến từ **khoa Cơ điện tử (2013)** và **khoa QLCN**. Thầy Khương chỉ *bắt buộc mọi người xem trang 5 của tài liệu Cơ điện tử* để trình bày tài liệu tham khảo. Phần còn lại chỉ là chuẩn tham khảo tốt. Các báo cáo mẫu của CSE đều viết bằng LaTeX (Overleaf) và **không** theo Times New Roman 13.
>
> Rubric CE (phần ABET) chấm "báo cáo trình bày **đúng định dạng được quy định**, bao gồm cả phần trích dẫn". Vì vậy cần hỏi GVHD hoặc khoa xem template nào là chính thức.

## 1. Bố cục trang và font

| Mục | Cơ điện tử (LVTN) | QLCN (đề cương) | Báo cáo mẫu CSE |
|---|---|---|---|
| Khổ giấy | A4, in một mặt | A4 | A4 |
| Font | Unicode / Times New Roman **13** | Times New Roman **13** | LaTeX mặc định (Computer Modern/Latin Modern) |
| Giãn dòng | **1.5** | — | khoảng 1.0–1.15 |
| Lề | trái **3,0 cm**, phải **2,0**, trên **2,5**, dưới **2,5** | trên 2,5, dưới 2,5, trái 3, phải 2 | theo class |
| Header/footer | cách mép **1,25 cm**; header bên trái ghi tên chương; footer chỉ có số trang, căn giữa | 1,2 cm | logo + tên trường/khoa ở header |
| Đoạn văn | căn đều hai bên; thụt đầu dòng 1 cm; cách đoạn 6 pt (before) | — | — |
| Số trang | phần đầu (lời cảm ơn, tóm tắt, mục lục, danh sách) đánh **i, ii, iii**; trang 1 bắt đầu từ Chương 1 | — | tương tự |

## 2. Chương, mục và mục lục (Cơ điện tử)

- Chia thành **chương đánh số 1, 2, 3…**, **không** dùng "Phần I, Phần II".
- Đánh số mục: `1.2` là mục 2 của chương 1, `1.2.1` là tiểu mục. Mục bốn cấp (`1.2.1.3`) vẫn được dùng trong bài nhưng **không đưa vào mục lục**.
- Tên chương in đậm; các cấp nhỏ hơn dùng chữ thường. Font 13, giãn dòng 1.5.

## 3. Hình, bảng, công thức (Cơ điện tử)

- **Đánh số tất cả** hình, bảng và công thức, mỗi loại một dãy số riêng, **theo chương**: Hình 2.3, Bảng 2.3, công thức (3.1).
- **Tên bảng đặt ở trên**, căn trái. **Tên hình đặt ở dưới**, căn giữa. Số công thức đặt cùng hàng, sát lề phải, trong ngoặc đơn.
- Bảng số liệu dài hơn 3–4 trang thì đưa vào phụ lục; phần chính chỉ trình bày kết quả.
- **Phụ lục** đánh A, B, C…, mỗi phụ lục bắt đầu ở đầu trang. Nội dung nào đưa vào phụ lục do sinh viên và CBHD quyết định.

## 4. Trích dẫn và tài liệu tham khảo

### Quy định bắt buộc theo dặn dò của thầy: trang 5 tài liệu Cơ điện tử
- Mọi thông tin và số liệu không phải của tác giả **đều phải ghi nguồn**. Đặt số tài liệu trong ngoặc vuông **ngay sau** thông tin được trích, dạng `[x,y,z]`.
- Danh mục tài liệu tham khảo ở cuối, mỗi loại một định dạng:
  - **Sách:** `Tên tác giả (năm). *Tên sách*. Nhà xuất bản, nơi xuất bản.` Tên sách in nghiêng.
  - **Bài tạp chí:** `Tên tác giả (năm). Tên bài. *Tên tạp chí*, số, trang đầu–trang cuối.` Tên tạp chí in nghiêng.
  - **Kỷ yếu hội nghị:** `Tên tác giả (năm). Tên bài. In *Tên hội nghị*, pp. trang đầu–trang cuối.`
  - **Luận văn:** `Tên tác giả (năm). *Tên luận văn*. Cấp luận văn, Tên trường.`
- 2–3 tác giả thì ghi đủ tên. **Nhiều hơn 3 tác giả** thì ghi tác giả đầu tiên kèm "et al".
- Thầy dặn: **dùng Google Scholar, bấm nút trích dẫn (dấu ngoặc kép) để lấy reference chuẩn.**

### Các chuẩn khác
- QLCN yêu cầu chuẩn **APA**.
- Các báo cáo mẫu CSE dùng kiểu số `[n]` (BibTeX, gần với IEEE). Danh mục có đủ tác giả, nơi xuất bản và ngày truy cập với URL. Đây là cách làm phổ biến, không mâu thuẫn với mẫu Cơ điện tử.

### Rubric liên quan
- **Câu 6 (GVHD):** có **dưới 5 tài liệu thì gần như 0 điểm**. Muốn đạt mức D phải liệt kê đủ chi tiết **và** trích dẫn đủ, đúng trong nội dung.
- CE/ABET: không chép nguyên văn; **diễn đạt lại bằng lời của mình, có trích dẫn, và phân tích ảnh hưởng của ý tưởng đó đến phương pháp đề xuất** (mức cao nhất).
- Đề cương: báo cáo mà phần lớn là sao chép thì ở mức thấp nhất. Muốn đạt mức b trở lên, nội dung tự viết phải từ 50% trở lên.

## 5. Ngôn ngữ và chính tả

- Viết tiếng Việt thì theo quy định chính tả tiếng Việt thống nhất (thầy gửi link về quy định chính tả mới). Viết tiếng Anh thì **tuân thủ chặt** các quy tắc spelling và **capitalization** (thầy gửi link và nhấn mạnh "rất quan trọng").
- Kiểm tra đạo văn bằng Turnitin. Ai viết tiếng Việt thì kiểm tra thêm bằng công cụ DoIT của ĐH Công nghệ – ĐHQGHN. Xem [06](06-dan-do-cua-thay.md).
- Kho tài liệu có "Sổ tay sửa lỗi hành văn" của Cao Xuân Hạo (file `.mobi`, chưa đọc) để tham khảo về văn phong tiếng Việt.
- Báo cáo mẫu có cả tiếng Anh lẫn tiếng Việt. Phiếu thông tin đề tài yêu cầu tên đề tài bằng cả hai thứ tiếng.

## 6. Độ dài

| Loại | Quy định hoặc thực tế |
|---|---|
| Đề cương QLCN | Giới thiệu 6–8 trang, Cơ sở lý thuyết 8–12, Phương pháp 6–10, Kết quả dự kiến 2–4 (khoảng 22–34 trang) |
| LVTN Cơ điện tử | nội dung các chương chính **50–100 trang**, viết súc tích và cô đọng |
| LV QLCN | Mở đầu 2–5, Cơ sở lý thuyết 10–15, Phương pháp 10–15, Kết quả 25–35, Kết luận 3–5 |
| GĐ1 mẫu CSE | khoảng 55–84 trang PDF |
| GĐ2 / LVTN mẫu CSE | khoảng 50–95 trang (có trường hợp 171 trang) |

## 7. Nộp kèm (Cơ điện tử, 2013)

Đĩa CD/DVD dán vào bìa sau, gồm thư mục `Chuong trinh`, thư mục `luan van` (chia DOC/PDF/ABS) và thư mục `tai lieu tham khao`. Quy định này đã cũ. Ở các đồ án mẫu CSE gần đây, phần tương đương là **GitHub repo, sản phẩm phát hành (Marketplace, Docker Hub) và dataset công khai (Kaggle)**, được dẫn link trong báo cáo.

## Nguồn

- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/HD trinh bay LVTN, Khoa Co Dien tu, DHBK.pdf` (#21, tr. 1–7)
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Noi dung pho bien - De cuong LVTN - Khoa QLCN, DHBK.pdf` (#112, slide 8–11)
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Cach viet de cuong LVTN - Khoa QLCN, DHBK.pdf` (#44)
- `HD viết ĐA, ĐC, LV, LA/Cực kì quan trọng - Dặn dò SV.docx` (#82), mục 4–6
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Phieu Danh Gia LVTN Nganh CS _GVHD_20210625_phan hoi 20210707.pdf` (#49), Câu 6
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Phieu cham LVTN CE cua GVHD.doc` (#15), Câu 11, 15
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Phieu cham mon De cuong LVTN_CS.docx` (#27), C2
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/So-tay-sua-loi-hanh-van-Cao-Xuan-Hao.mobi` (#63, chưa đọc)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/` (#127, #185, #207, #210): quan sát định dạng
