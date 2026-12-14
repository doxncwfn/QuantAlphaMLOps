# 02. Cấu trúc đề cương LVTN

[← Mục lục](README.md) · liên quan: [03 cấu trúc báo cáo](03-cau-truc-bao-cao-giai-doan-va-LVTN.md), [05a rubric đề cương/ĐACN](05a-rubric-DACN-va-de-cuong.md)

## A. Khung của thầy Khương (CSE): ưu tiên dùng khung này

Đề cương gồm 5 chương, tài liệu tham khảo và phụ lục. **Thứ tự viết khác thứ tự trình bày:** viết Chương 3 trước Chương 2.

### Chương 1. Giới thiệu / Mở đầu / Introduction
Phải có đủ các ý sau:
- giới thiệu đề tài và lý do chọn đề tài;
- giới hạn phạm vi;
- mục tiêu;
- **phát biểu sơ bộ bài toán, gồm setting, input, output, outcome**;
- kết quả dự kiến của LVTN;
- **các khó khăn, thách thức và cách dự kiến vượt qua.**

### Chương 2. Kiến thức (công nghệ) chuẩn bị / Background / Preliminaries
- **Viết sau Chương 3** nhưng đặt trước Chương 3. Trong lúc học để viết Chương 3 và các chương chính, nhóm sẽ biết cần trình bày khối kiến thức nào.
- Đề tài data/AI trình bày các mô hình ML/DL, toán và các kiến thức nền liên quan.
- Mỗi đơn vị kiến thức nên nói rõ **sẽ được dùng ở đâu** trong các chương sau, và các chương sau phải **refer ngược lại** chương này.
- Nguyên tắc (thư dặn dò): kiến thức đã học trong chương trình thì không trình bày lại chi tiết, chỉ tóm gọn nếu cần. **Kiến thức chính không được học ở trường thì phải trình bày chi tiết, kèm cách vận dụng vào đề tài.**

### Chương 3. Công trình liên quan / Công nghệ liên quan / Related work
- Mở đầu bằng một section tổng quan: lịch sử bài toán từ đầu, những gì đã làm trong và ngoài nước, các thành tựu chủ chốt.
- **Điểm qua khoảng 10–20 công trình, công cụ hoặc hệ thống liên quan.**
- Trước khi kết thúc section này, lập luận để chọn ra **3–5 công trình, công cụ hoặc công nghệ** làm nền cho đề xuất, cải tiến hoặc hiện thực.
- Mỗi mục tiếp theo trình bày chi tiết một trong 3–5 công trình đã chọn.

### Chương 4. Chương chính: đề xuất, cải tiến, thực nghiệm sơ khởi
- Nhóm làm dữ liệu phải trình bày **thật kỹ việc chuẩn bị và xử lý dữ liệu**. Nhóm làm công cụ phải mô tả kỹ quá trình hiện thực và triển khai. Kèm phân tích thiết kế hệ thống thử nghiệm.
- Có thể tách thành 2–3 chương, tùy khối lượng công việc.
- **Ba việc phải nổi bật:**
  1. mô tả lại thật chi tiết bài toán và công cụ, hệ thống hoặc mô hình (sản phẩm của LV);
  2. **lập luận kỹ cách vượt qua các thách thức đã nêu ở Chương 1**;
  3. phân tích thiết kế hệ thống, đề xuất kiến trúc và mô hình.
- Nếu đã có kết quả sơ bộ thì đo và đánh giá theo metric phù hợp ngay trong chương này.

### Chương 5. Tổng kết, nội dung dự kiến của LV và kế hoạch
- Tóm lược những gì đã đạt được trong giai đoạn đề cương: **đã học được gì** (kiến thức nền, kỹ thuật, công nghệ) và **đã làm được gì**.
- Liệt kê chi tiết các kết quả sẽ viết trong LV và **cấu trúc chương dự kiến của LV (thường 6–8 chương)**.
- **Kế hoạch chi tiết và thực chất, trình bày bằng Gantt chart.**

Sau đó là Tài liệu tham khảo và Phụ lục (nếu có).

## B. Khung của khoa QLCN: thầy Khương yêu cầu đọc slide 9–11

**Mục tiêu của đề cương:** nhận diện bối cảnh hình thành đề tài; hình thành mục tiêu; tổng hợp cơ sở lý thuyết; xác định phương pháp thực hiện; đánh giá khả năng thực hiện LVTN.

| Phần | Nội dung | Số trang |
|---|---|---|
| Trang bìa, bìa lót, mục lục, danh mục bảng/hình, danh mục từ viết tắt | | |
| **1. Giới thiệu** | 1.1 giới thiệu đề tài (background, problem statement, rationale); 1.2 mục tiêu; 1.3 phạm vi; 1.4 bố cục dự kiến (mục lục dự kiến của LV); 1.5 tiến độ thực hiện | 6–8 |
| **2. Cơ sở lý thuyết** | khái niệm và lý thuyết liên quan; giới thiệu công cụ phù hợp; cách triển khai các công cụ đó vào thực tế | 8–12 |
| **3. Phương pháp thực hiện** | tổng quan đối tượng; xây dựng phương pháp; nhận dạng và phân tích các yếu tố ảnh hưởng; quy trình thực hiện LV. Phải **lập luận rằng phương pháp là khả thi và phù hợp nhất**, nêu cách thu thập số liệu (và chứng minh thu thập được), cách xử lý số liệu và độ tin cậy của cách xử lý đó | 6–10 |
| **4. Kết quả dự kiến** | kết quả mong đợi và liên hệ giữa kết quả xử lý số liệu với kết quả LV mong muốn | 2–4 |
| Tài liệu tham khảo | chuẩn **APA** | |

Các lưu ý từ tài liệu QLCN:
- **Mục tiêu** phải rõ ràng, cụ thể, khả thi. Tránh mục tiêu quá chung chung, phi thực tế, hoặc quá nhiều mục tiêu mà LV không thể đạt trong thời gian quy định.
- **Tên đề cương** thường trở thành tên LV, nên đặt tên sát với nội dung sẽ làm.
- **Phạm vi** phải chỉ rõ đối tượng và không gian/thời gian mà kết quả có ý nghĩa.

## Đối chiếu nhanh

| Ý | Khung CSE | Khung QLCN |
|---|---|---|
| Phát biểu bài toán dạng input/output | **bắt buộc** | problem statement |
| Thách thức và cách vượt qua | **bắt buộc** (Ch.1, lập luận lại ở Ch.4) | không nêu |
| Công trình liên quan | 10–20 công trình, chọn 3–5 | nằm trong cơ sở lý thuyết |
| Thực nghiệm sơ khởi | có nếu làm được | không (chỉ "kết quả dự kiến") |
| Kế hoạch | Gantt chart, cấu trúc LV 6–8 chương | tiến độ, bố cục dự kiến |

## Nguồn

- `HD viết ĐA, ĐC, LV, LA/Nội dung và cấu trúc đề cương.docx` (#0)
- `HD viết ĐA, ĐC, LV, LA/Cực kì quan trọng - Dặn dò SV.docx` (#82), mục 1
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Cach viet de cuong LVTN - Khoa QLCN, DHBK.pdf` (#44)
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Noi dung pho bien - De cuong LVTN - Khoa QLCN, DHBK.pdf` (#112, slide 3, 9)
