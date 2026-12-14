# 03. Cấu trúc báo cáo GĐ1, GĐ2 và LVTN

[← Mục lục](README.md) · liên quan: [02 đề cương](02-cau-truc-de-cuong.md), [04 trình bày](04-quy-dinh-trinh-bay.md), [07 bài học từ đồ án mẫu](07-bai-hoc-tu-do-an-mau.md)

Kho tài liệu **không có quy định chính thức của CSE về cấu trúc báo cáo GĐ1/GĐ2**. Các khung dưới đây được rút ra từ đồ án mẫu do thầy Khương chọn, từ hướng dẫn của khoa khác và từ phiếu chấm.

## 1. Phần đầu (front matter), theo các báo cáo mẫu CSE

1. **Bìa:** ĐHQG → Trường ĐHBK → Khoa KH&KT Máy tính; loại báo cáo và mã môn (CO4029 / CO4337); tên đề tài; ngành; hội đồng; GVHD; GVPB (chỉ có ở GĐ2); thư ký; sinh viên; TP.HCM, tháng năm.
2. Trang chữ ký của GVHD.
3. **Lời cam đoan** (*Declaration*), gồm cả tên đề tài và tên GVHD.
4. **Lời cảm ơn** (*Acknowledgement*).
5. **Tóm tắt** (*Abstract*): vấn đề, cách làm, tính chất hoặc kết quả chính, động cơ và đóng góp.
6. Mục lục, danh sách bảng, danh sách hình, danh sách từ viết tắt.

Hướng dẫn của khoa Cơ điện tử thêm hai điểm: tờ nhiệm vụ có chữ ký chủ nhiệm bộ môn đặt sau trang lót, và các trang đầu được đánh số i, ii, iii. Xem [04](04-quy-dinh-trinh-bay.md).

## 2. Khung GĐ1 (ĐACN, CO4029), rút từ hai báo cáo mẫu

| Chương | Đề tài ZKP (research) | Đề tài RAG (engineering) |
|---|---|---|
| 1 | Introduction: Motivation · Problem Statement · Objectives · **Challenge and Approaches** · Structure of the report | Introduction: Motivations · Objectives · Scope · **Challenges** · Structure of the report |
| 2 | Background (toán, mật mã, ZKP, blockchain) | Preliminaries (retriever, generator, augmentation) |
| 3 | Related work | Related works and tools |
| 4 | Proposed protocol (overview, construction, security analysis) | Approach (có mục **so sánh lựa chọn: Fine-tuning vs. RAG**) |
| 5 | Initial Implementation | Initial Implementation |
| 6 | Conclusion + **Plan for Phase 2** (Gantt/WBS theo tuần, có % hoàn thành) | **Evaluation plan** (định nghĩa metric và cách đánh giá cho retriever, generator và hệ thống) |
| 7 | — | **Future plan** (có hình kế hoạch) |

Khung này khớp với rubric ĐACN ([05a](05a-rubric-DACN-va-de-cuong.md)): mục tiêu, yêu cầu, tổng quan, giải pháp (30 điểm), **kế hoạch giai đoạn kế tiếp (nội dung, thời gian, nhân sự, kết quả mong đợi)**, báo cáo và thuyết trình.

## 3. Khung GĐ2 / ĐATN / LVTN

| Chương | Đề tài ZKP GĐ2 (8 chương) | Đề tài RAG GĐ2 (7 chương) | LV công cụ CodeQL (7 chương, tiếng Việt) |
|---|---|---|---|
| 1 | Introduction (giữ khung GĐ1) | Introduction (Motivations · **Problem statement** · Scope · Objective · Structure) | Giới thiệu: Đặt vấn đề · Mục tiêu và phạm vi · **Ý nghĩa thực tiễn** · Bố cục |
| 2 | Background (viết lại gọn hơn) | Preliminaries | Kiến thức và công nghệ nền tảng |
| 3 | Related works | Related works and tools | Những công cụ và hệ thống liên quan (có **bảng đánh giá các công cụ**) |
| 4 | Proposed Protocol: Design Goals · Generic · Concrete (**bảng so sánh 3 phương án cho mỗi thành phần**) | Proposed solution (Fine-tuning vs. RAG) | Đề xuất mô hình: công nghệ · phân tích thiết kế |
| 5 | Security Analysis | Implementation | Hiện thực công cụ |
| 6 | Implementation | Evaluation and testing | Kiểm tra và đánh giá |
| 7 | Evaluation: Setup · Cost Analysis · Results · **Comparison with Existing Protocols** | Conclusion: Achieved results · **Limitations** · Future development | Tổng kết (kết quả, hạn chế, hướng phát triển) |
| 8 | Conclusion · Future Work | | |

Các LVTN học máy cũ (dự đoán giá Bitcoin; dự đoán số ngày nằm viện) đều theo một khung 7 chương:
1. Giới thiệu (giới thiệu đề tài, mục tiêu, phạm vi, cấu trúc).
2. Các công trình liên quan.
3. Cơ sở lý thuyết.
4. Phương pháp nghiên cứu: định nghĩa bài toán · kiến trúc hệ thống · dữ liệu đầu vào · tiền xử lý · trích xuất đặc trưng · chuẩn bị dữ liệu có giám sát · thăm dò dữ liệu · mô hình.
5. Hiện thực hệ thống.
6. **Thí nghiệm và đánh giá**: các độ đo · thiết kế thí nghiệm · kết quả.
7. Tổng kết: kết quả đạt được · hạn chế và hướng phát triển.

Một LV ML khác (phát hiện tấn công web/phishing) có 8 chương; Dataset và Experiments là hai chương riêng.

**Quy mô thực tế** (tổng hợp từ khoảng 15 phiếu chấm mẫu trường của các LVTN CS, HK211–212): 49–171 trang, phần lớn 57–95 trang; 6–8 chương; 13–74 hình; 2–34 bảng; **7–60 tài liệu tham khảo** (phần lớn 18–43). Đề cương của thầy Khương cũng nói LV "thường 6–8 chương".

## 4. Khung tham khảo của khoa khác

- **Cơ điện tử:**
  1. Tổng quan (giới thiệu; mục tiêu, nhiệm vụ, phạm vi; tổ chức luận văn).
  2. Tính toán và thiết kế.
  3. Tìm hiểu và thiết kế hệ thống.
  4. **Thực nghiệm và đánh giá kết quả** (quá trình thực nghiệm, đánh giá độ chính xác…).
  5. Tổng kết và hướng phát triển.

  Mỗi chương mở bằng "Giới thiệu" và khép bằng "Kết luận". Đây chỉ là dàn khung; đề mục cụ thể do sinh viên và GVHD quyết định.
- **QLCN, đề tài loại nghiên cứu:**
  1. Mở đầu (2–5 trang).
  2. Cơ sở lý thuyết (10–15 trang): phân tích, đánh giá và phê bình, **không chép lại lý thuyết trong sách**; mô hình hóa vấn đề; xây dựng giả thuyết.
  3. Phương pháp hoặc thiết kế nghiên cứu (10–15 trang): chọn phương pháp, nguồn thông tin, thiết kế mẫu, cách thu thập, cách phân tích hoặc kiểm định.
  4. Kết quả (25–35 trang): mô tả dữ liệu, kiểm định và phân tích, **bình luận kết quả (so sánh, đánh giá)**.
  5. Kết luận (3–5 trang): khái quát hóa, ý nghĩa, **những hạn chế**, hướng nghiên cứu tiếp.

  Với đề tài loại ứng dụng, Chương 2 phải liệt kê **các phương pháp có thể giải quyết vấn đề, đặc điểm, điều kiện áp dụng, ưu và nhược điểm của từng phương pháp, rồi mới chọn phương pháp**.

## 5. Khung dự án ML theo pha (tài liệu AI Camp)

Thầy để kèm một tài liệu hướng dẫn dự án thị giác máy tính. Tài liệu chia dự án ML thành các pha; mỗi pha có đầu ra và tiêu chí đánh giá riêng. Có thể dùng để tổ chức chương hiện thực và chương đánh giá:

| Pha | Thời lượng | Đầu ra và tiêu chí |
|---|---|---|
| Preparation | 2 tuần | đọc 5–10 bài báo và 2–4 repo mã nguồn mở; báo cáo hiểu bài báo (tóm tắt, chỉ ra điểm yếu và cách cải thiện); chạy lại code; **baseline model**; kế hoạch có WBS |
| Data Understanding | 3 tuần | pipeline dữ liệu có versioning; dữ liệu chuẩn hóa; **data understanding report** (định dạng, số lượng, trường dữ liệu, chất lượng, insight) |
| Feature Extraction | 1 tuần | tập feature; **train/val/test, trong đó val và test cùng phân phối**; xử lý mất cân bằng |
| Modelling | 3 tuần | báo cáo chọn mô hình; mã nguồn có test, metric, API, **config tách khỏi code**; mô hình **phải tốt hơn baseline**; tối ưu siêu tham số |
| Evaluation | 1 tuần | **so với baseline; phân tích lỗi**; giải thích mô hình; trực quan hóa feature và kết quả |
| Deployment / Conclusion | 1 + 1 tuần | Docker, API có kiểm thử, đánh giá khả năng mở rộng; tổng kết |

## Nguồn

- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/242_ĐATN_420_[…] GĐ1.pdf` (#127), `…GĐ2.pdf` (#185)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/[…] et al - BaoCaoGD1 (ĐACN).pdf` (#207), `…BaoCaoGD2 (ĐATN).pdf` (#210)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/272_[…]_Nguyễn An Khương_Vương Bá Thịnh.pdf` (#183)
- `HD viết ĐA, ĐC, LV, LA/LVTN ĐH cũ/LVTN […] (Predicting Bitcoin Price Movements).pdf` (#75)
- `HD viết ĐA, ĐC, LV, LA/LVTN ĐH cũ/LVTN - […] (Predicting Hospital LoS).pdf` (#59)
- `HD viết ĐA, ĐC, LV, LA/LVTN ĐH cũ/[…] thesis - ML APPROACHES TO CYBER SEC.pdf` (#198)
- `HD viết ĐA, ĐC, LV, LA/LVTN ĐH cũ/HK211-212/[…]/2_phieuchamLVTN_GVHD-PB_mautruong (…).doc[x]`: 29 phiếu, chỉ lấy số liệu thống kê
- `HD viết ĐA, ĐC, LV, LA/Nội dung và cấu trúc đề cương.docx` (#0)
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/HD trinh bay LVTN, Khoa Co Dien tu, DHBK.pdf` (#21, tr. 1–3, 5–6)
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Noi dung pho bien - De cuong LVTN - Khoa QLCN, DHBK.pdf` (#112, slide 10–11)
- `HD viết ĐA, ĐC, LV, LA/Project Instruction_AICamp_Computer Vision Project_v2.docx` (#8)
