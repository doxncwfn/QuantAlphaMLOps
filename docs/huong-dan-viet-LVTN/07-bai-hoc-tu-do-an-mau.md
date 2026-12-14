# 07. Vì sao các đồ án mẫu được chọn làm mẫu: những khuôn mẫu cụ thể

[← Mục lục](README.md) · liên quan: [03 cấu trúc](03-cau-truc-bao-cao-giai-doan-va-LVTN.md), [05 rubric](05-rubric-cham-diem.md)

Theo yêu cầu bảo mật, các đồ án được gọi theo chủ đề, không theo tên sinh viên.

## 1. Danh sách mẫu thầy Khương chọn và vai trò của từng mẫu

| Hướng | Đồ án | Vì sao là mẫu (theo file giới thiệu của thầy) |
|---|---|---|
| **Thuần engineering** | Trợ lý code RAG cho Next.js (GĐ1 ĐACN 12/2024 → GĐ2 ĐATN) | Có cả hai giai đoạn và source LaTeX. Sản phẩm phát hành trên VS Code Marketplace, có GitHub repo |
| | Công cụ CodeQL tích hợp CI/CD và VS Code (LVTN) | Sản phẩm **hơn 10 nghìn lượt cài** |
| **Thuần research** | Giao thức giao dịch riêng tư trên blockchain bằng ZKP (GĐ1 → GĐ2) | Có hai giai đoạn và source LaTeX. **Bài báo ACM** (workshop đi kèm AsiaCCS 2025), có GitHub repo |
| **R&D** | Sinh số ngẫu nhiên phi tập trung dựa trên mã hóa đồng cấu (LVTN) | **2 bài báo IEEE** và hệ thống production-grade |
| | DRNG hậu lượng tử, PVSS trên lattice (LV thạc sĩ) | Hệ thống production-grade và bài báo Springer |

Thư mục mẫu còn có một ĐATN HK242 về nội suy hình dạng bằng optimal transport (không có trong danh sách giới thiệu). Mẫu này hữu ích vì cách trình bày thực nghiệm.

**Mẫu số chung:** mỗi đồ án đều có **một sản phẩm kiểm chứng được bên ngoài báo cáo**: repo công khai, sản phẩm phát hành, bài báo hoặc hệ thống đang chạy. Đây là lý do các đồ án này nhận điểm thưởng và mức D ở "lợi ích thực tế có minh chứng".

## 2. Phát triển từ GĐ1 sang GĐ2

- **Tên đề tài và khung chương 1–3 giữ nguyên.** GĐ2 viết lại Background cho gọn và có hệ thống hơn: ở bài ZKP, chương nền gom lại thành "Mathematical Foundation", và trang Background giảm từ khoảng 46 trang ở GĐ1 xuống còn khoảng 33 trang.
- Chương đề xuất ở GĐ1 (thiết kế cấp cao, construction, phân tích sơ bộ) được tách ở GĐ2 thành **Design Goals → Generic → Concrete**, cộng một chương **Security Analysis** riêng.
- **"Initial Implementation" (GĐ1) → "Implementation" (GĐ2)**, và GĐ2 có thêm chương **Evaluation** độc lập.
- **"Evaluation plan" ở GĐ1** (bài RAG) định nghĩa trước toàn bộ metric (Recall@K, Precision@K, latency, coverage, ROUGE, relevance, factual accuracy, usability, task success rate) và phương pháp đánh giá theo loại truy vấn. Sang GĐ2, các metric này được **đo thật**.
- **"Plan for Phase 2"** là Gantt/WBS theo 15 tuần: phân tích → hiện thực → kiểm thử → đánh giá → viết báo cáo, mỗi đầu việc ghi % hoàn thành. Kế hoạch này trùng khớp với các chương được thêm ở GĐ2. Hội đồng có thể đối chiếu lời hứa ở GĐ1 với kết quả ở GĐ2.

## 3. Chương 1: những gì làm cho nó tốt

- **Problem Statement** nêu khoảng trống cụ thể của giải pháp hiện có (ví dụ: chỉ hỗ trợ số tiền cố định) và yêu cầu của lời giải mới.
- **Objectives** đánh số, theo trình tự "học nền → khảo sát hệ thống → đề xuất → chứng minh khả thi bằng lý thuyết và hiện thực ban đầu".
- **Challenges and Approaches** viết thẳng về khó khăn thật (thiếu nền toán, tài liệu mâu thuẫn), rồi nêu **các bước đã làm để vượt qua**. Đây đúng là yêu cầu "khó khăn và cách vượt qua" của thầy.
- **Structure of the report:** mỗi chương một câu mô tả.
- Bài RAG GĐ2 bổ sung mục **Problem statement** mà GĐ1 còn thiếu. LV CodeQL có mục **"Ý nghĩa thực tiễn"**, khớp với tiêu chí "lợi ích thực tế" của rubric.

## 4. Cách trình bày thực nghiệm và kết quả

| Khuôn mẫu | Ví dụ trong mẫu |
|---|---|
| **Bảng môi trường thực nghiệm** (phần cứng, OS, phiên bản thư viện, nơi triển khai) | ZKP: máy, mạng thử, phiên bản Foundry/Anvil. Optimal transport: ba bảng gồm cấu hình máy local, phiên Colab và môi trường Python |
| **Phân tích chi phí bằng độ phức tạp trước, số đo sau** | ZKP: giao tiếp O(1), lưu trữ O(n), tính toán O(n); sau đó mới đến bảng thời gian chạy, kích thước proof và gas |
| **Lặp và lấy trung bình**, ghi rõ số lần lặp | "mỗi thời gian là trung bình của 100 lần chạy" |
| **Đường mở rộng** (scalability) | biểu đồ kích thước mạch theo số người dùng 16 → 4096 |
| **Chỉ rõ nút cổ chai** và cách giảm | "proving time là bottleneck…; có thể dùng hardware accelerator hoặc prover network" |
| **So sánh với hệ thống đang chạy thật** | bảng so sánh giao thức đề xuất với hai giao thức đang chạy trên mainnet, theo chức năng và chi phí, có link giao dịch làm minh chứng |
| **Bảng so sánh lựa chọn thiết kế** ngay trong chương đề xuất | ba bảng: 3 lược đồ mã hóa đồng cấu, 3 lược đồ commitment, 3 hệ chứng minh. Bài RAG: "Fine-tuning vs. RAG". LV CodeQL: bảng đánh giá các công cụ SAST |
| **Thống kê có độ phân tán** | optimal transport: MSE, Chamfer, Hausdorff, có cả trung bình (µ) và phương sai (σ²) |
| **Định nghĩa metric bằng công thức** trước khi báo số | Bitcoin: ma trận nhầm lẫn, accuracy, mean-accuracy, precision, recall, F1 |
| **Mô tả "thiết kế thí nghiệm" thành các bước đánh số** | Bitcoin: (1) chia tập và kiểm tra tỷ lệ nhãn; (2) CV + grid search (có bảng lưới tham số); (3) ablation theo nhóm đặc trưng; (4) so sánh với 2 công trình trước |
| **Giải thích tiêu chí chọn mô hình** | Bitcoin: chọn theo mean-accuracy của CV, kèm lý do vì sao không chọn theo F1 |
| **Làm sạch dữ liệu có bảng minh họa bất thường** | LoS: các bảng liệt kê bản ghi có thời gian vào/ra viện mâu thuẫn trước khi loại bỏ |

**Cảnh báo, áp dụng cho đề tài tài chính của nhóm:** LV dự đoán giá Bitcoin dùng K-fold CV trên chuỗi thời gian, và tập kiểm tra chỉ có 83 điểm (khoảng hai tháng). Đây là đúng loại câu hỏi GVPB sẽ hỏi với đề tài của nhóm (rò rỉ thời gian, độ dài OOS). Cách làm walk-forward kèm purge và embargo của nhóm tốt hơn, và cần được **nói rõ là tốt hơn**, có lập luận.

## 5. Cách viết Kết luận, Hạn chế, Hướng phát triển

- **Kết luận ánh xạ theo chương:** "Trong Chương 3 đã… Trong Chương 4 đã… Chương 7 cho thấy…". Mỗi ý trỏ tới mục cụ thể (ví dụ "Section 5.3 giải quyết vấn đề chuyển ngữ cảnh"). Người chấm kiểm tra được ngay "kết quả so với nhiệm vụ".
- **Hạn chế có số liệu, không né:** bài RAG ghi thẳng Precision@1 ≈ 0,27 và Recall@1 ≈ 0,05 ở top-K nhỏ, và giải thích nguyên nhân. Hạn chế phạm vi (chỉ một framework) và hạn chế kỹ thuật (embedding cố định, chưa hỗ trợ GPU cục bộ) cũng được nêu.
- **Hướng phát triển có lời giải cụ thể** cho từng hạn chế: nêu hai phương án scale-up và scale-out kèm đánh đổi; công cụ cụ thể có thể dùng; mức cải thiện kỳ vọng (ví dụ "giảm kích thước mạch tới 20 lần").
- **Phát hành công khai:** GitHub (giấy phép MIT), Docker Hub, VS Code Marketplace, dataset trên Kaggle, link nằm ngay trong chương kết luận.
- **Bài báo:** "A brief version of this work has been submitted to…". Đây là cơ sở cho điểm thưởng.

## 6. Thầy khen gì, chê gì: tổng hợp từ 29 phiếu chấm mẫu trường (HK211–212)

**Câu khen lặp lại nhiều nhất** (cho thấy thầy tìm gì khi đọc):
- "Luận văn trình bày **đẹp, mạch lạc, rõ ràng, đúng quy cách, có logic, và có lập luận cụ thể cho hướng tiếp cận**" (khoảng 14 lần).
- "Kết quả đạt được có **ý nghĩa thực tiễn, phù hợp với mục tiêu và giới hạn phạm vi đề tài đặt ra ban đầu**" (khoảng 15 lần).
- "**Nắm vững kiến thức nền tảng, kỹ thuật và công nghệ liên quan** để xây dựng hoặc cải tiến…"
- "Có khả năng **tự học** và tinh thần làm việc độc lập cao".
- Được ghi nhận riêng: "**đề xuất được hàm mất mát mới** cải tiến hiệu suất so với nghiên cứu trước"; "**đã triển khai thực tế**, giúp đội bảo mật giảm thời gian"; "**phát triển dạng open source**".

**Thiếu sót hay gặp:** xem [05 §Những gì làm mất điểm](05-rubric-cham-diem.md).

## Nguồn

- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/Sample Projects guided by thầy Khương and his collbaorators.docx` (#20)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/242_ĐATN_420_[…] GĐ1.pdf` (#127), `…GĐ2.pdf` (#185)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/[…] et al - BaoCaoGD1 (ĐACN).pdf` (#207), `…BaoCaoGD2 (ĐATN).pdf` (#210)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/272_[…]_Nguyễn An Khương_Vương Bá Thịnh.pdf` (#183)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/[…]_s Thesis - HE-based dRNG.pdf` (#104)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/Emailing HK232_[…]_DRNG.pdf` (#113)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/242_ĐATN_409_[…].pdf` (#144)
- `HD viết ĐA, ĐC, LV, LA/LVTN ĐH cũ/LVTN […] (Predicting Bitcoin Price Movements).pdf` (#75, chương 6–7)
- `HD viết ĐA, ĐC, LV, LA/LVTN ĐH cũ/LVTN - […] (Predicting Hospital LoS).pdf` (#59; bản khác #71)
- `HD viết ĐA, ĐC, LV, LA/LVTN ĐH cũ/[…] thesis - ML APPROACHES TO CYBER SEC.pdf` (#198, mục lục)
- `HD viết ĐA, ĐC, LV, LA/LVTN ĐH cũ/HK211-212/[…]/2_phieuchamLVTN_GVHD-PB_mautruong (…).doc[x]`: 29 phiếu, mục 6–7
