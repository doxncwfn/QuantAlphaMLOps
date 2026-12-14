# 09. Checklist áp dụng cho đề tài xếp hạng cổ phiếu cross-sectional

[← Mục lục](README.md) · dựa trên [02](02-cau-truc-de-cuong.md)–[08](08-slide-va-nhan-dien.md)

Đã đọc `repository/reports/phase1/main.tex` (bản tiếng Việt, 903 dòng; PDF `Main.pdf` dài 37 trang), các file chương tiếng Anh trong `phase1/` và `reports/README.md`. Trong checklist, **✅ là đã đạt**, **⚠️ là đạt một phần**, **❌ là còn thiếu**.

## A. Phát hiện về chính bộ báo cáo GĐ1

1. **`main.tex` không dùng `hcmut-report.cls`.** File dùng `\documentclass{article}`, tự dựng bìa và header. `hcmut-report.cls` chỉ phục vụ bộ chương tiếng Anh (`pre-report.tex`, `intro.tex`, `data.tex`, `ingestion.tex`, `methodology.tex`, `model.tex`, `performance.tex`; `discussion.tex` rỗng), nhưng **không có file nào `\input` bộ chương này**.
   - Như vậy có hai phiên bản song song: tiếng Việt (bản đã build) và tiếng Anh (dang dở, có Declaration).
   - Cần chọn **một ngôn ngữ và một class** cho báo cáo tiếp theo. `reports/thesis/README.md` đang dặn copy `hcmut-report.cls`.
2. **`phase1/README.md` mô tả sai nội dung thư mục.** Tiêu đề là "Thesis report", nói "moved here from `reportB/`" và hướng dẫn build `reports/thesis/main.tex`.
3. **Mốc thời gian không khớp.** Bìa ghi "THÁNG 04 NĂM 2026", footer ghi "Đồ án chuyên ngành – Học kỳ 261", còn các chương tiếng Anh ghi "HK261-DAGD1-041".
4. **Tên đề tài không thống nhất.**
   - Bìa GĐ1: "Xây dựng **hệ thống MLOps** xếp hạng cổ phiếu cross-sectional dựa trên kiến trúc lai LSTM–Transformer dưới các ràng buộc dữ liệu thị trường".
   - Proposal và Declaration tiếng Anh: "An End-to-End MLOps Pipeline … **Engineering Validation and Ablation Study**".

   Rubric ĐACN Câu 1 chấm "mục tiêu **phù hợp với tên đề tài**". Trong khi đó báo cáo GĐ1 hầu như **không có nội dung MLOps** (kiến trúc hệ thống, tracking, kiểm thử, tái lập). Phải hoặc bổ sung phần này (repo `qam` có sẵn tư liệu: `docs/PLATFORM.md`, các test, parity), hoặc sửa tên đề tài.
5. **Số liệu kết quả GĐ1** (Mean Rank IC 0,0235–0,0254, ICIR 2,82–2,90, 14/14 fold) đến từ các notebook Kaggle v4/v5, chạy một seed.
   - Theo `context/05_evaluation/` của repo, **chưa có lần chạy dữ liệu thật nào được tái lập qua `qam`**.
   - Báo cáo tiếp theo cần **chạy lại bằng pipeline chính thức, ghi rõ provenance** (commit, seed, thiết bị, phiên bản thư viện), và rà các mục trong `validity_and_known_issues.md` có ảnh hưởng tới cấu hình được báo cáo hay không. Đây là đúng loại câu hỏi GVPB sẽ hỏi ([05c §3](05c-rubric-CE-va-sau-dai-hoc.md)).

## B. Đối chiếu GĐ1 với rubric ĐACN và khung của thầy

| Hạng mục | Trạng thái | Nhận xét và việc cần làm |
|---|---|---|
| **Bìa** | ⚠️ | Có ĐHQG, Trường, Khoa, logo, loại báo cáo, tên đề tài, GVHD, SVTH kèm MSSV, tháng năm. **Thiếu** số hội đồng, thư ký (GĐ2 cần thêm GVPB), mã môn (CO4029/CO4337) |
| Lời cam đoan, lời cảm ơn, **tóm tắt** | ❌ | Bản Việt không có. Bản Anh có Declaration nhưng chưa được nối vào |
| Danh mục từ viết tắt | ❌ | Rất cần: báo cáo dùng dày đặc OOS, IC, ICIR, PIT, LSTM, MASTER, TTL, DV… |
| Đánh số trang i, ii cho phần đầu | ❌ | Phần đầu đang đánh số liền với thân bài |
| Ch.1 Bối cảnh, vấn đề nghiên cứu | ✅ | |
| Ch.1 **Phát biểu bài toán dạng setting/input/output/outcome** | ✅ | Mục "Phát biểu bài toán" có universe, $\mathbf X_t$, $\mathbf s_t$ và mục tiêu tương quan hạng. Đúng ý thầy |
| Ch.1 Mục tiêu đánh số | ✅ | 5 mục tiêu cụ thể |
| Ch.1 Phạm vi và giới hạn | ✅ | Có ghi rõ PnL, turnover, chi phí thuộc giai đoạn sau |
| Ch.1 **Thách thức** | ✅ | 4 thách thức |
| Ch.1 **Cách vượt qua từng thách thức** | ⚠️ | Đã giải quyết ở Ch.4 nhưng **không nối tường minh**. Thêm bảng "thách thức → giải pháp → mục tham chiếu" (yêu cầu số 2 của thầy) |
| Ch.1 **Yêu cầu đề tài** (ĐACN Câu 2, 10 điểm) | ❌ | Chưa có danh sách yêu cầu kiểm tra được (ví dụ: PIT tại $t$; không rò nhãn; Rank IC OOS > 0 có ý nghĩa thống kê; chạy lại cho kết quả bit-exact) |
| Ch.1 Kết quả dự kiến, đóng góp, **bố cục báo cáo** | ❌ | Cả ba đều thiếu |
| Ch.2 Cơ sở lý thuyết | ✅ | Đầy đủ: alpha, IC/ICIR, Fundamental Law, survivorship bias, leakage, walk-forward/purge/embargo, LSTM, self-attention, gating. Hình có ghi nguồn |
| Ch.2 Nói rõ kiến thức **được dùng ở đâu** | ⚠️ | Thêm câu "được dùng ở mục 4.x" ở cuối mỗi tiểu mục |
| Ch.3 **Công trình liên quan** | ⚠️ | Chỉ khoảng 1 trang: bảng phân loại 4 nhóm và 4 khoảng trống. Thầy yêu cầu **10–20 công trình**, rồi **chọn 3–5** và trình bày chi tiết từng công trình. Ứng viên rõ ràng: Gu–Kelly–Xiu; Fischer–Krauss; MASTER; Poh et al. (LTR); López de Prado (CV tài chính) |
| Ch.4 Dữ liệu, xử lý dữ liệu "thật kỹ" | ✅ | Điểm mạnh: timeline thông tin, retention buffer, bảng 20 features có công thức và ý nghĩa, RankGauss, market state |
| Ch.4 **Nhiều giải pháp và biện luận lựa chọn** (ĐACN Câu 4, **30 điểm**) | ⚠️ | Đã có Pearson vs Spearman và Gate vs No-Gate. **Thiếu** bảng so sánh phương án cho các quyết định kiến trúc chính: encoder thời gian (LSTM / GRU / TCN / Transformer), mô hình quan hệ giữa các mã (self-attention / GNN / không có), loss (MSE / pairwise / listwise / IC loss), universe (S&P 500 / R1000 / R3000; mục 2.3 đã có phần này, nên dùng làm khuôn) |
| Ch.5 **Bảng môi trường thực nghiệm** | ⚠️ | Chỉ ghi "một GPU của Kaggle". Thêm loại GPU, phiên bản thư viện, seed, thời gian chạy |
| Ch.5 Kết quả theo fold, tổng hợp, ablation | ✅ | Bảng, biểu đồ và phân tích tốt. Tự nêu rằng ablation bị lẫn yếu tố (đây là điểm cộng) |
| Ch.5 **Baseline** | ❌ | Chưa có Ridge, LightGBM, LSTM thuần, Transformer thuần (đã nhận trong mục hạn chế). Tài liệu AI Camp: "mô hình phải tốt hơn baseline" |
| Ch.5 **Hạn chế** | ✅ | 4 hạn chế cụ thể. Nên thêm **số liệu** đi kèm, theo kiểu đồ án mẫu RAG |
| Ch.6 Kết quả đạt được | ✅ | Có thể chuyển sang cách "ánh xạ theo chương/mục" như các mẫu |
| Ch.6 **Kế hoạch GĐ2: nội dung, thời gian, nhân sự, kết quả mong đợi** (ĐACN Câu 5, 10 điểm) | ❌ | Mới có 4 hướng. Cần **Gantt/WBS theo tuần**, cột **người phụ trách** (Hào / Cường / Hiếu) và **kết quả mong đợi đo được** |
| Ch.6 "Đã học được gì" và **cấu trúc LV dự kiến** (6–8 chương) | ❌ | Thầy yêu cầu trong khung đề cương |
| Phụ lục | ❌ | `appendixes.tex` và `appendixes/NWFCV.tex` có sẵn nhưng **chưa được `\input`** |
| Tài liệu tham khảo | ✅ | `references.bib` có 49 mục, 21 mục được trích dẫn trong `main.tex`. Kiểu IEEE số. Đã vượt ngưỡng 5 |
| Định dạng reference theo mẫu Cơ điện tử tr.5 | ⚠️ | IEEE không ghi năm ngay sau tên tác giả. Hỏi GVHD có bắt buộc mẫu này không. Lấy BibTeX từ Google Scholar |
| Đánh số theo chương (Hình 2.3, (3.1)) | ❌ | Hình, bảng và công thức đều **đánh số liên tục toàn bài** (Hình 1, 2…; (1), (2)…). Dùng class có `\chapter`, hoặc `\numberwithin{equation}{section}` (làm tương tự cho `figure` và `table`) |
| Caption bảng ở trên, hình ở dưới | ✅ | |
| Ngôn ngữ | ⚠️ | Trộn nhiều từ tiếng Anh trong câu tiếng Việt (features, universe, fold, score…). Thống nhất: lần đầu viết thuật ngữ Việt kèm tiếng Anh trong ngoặc, đưa vào danh mục thuật ngữ, rồi chạy Turnitin và DoIT |
| **Minh chứng làm việc nhóm** (ABET GVHD câu 11–15) | ❌ | Thêm bảng phân công và tự đánh giá đóng góp (phụ lục). Lưu biên bản họp |
| **Lý giải dùng tài nguyên, đạo đức** (ABET) | ❌ | Ghi rõ nguồn dữ liệu (CRSP qua WRDS, có giấy phép, không phân phối lại), thư viện và giấy phép, hạ tầng (Kaggle/Modal), và cách dùng AI hỗ trợ (bản Declaration tiếng Anh đã có ý này) |
| **Lợi ích thực tế có minh chứng** | ⚠️ | Mới chỉ có Fundamental Law. GĐ2 cần PnL ròng sau chi phí, turnover, so với benchmark |

## C. Khung đề xuất cho báo cáo tiếp theo (GĐ2 / ĐATN, 7–8 chương)

1. **Giới thiệu:** bối cảnh; problem statement (input/output); **yêu cầu đề tài** (đánh số, kiểm tra được); mục tiêu (khớp tên đề tài); phạm vi; **thách thức → cách vượt qua (bảng)**; đóng góp; bố cục.
2. **Cơ sở lý thuyết:** viết gọn lại phần GĐ1, mỗi mục ghi "được dùng ở …".
3. **Công trình liên quan:** 10–20 công trình; chọn 3–5 và viết chi tiết; bảng so sánh có cột "khác biệt với đề tài này".
4. **Dữ liệu và thiết kế đánh giá:** PIT universe; nguồn và giấy phép dữ liệu; features; targets; walk-forward, purge, embargo; các bất biến và lý do.
5. **Phương pháp đề xuất:** kiến trúc; loss; **bảng so sánh phương án cho mỗi quyết định**.
6. **Hệ thống MLOps và hiện thực:** kiến trúc `qam` (data → train → portfolio); module và variant; experiment YAML; kiểm thử và parity; tái lập. Chương này lấy điểm ABET (thiết kế, mẫu kiến trúc, phong cách code, tài liệu) và giữ tên đề tài trung thực.
7. **Thực nghiệm và đánh giá:**
   - bảng môi trường;
   - **baseline**; **nhiều seed** (trung bình ± độ lệch);
   - chất lượng tín hiệu và **danh mục long–short ròng sau chi phí**;
   - ablation tách riêng từng yếu tố;
   - so sánh với kết quả đã công bố;
   - phân tích lỗi và chế độ thị trường;
   - **các mối đe dọa đến tính hợp lệ** (lấy từ `validity_and_known_issues.md`: chọn trên OOS, multiple testing, Deflated Sharpe).
8. **Kết luận:** kết quả ánh xạ theo chương; **hạn chế có số liệu**; hướng phát triển kèm lời giải cụ thể.

Phụ lục: chi tiết features, kết quả từng fold và từng seed, bảng phân công, hướng dẫn chạy lại, link repo.

## D. Checklist trước mỗi lần nộp

- [ ] Tên đề tài thống nhất trên bìa, tờ nhiệm vụ, slide và proposal; mục tiêu khớp tên.
- [ ] Đã đọc lại tờ nhiệm vụ: mỗi nhiệm vụ có chương hoặc mục trả lời và có kết quả. Đây là thước đo cho 50/100 điểm.
- [ ] Mỗi quyết định thiết kế lớn có ít nhất 2 phương án thay thế và lập luận chọn.
- [ ] Mỗi con số trong bảng có thể truy về một run có provenance.
- [ ] Hạn chế được viết bằng số liệu; không có tuyên bố quá mức (ví dụ "zero look-ahead").
- [ ] Kế hoạch giai đoạn sau có Gantt, người phụ trách và kết quả mong đợi.
- [ ] Mọi ý mượn đều có `[x]`; reference lấy từ Google Scholar; Turnitin (và DoIT nếu viết tiếng Việt) đã chạy.
- [ ] Phần đầu (bìa, cam đoan, cảm ơn, tóm tắt, mục lục, danh sách hình, bảng, từ viết tắt) đầy đủ; phụ lục đã được `\input`.
- [ ] Slide theo template ĐHBK, logo đúng phiên bản, có đủ Hội đồng/GVHD/GVPB/SVTH; có slide backup cho các câu hỏi phản biện dự đoán được; tập dượt đúng giờ.
- [ ] Đã tự rà theo 6 phần của file "Prompt mẫu" ([05c §3](05c-rubric-CE-va-sau-dai-hoc.md)).

## Nguồn

Từ kho tài liệu: xem phần Nguồn của các file [02](02-cau-truc-de-cuong.md), [04](04-quy-dinh-trinh-bay.md), [05a](05a-rubric-DACN-va-de-cuong.md), [05b](05b-rubric-LVTN-CS.md), [06](06-dan-do-cua-thay.md), [07](07-bai-hoc-tu-do-an-mau.md). Riêng file này dùng nhiều nhất:

- `HD viết ĐA, ĐC, LV, LA/Form_Danhgia_DAchuyennganh-DAMHKTMT_20230424_v2.docx` (#32)
- `HD viết ĐA, ĐC, LV, LA/Nội dung và cấu trúc đề cương.docx` (#0)
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Phieu Danh Gia LVTN Nganh CS _GVHD_20210625_phan hoi 20210707.pdf` (#49)
- `HD viết ĐA, ĐC, LV, LA/Project Instruction_AICamp_Computer Vision Project_v2.docx` (#8)

Từ repo (không thuộc zip): `repository/reports/phase1/main.tex`, `phase1/Main.pdf`, `phase1/{pre-report,intro,…}.tex`, `phase1/README.md`, `reports/README.md`, `reports/thesis/README.md`, `reports/proposal/proposal.md`, `repository/context/05_evaluation/{validity_and_known_issues,reported_v27_results}.md`.
