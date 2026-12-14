# 01. Các loại báo cáo và các giai đoạn

[← Mục lục](README.md)

## Tóm tắt

| Loại | Là gì | Ai chấm, chấm bằng gì | Ghi chú cho nhóm |
|---|---|---|---|
| **Đề cương LVTN** (CSE, chương trình cũ) | Bản kế hoạch chi tiết cho LVTN: giới thiệu, kiến thức nền, công trình liên quan, đề xuất ban đầu, kế hoạch | GVHD/GVPB, phiếu "Nhận xét đề cương luận văn" (A–D) | Theo thầy Khương, nội dung đề cương sẽ dùng lại cho LVTN, nên viết phần nền tảng và công trình liên quan càng nhiều càng tốt ([06](06-dan-do-cua-thay.md)) |
| **ĐACN** = **ĐATN giai đoạn 1** (*Specialized Project*, CO4029) | Báo cáo GĐ1: nền tảng, công trình liên quan, đề xuất, hiện thực/thực nghiệm sơ khởi, **kế hoạch GĐ2** | Hội đồng, phiếu chấm ĐACN 100 điểm ([05a](05a-rubric-DACN-va-de-cuong.md)) | Đây là loại báo cáo của `reports/phase1/` |
| **ĐATN giai đoạn 2** (*Capstone Project*, CO4337) | Báo cáo cuối: đầy đủ phương pháp, hiện thực, đánh giá, so sánh, kết luận, hướng phát triển | GVHD + GVPB + Hội đồng, phiếu "LVTN/ĐATN ngành CS" ([05b](05b-rubric-LVTN-CS.md)) | Phiếu 2023 gộp tên "Luận văn/Đồ án tốt nghiệp" |
| **LVTN** (luận văn tốt nghiệp đại học) | Tên cũ của sản phẩm tốt nghiệp, chấm bằng cùng bộ tiêu chí với ĐATN | GVHD, GVPB, Hội đồng (phiếu khoa) + phiếu chấm mẫu trường (nhận xét tự do) | Các luận văn mẫu HK201–212 thuộc loại này |
| LVThS, TT2 (thạc sĩ), chuyên đề TS | Bậc sau đại học | Phiếu riêng ([05c](05c-rubric-CE-va-sau-dai-hoc.md)) | Chỉ để tham khảo. Kho tài liệu **không có** tài liệu nào về luận án tiến sĩ ngoài một dòng trong tên file "Prompt mẫu" |

## Hai giai đoạn của ĐATN, nhìn từ các báo cáo mẫu

- Bìa GĐ1 ghi *"SPECIALIZED PROJECT REPORT (CO4029)"*. Bìa GĐ2 của cùng đề tài ghi *"CAPSTONE PROJECT REPORT (CO4337)"*, cùng tên đề tài, cùng GVHD. (Báo cáo ZKP, #127 và #185.)
- Bìa GĐ1 ghi: ngành, số hội đồng (*Committee*), GVHD (*Instructors*), thư ký (*Secretary*), sinh viên, nơi và tháng năm. Bìa GĐ2 có thêm **GVPB (*Opponent*)**. Như vậy GVPB xuất hiện ở GĐ2.
- Thầy Khương giới thiệu các đồ án mẫu "để biết GĐ1 làm gì, GĐ2 làm gì, cách viết ra sao, cách phát triển từ GĐ1 sang GĐ2 như thế nào, cách tổ chức code ra sao và sản phẩm engineering lẫn research paper cuối cùng ra sao". Có ba hướng: **thuần engineering**, **thuần research** và **R&D**. Xem [07](07-bai-hoc-tu-do-an-mau.md).
- GĐ1 khép lại bằng chương **"Plan for Phase 2"** hoặc **"Future plan"** có Gantt/WBS. GĐ2 có thêm các chương *Implementation*, *Evaluation*, *Conclusion* (gồm *Limitations* và *Future work*), và phần lớn nội dung GĐ1 được viết lại cho gọn hơn.

## Mốc thời gian: kho tài liệu nói gì

- **Kho tài liệu không có lịch chính thức của khoa CSE** cho đề cương, ĐACN hay ĐATN. Phải lấy lịch từ khoa hoặc BK-eLearning.
- Các dấu vết gián tiếp:
  - Tờ nhiệm vụ LVTN mẫu trường (HK212) ghi ngày giao nhiệm vụ đầu tháng 1 và ngày hoàn thành đầu tháng 6. Phiếu chấm GVHD/GVPB mẫu trường được ký khoảng cuối tháng 5. Như vậy LVTN kéo dài khoảng một học kỳ.
  - Báo cáo GĐ1 mẫu đề ngày tháng 9 hoặc tháng 12, báo cáo GĐ2 đề ngày tháng 5. GĐ1 và GĐ2 là hai học kỳ liên tiếp.
  - **Khoa QLCN (năm 2017, chỉ để tham khảo):** phổ biến cuối tuần 2, đăng ký lĩnh vực giữa tuần 3, phân về bộ môn cuối tuần 3, gặp GVHD trong tuần 4, nộp đề cương cuối tuần 13, bảo vệ đề cương tuần 14, nộp kết quả tuần 15. Đề cương QLCN là môn 0 tín chỉ nhưng **phải đạt** mới được đăng ký LVTN. Sinh viên phải tự làm ít nhất 30 giờ, và GVHD phải ký vào đề cương trước khi nộp.

## Giấy tờ đi kèm

- **Thông tin đề tài (giai đoạn đề cương):** tên đề tài tiếng Việt và tiếng Anh, CBHD 1–3 (kèm email), ngành (KHMT / KTMT / liên ngành CS–CE), hệ (chính quy / chất lượng cao), số sinh viên, họ tên và MSSV, mô tả, nhiệm vụ (yêu cầu về nội dung và số liệu ban đầu), tài liệu tham khảo.
- **Mẫu "hướng đề tài":** mỗi đề tài có thể có tới 4 CBHD, kể cả người hướng dẫn từ doanh nghiệp. Mục "Số lượng sinh viên" ghi rõ kiến thức và kỹ năng cần có của từng vị trí.
- **Tờ "Nhiệm vụ luận án tốt nghiệp" (mẫu trường):** *"Sinh viên phải dán tờ này vào trang nhất của bản thuyết trình"*. Tờ gồm đầu đề, nhiệm vụ (các ý i, ii, iii), ngày giao, ngày hoàn thành, GVHD và phần hướng dẫn của từng người, chữ ký chủ nhiệm bộ môn và GVHD chính.
- **Phiếu chấm bảo vệ LVTN (mẫu trường, dành cho GVHD/GVPB):** thống kê số trang, số chương, số bảng, số hình, số tài liệu tham khảo; ưu điểm chính; thiếu sót chính; đề nghị (được bảo vệ / bổ sung thêm để bảo vệ / không được bảo vệ); 3 câu hỏi sinh viên phải trả lời trước hội đồng; đánh giá chung (giỏi / khá / trung bình) và điểm trên thang 10. Xem cách thầy viết ưu và nhược điểm ở [07](07-bai-hoc-tu-do-an-mau.md).

## Nguồn

Đường dẫn tính từ gốc zip. `[…]` là chỗ đã bỏ tên hoặc MSSV của sinh viên; `#n` là thứ tự của mục trong zip.

- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/Sample Projects guided by thầy Khương and his collbaorators.docx` (#20)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/242_ĐATN_420_[…] GĐ1.pdf` (#127), `…GĐ2.pdf` (#185)
- `HD viết ĐA, ĐC, LV, LA/ĐA mẫu, tiêu biểu/[…] et al - BaoCaoGD1 (ĐACN).pdf` (#207), `…BaoCaoGD2 (ĐATN).pdf` (#210)
- `HD viết ĐA, ĐC, LV, LA/Mau_DCLV_ThongTinDeTai 2021.docx` (#5)
- `HD viết ĐA, ĐC, LV, LA/Mau_huongdetai_DecuongLVTN_HK201.docx` (#29)
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Phieu cham mon De cuong LVTN_CS.docx` (#27)
- `HD viết ĐA, ĐC, LV, LA/Form_Danhgia_DAchuyennganh-DAMHKTMT_20230424_v2.docx` (#32)
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Forms mới/Phieu Danh Gia LVTN_DATN Nganh CS _GVHD_20230511.docx` (#117)
- `HD viết ĐA, ĐC, LV, LA/LVTN ĐH cũ/HK211-212/[…]/1. phieunhiemvuLVTN_mauTruong.docx` (#24)
- `HD viết ĐA, ĐC, LV, LA/LVTN ĐH cũ/HK211-212/[…]/2_phieuchamLVTN_GVHD-PB_mautruong (Nguyễn An Khương).docx` (#26)
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Noi dung pho bien - De cuong LVTN - Khoa QLCN, DHBK.pdf` (#112, slide 3–7)
- `HD viết ĐA, ĐC, LV, LA/Docs, Guides, Rubrics/Cach viet de cuong LVTN - Khoa QLCN, DHBK.pdf` (#44)
