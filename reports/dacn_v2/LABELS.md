# Nhãn tham chiếu chéo (dacn_v2)

Nhãn chương, mục, mục con và phụ lục đã đặt trong khung. Không đổi tên nhãn; tham chiếu bằng `\ref{...}`, ví dụ `mục~\ref{sec:data-timeline}`, `Chương~\ref{ch:method}`, `Phụ lục~\ref{ch:app-features}`.

Nhãn mới do người viết chương tự đặt (`fig:`, `tab:`, `eq:`, `sec:`) nên có tiền tố theo chương để tránh trùng, ví dụ `fig:data-...`, `tab:exp-...`, `eq:method-...`.

| Số | Tiêu đề | Nhãn | Tệp |
|---|---|---|---|
| Chương 1 | Giới thiệu | `ch:intro` | `chapters/ch1.tex` |
| 1.1 | Bối cảnh và động lực | `sec:intro-motivation` | `chapters/ch1.tex` |
| 1.2 | Phát biểu bài toán và phạm vi | `sec:intro-problem` | `chapters/ch1.tex` |
| 1.3 | Mục tiêu và yêu cầu | `sec:intro-objectives` | `chapters/ch1.tex` |
| 1.4 | Thách thức và hướng giải quyết | `sec:intro-challenges` | `chapters/ch1.tex` |
| 1.5 | Đóng góp và bố cục báo cáo | `sec:intro-contributions` | `chapters/ch1.tex` |
| Chương 2 | Cơ sở lý thuyết | `ch:background` | `chapters/ch2.tex` |
| 2.1 | Tín hiệu alpha và kiểm chứng out-of-sample | `sec:bg-signal-oos` | `chapters/ch2.tex` |
| 2.2 | Mô hình học sâu cho xếp hạng | `sec:bg-deep-ranking` | `chapters/ch2.tex` |
| 2.2.1 | LSTM và attention pooling | `sec:bg-lstm-attnpool` | `chapters/ch2.tex` |
| 2.2.2 | Self-attention và tính permutation-equivariant | `sec:bg-self-attention` | `chapters/ch2.tex` |
| 2.2.3 | Market-guided gating | `sec:bg-market-gating` | `chapters/ch2.tex` |
| 2.2.4 | Learning-to-rank và soft ranking | `sec:bg-ltr` | `chapters/ch2.tex` |
| 2.3 | Danh mục và chi phí giao dịch | `sec:bg-portfolio-costs` | `chapters/ch2.tex` |
| 2.4 | Đánh giá hiệu quả danh mục | `sec:bg-portfolio-eval` | `chapters/ch2.tex` |
| Chương 3 | Công trình liên quan | `ch:related` | `chapters/ch3.tex` |
| 3.1 | Tổng quan | `sec:rw-overview` | `chapters/ch3.tex` |
| 3.2 | Mô hình dự báo và tạo alpha | `sec:rw-alpha` | `chapters/ch3.tex` |
| 3.3 | Tối ưu danh mục và kiểm soát rủi ro | `sec:rw-portfolio` | `chapters/ch3.tex` |
| 3.4 | MLOps tài chính và kiến trúc dữ liệu | `sec:rw-mlops` | `chapters/ch3.tex` |
| 3.5 | Các công trình nền tảng | `sec:rw-foundations` | `chapters/ch3.tex` |
| 3.5.1 | Gu, Kelly và Xiu (2020) | `sec:rw-gu2020` | `chapters/ch3.tex` |
| 3.5.2 | Poh và cộng sự (2021) | `sec:rw-poh2021` | `chapters/ch3.tex` |
| 3.5.3 | MASTER (Li và cộng sự, 2024) | `sec:rw-master` | `chapters/ch3.tex` |
| 3.5.4 | Epstein và cộng sự (2025) | `sec:rw-epstein2025` | `chapters/ch3.tex` |
| Chương 4 | Chuẩn bị dữ liệu | `ch:data` | `chapters/ch4.tex` |
| 4.1 | Nguồn dữ liệu | `sec:data-sources` | `chapters/ch4.tex` |
| 4.2 | Dòng thời gian thông tin | `sec:data-timeline` | `chapters/ch4.tex` |
| 4.3 | Universe cổ phiếu | `sec:data-universe` | `chapters/ch4.tex` |
| 4.4 | Đặc trưng và chuẩn hóa | `sec:data-features` | `chapters/ch4.tex` |
| 4.5 | Nhãn và mẫu huấn luyện | `sec:data-labels` | `chapters/ch4.tex` |
| Chương 5 | Phương pháp đề xuất | `ch:method` | `chapters/ch5.tex` |
| 5.1 | Tổng quan phương pháp | `sec:method-overview` | `chapters/ch5.tex` |
| 5.2 | Kiến trúc mô hình xếp hạng | `sec:method-architecture` | `chapters/ch5.tex` |
| 5.3 | Huấn luyện và lựa chọn mô hình | `sec:method-training` | `chapters/ch5.tex` |
| 5.4 | Xây dựng danh mục chịu phí | `sec:method-portfolio` | `chapters/ch5.tex` |
| 5.4.1 | Danh mục cơ sở | `sec:method-base-portfolio` | `chapters/ch5.tex` |
| 5.4.2 | Chiến lược cost-resilient | `sec:method-cost-resilient` | `chapters/ch5.tex` |
| 5.4.3 | Tối ưu theo nhân tố rủi ro | `sec:method-factor-opt` | `chapters/ch5.tex` |
| 5.4.4 | Mô phỏng giao dịch | `sec:method-simulation` | `chapters/ch5.tex` |
| 5.5 | So sánh và lựa chọn phương án | `sec:method-alternatives` | `chapters/ch5.tex` |
| 5.5.1 | Tầng tín hiệu | `sec:method-alt-signal` | `chapters/ch5.tex` |
| 5.5.2 | Tầng danh mục | `sec:method-alt-portfolio` | `chapters/ch5.tex` |
| 5.6 | Giải quyết các thách thức | `sec:method-challenges` | `chapters/ch5.tex` |
| Chương 6 | Hiện thực hệ thống | `ch:system` | `chapters/ch6.tex` |
| 6.1 | Kiến trúc hệ thống | `sec:sys-architecture` | `chapters/ch6.tex` |
| 6.2 | Thiết kế mô-đun và cấu hình | `sec:sys-modules-config` | `chapters/ch6.tex` |
| 6.3 | Kiểm thử và tái lập | `sec:sys-testing-repro` | `chapters/ch6.tex` |
| Chương 7 | Thực nghiệm và đánh giá | `ch:experiments` | `chapters/ch7.tex` |
| 7.1 | Thiết lập thực nghiệm | `sec:exp-setup` | `chapters/ch7.tex` |
| 7.2 | Chất lượng tín hiệu | `sec:exp-signal` | `chapters/ch7.tex` |
| 7.3 | Hiệu quả danh mục | `sec:exp-portfolio` | `chapters/ch7.tex` |
| 7.4 | Độ tin cậy và hạn chế | `sec:exp-reliability` | `chapters/ch7.tex` |
| Chương 8 | Tổng kết và kế hoạch | `ch:conclusion` | `chapters/ch8.tex` |
| 8.1 | Kết quả và bài học | `sec:concl-results` | `chapters/ch8.tex` |
| 8.2 | Kế hoạch giai đoạn 2 | `sec:concl-phase2` | `chapters/ch8.tex` |
| 8.2.1 | Nội dung công việc | `sec:concl-phase2-tasks` | `chapters/ch8.tex` |
| 8.2.2 | Tiến độ và phân công | `sec:concl-phase2-schedule` | `chapters/ch8.tex` |
| 8.3 | Cấu trúc dự kiến của luận văn | `sec:concl-thesis-outline` | `chapters/ch8.tex` |
| Phụ lục A | Danh mục đặc trưng | `ch:app-features` | `appendices/A.tex` |
| Phụ lục B | Độ đo và giao thức kiểm chứng | `ch:app-metrics` | `appendices/B.tex` |
| Phụ lục C | Kết quả chi tiết | `ch:app-results` | `appendices/C.tex` |
| Phụ lục D | Hướng dẫn tái lập | `ch:app-reproduce` | `appendices/D.tex` |
| Phụ lục E | Phân công và quản lý dự án | `ch:app-management` | `appendices/E.tex` |

## Macro trong preamble

| Macro | Tác dụng |
|---|---|
| `\eng{term}` | In nghiêng thuật ngữ tiếng Anh giữ nguyên |
| `\tbd` | Ô số liệu chờ điền (gạch "—" màu cam) |
| `\todo{...}` | Ghi chú việc cần làm, chữ đỏ trong ngoặc vuông |
| `\figplaceholder{cao}{mô tả}` | Khung hình chờ vẽ, ví dụ `\figplaceholder{6cm}{Sơ đồ pipeline}` |
| `\glossentry{term}{giải thích}` | Không in gì; chỉ ghi `GLOSSENTRY: term` vào `main.log`. Thuật ngữ mới phải thêm bằng tay vào `frontmatter/glossary.tex` |
| `\ac{KEY}`, `\acs{KEY}`, `\acl{KEY}` | Viết tắt (gói `acronym`), định nghĩa trong `frontmatter/abbreviations.tex` |

Toán tử có sẵn: `\Corr`, `\Cov`, `\Var`, `\rk`, `\erfinv`, `\med`, `\MAD`, `\clip`, `\softmax`, `\GELU`, `\LN`, `\SMA`, `\topk`. Môi trường: `proposition` (Mệnh đề), `definition` (Định nghĩa), `proof`.
