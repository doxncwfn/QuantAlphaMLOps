# Quy chuẩn viết báo cáo dacn_v4

Áp dụng cho mọi văn bản trong `parts/` và `apdx/`. Nguồn: quy chuẩn văn phong của nhóm (áp dụng cho v3), luật viết của Hào, và các quyết định chốt khi lập kế hoạch v4.

## 1. Giọng văn
- Viết ở ngôi thứ ba khách quan: "đề tài", "mô hình", "hệ thống", "chương này".
  - Không dùng tôi, chúng tôi, chúng ta, em, bạn.
  - Riêng lời cam đoan và lời cảm ơn được dùng "Nhóm".
- Viết câu chủ động, nói thẳng vào ý.
  - Bỏ câu rào đón: "có thể thấy rằng", "như đã biết", "điều này có nghĩa là".
  - Bỏ câu mở hoặc đóng sáo rỗng: "Trong bối cảnh hiện nay…", "Không thể phủ nhận…", "đóng vai trò vô cùng quan trọng…".
  - "được" không nêu tác nhân chỉ dùng khi tác nhân không quan trọng, ví dụ "Mô hình được huấn luyện…". Khi có chủ thể, viết "Đề tài chọn…".
- Trình bày phương pháp như một hệ thống hoàn chỉnh, không kể lịch sử phiên bản.
  - Không viết "v27", "v28", "fixed", "bản trước", "khắc phục", "cải tiến so với".
  - Không dùng định danh trong code (`mom_5`, `R6_ENS_…`). Gọi cấu hình bằng tên mô tả. Gọi đặc trưng và chỉ báo bằng tên chuẩn của chúng theo quy tắc thuật ngữ ở §4, ví dụ *Momentum*, *Amihud illiquidity*, RSI. Bảng đối chiếu tên với mã thí nghiệm đặt ngoài báo cáo (`plans/report-v4-notes.md`).

## 2. Đoạn và câu
- Đoạn văn theo hình kim tự tháp: câu đầu nêu luận điểm, các câu sau giải thích, lượng hóa, phân tích nguyên nhân. Mỗi đoạn một ý.
- Mức chi tiết theo vai trò của mục.
  - Mục động lực và giới thiệu (ví dụ 1.1) chỉ nêu bài toán, cái khó và việc đề tài làm.
  - Không liệt kê thành phần hay biện pháp kỹ thuật ở các mục này: *point-in-time*, kiểm thử, các loại lỗi *look-ahead* và thiên lệch sống sót, tên hàm *loss*, tên mô-đun. Các chi tiết đó thuộc về phát biểu bài toán, thách thức, cơ sở lý thuyết và phương pháp.
  - Chỉ giữ trích dẫn thiết yếu cho luận điểm.
- Mạch kể chuyện: các đoạn đi theo một chuỗi lập luận (bài toán → vì sao khó → đề tài làm gì), đoạn sau nối tiếp ý đoạn trước.
- Không nhắc tới code.
  - Báo cáo không chứa tên gói phần mềm, tên tệp, tên hàm, định danh `\texttt{}`, commit, "tệp cấu hình" hay "mã nguồn", hoặc lệnh chạy.
  - Mô tả bằng lời: "hệ thống \ac{MLOps} của đề tài", "cấu hình thí nghiệm", "phiên bản phần mềm", "kiểm thử tự động".
  - Ngoại lệ: Chương 6 (kiến trúc hệ thống) được nêu tên công cụ và dịch vụ (ví dụ DuckDB, MLflow, Cloud Run), vì lựa chọn công nghệ là nội dung của chương. Ngoại lệ này không bao gồm giá, hạn mức gói dịch vụ hay số liệu không có nguồn. Định danh code và lệnh chạy vẫn bị cấm.
- Bài toán chính và bài toán phụ.
  - Câu mang tính tiêu đề (tên đề tài, câu mở chương, câu mở tóm tắt) chỉ nêu bài toán chính: xếp hạng cổ phiếu theo *cross-section* bằng học sâu và chuyển thứ hạng thành danh mục *long–short*.
  - Các ràng buộc phụ như chi phí giao dịch chỉ xuất hiện ở nơi chúng có vai trò (phát biểu bài toán, tầng danh mục).
- Không viết đoạn vụn. Mỗi đoạn chứa trọn một lập luận, gồm luận điểm, lý do, dẫn chứng và hệ quả, thường dài 4–8 câu. Không tách một lập luận thành nhiều đoạn chỉ 2–3 câu.
- Cách viết một đoạn: lập luận dẫn dắt, số liệu chỉ là bằng chứng.
  1. Mỗi câu trả lời câu hỏi mà câu trước để lại: vì sao, vậy thì sao, cụ thể ra sao. Câu nào không trả lời câu hỏi nào thì bỏ hoặc chuyển sang đoạn khác.
  2. Mạch văn đi bằng chủ đề nối tiếp: câu sau lấy ý cuối câu trước làm chủ ngữ.
     - Không spam từ nối. Chỉ dùng từ nối ở chỗ quan hệ logic không tự hiện ra, khoảng 1–2 lần mỗi đoạn.
     - Không mở hai câu liên tiếp bằng từ nối.
     - Ưu tiên "nên", "vì" đặt giữa câu, hoặc động từ quan hệ như "cho thấy", "dẫn tới".
  3. Số liệu chỉ xuất hiện khi gánh một ý của lập luận, tối đa 2–3 con số mỗi đoạn.
     - Không đọc lại bảng từng ô.
     - Không cần độ chính xác thì diễn đạt định tính: "gần gấp đôi", "chưa tới một nửa".
  4. Mỗi bảng hoặc hình chỉ dẫn một lần, đặt ở câu mà nó chứng minh. Câu đầu đoạn nêu ý nghĩa, không mô tả bảng.
  5. Đoạn kết thúc bằng diễn giải (nguyên nhân, ý nghĩa, hệ quả), không kết thúc bằng một con số.
  6. Mỗi câu thuộc một trong ba loại, mỗi loại cần cơ sở riêng:
     - **Sự kiện**: truy được về bảng, hình, output notebook hoặc bảng fact phương pháp.
     - **Diễn giải trực tiếp**: suy ra ngay từ số liệu đã nêu, từ ngữ đúng mức (ví dụ "nhất quán về dấu", không viết "ổn định" khi độ lớn có biến động).
     - **Nguyên nhân hoặc cơ chế**: chỉ viết khi có trích dẫn, có thí nghiệm trong báo cáo (ví dụ ablation) hoặc có fact phương pháp làm cơ sở. Không có cơ sở thì không viết. Không dùng "nhiều khả năng" để đưa giả thuyết vào.
  7. Số định tính ("gấp đôi", "một nửa") phải tính lại từ số gốc trước khi viết.
  8. Mỗi lượt viết lại kèm một checklist "câu → loại → bằng chứng" đặt ngoài báo cáo, trong `plans/report-v4-review/checklist/`, để fact-check.
  - Khung đoạn theo loại mục:
    - Cơ sở lý thuyết: định nghĩa → vì sao cần cho bài toán → công thức → tính chất mà chương sau dùng.
    - Phương pháp: quyết định thiết kế → vấn đề nó giải → cách làm → hệ quả hoặc đánh đổi. Nêu lý do trước tham số; tham số để trong bảng.
    - Kết quả: phát hiện → bằng chứng chính → giải thích → ý nghĩa.
    - Kết luận: mục tiêu → bằng chứng → phần còn lại.
- Độ dài câu đếm theo âm tiết, không tính công thức và trích dẫn.
  - Câu trên 40 âm tiết bắt buộc tách.
  - Câu từ 35 âm tiết nên tách.
- Mỗi câu một đến hai ý.
- Khi cần từ nối, dùng từ đúng quan hệ logic: Do đó, Vì vậy, Nhờ đó, Ngược lại, Tuy nhiên, Cụ thể là. Không dùng "Ngoài ra" hay "Bên cạnh đó" để xếp chồng dữ kiện. Số lượng từ nối theo nguyên tắc 2 ở trên.
- Lượng hóa thay tính từ mơ hồ: không viết "vượt trội", "giảm mạnh", "đáng kể", "khá tốt" mà đưa con số. Chưa có số thì viết trung tính và gắn `\todo{Cần bổ sung số liệu}`.
- Viết động từ mạnh, tránh danh từ hóa và văn dịch.

## 3. Hình thức trình bày

**Ưu tiên văn xuôi liền mạch.** Mỗi mục kể một câu chuyện. Các ý nối với nhau bằng lập luận, không tách thành nhiều đoạn nhỏ, danh sách in đậm hay tiêu đề `\paragraph{}` rời rạc. Không trình bày cùng một nội dung vừa bằng danh sách vừa bằng bảng. Mẫu tham khảo: mục 1.1, do Hào viết lại.
| Nội dung | Hình thức |
|---|---|
| ≥ 3 đối tượng so sánh trên ≥ 2 thuộc tính | Bảng |
| ≥ 3 mục song song thật sự liệt kê được (thành phần, bước, tiêu chí, yêu cầu) và người đọc cần dò nhanh | Danh sách; được dùng nhãn in đậm `\item \textbf{Nhãn}: …` khi nhãn giúp tra cứu. Chỉ dùng khi cần: lập luận và giải thích vẫn viết bằng văn xuôi. Báo cáo hiện đang lạm dụng dạng này (nhận xét của Hào, 2026-12-13) |
| Các mục cần lập luận, trích dẫn, quan hệ nhân quả | Văn xuôi ("Thứ nhất, …") hoặc `\paragraph{Nhãn.}` |
| Lập luận, phân tích, giải thích công thức | Văn xuôi |

- Chương mở bằng một câu nêu phạm vi và lộ trình, kết thúc bằng `\section*{Tóm tắt chương}`.
- Mục mở bằng một câu liệt kê các thành phần và trỏ tới mục dùng chúng.

## 4. Thuật ngữ
- Mặc định giữ nguyên tên riêng và thuật ngữ tiếng Anh, viết trong `\eng{}`. Chỉ dịch sang tiếng Việt khi từ tiếng Việt thật sự phổ biến và đơn giản (lợi suất, biến động, danh mục, khối lượng, lợi suất qua đêm). Không tự đặt từ dịch cho thuật ngữ chuyên ngành.
- Các thuật ngữ đã chốt nằm trong `parts/glossary.tex`, chia hai nhóm.
  - Nhóm giữ nguyên, viết trong `\eng{}`: LSTM, Transformer, self-attention, attention pooling, embedding, gating, learning-to-rank, soft ranking, permutation-equivariant, loss, epoch, fold, walk-forward, purge, embargo, ablation, baseline, overfitting, seed, alpha, long–short, universe, cross-section, out-of-sample, point-in-time, look-ahead, backtest, turnover, drawdown, benchmark, pipeline, MLOps.
  - Nhóm dịch: viết tiếng Việt, lần đầu ghi tiếng Anh trong ngoặc. Ví dụ: lợi suất, danh mục, chi phí giao dịch, biến động, thiên lệch sống sót, rò rỉ dữ liệu, đặc trưng, nhãn, chuẩn hóa, hiệp phương sai, trung hòa ngành, kiểm thử, tái lập.
- Tên riêng của định luật, mô hình và phương pháp (ví dụ *Fundamental Law of Active Management*) giữ nguyên tiếng Anh, không tự Việt hóa.
- Mỗi khái niệm chỉ một tên:
  - "thiên lệch sống sót", không dùng "thiên kiến";
  - "đẳng biến hoán vị", không dùng "bất biến hoán vị";
  - "trạng thái thị trường", không dùng "bối cảnh vĩ mô", vì $q_t$ được tính từ giá và khối lượng.
  - "nhóm mua" và "nhóm bán khống" cho hai phía của danh mục long–short, không dùng "chân" (dịch từ *leg*, không phổ biến trong tài liệu tiếng Việt); "vị thế mua/bán khống" cho từng vị thế.
- Thuật ngữ mới chỉ giải thích một lần, trong ngoặc ngắn, kèm `\glossentry`.
- Từ viết tắt dùng `\ac{}` / `\acs{}` và không in nghiêng.

## 5. Ký hiệu (thống nhất cho Ch.2, 4, 5 và phụ lục)
| Ký hiệu | Nghĩa duy nhất |
|---|---|
| $K$ | số mã trong *universe* tại một ngày |
| $\mathbf{Q},\mathbf{K},\mathbf{V}$ | ma trận query, key, value của attention |
| $\mathbf{M}$ | ma trận mặt nạ attention |
| $M$ | số chiều trạng thái thị trường ($M = 28$) |
| $h$ | tầm dự báo (*horizon*); $h_{\max}$ là tầm dài nhất |
| $\mathbf{h}_\ell$ | trạng thái ẩn LSTM tại bước $\ell$ |
| $n_h$ | số head |
| $m_{i,t}$ | mặt nạ hợp lệ của mã $i$ ngày $t$ |
| $\mathcal{M}_s$ | tập tham chiếu của RankGauss |
| $c_f$ | hệ số nhân của nhân tố PCA |
| $c_{i,t}$ | ngữ cảnh *cross-section* đầu ra của Transformer |
| $z$ | dùng cục bộ (điểm z theo ngày, biến tách ADMM, soft-rank); nêu rõ nghĩa tại chỗ |
| $P$ | số phiên *purge* ($P_s$ ở Ch.4 và Phụ lục A là giá điều chỉnh, giữ nguyên vì dùng cục bộ) |
| $\bar S^{(k,w)}$ | trung bình trượt của trạng thái thị trường (không dùng $M^{(k,w)}$) |
| $\Omega,\ \xi$ | phương sai trạng thái và hệ số khuếch đại của bộ lọc Kalman |
| $\zeta_i$ | điểm vùng chết (*deadzone*) |
| $\mathbf{E}_t$ ($\mathbf{E}$ ở Ch.2) | ma trận token đầu vào Transformer; $\mathbf{E}_{\text{pos}}$ là *positional encoding* |
| $E$ | số phiên *embargo* |
| $N_{\text{val}}$ | độ dài tập kiểm định ($N_{\text{val}} = 400$); không dùng $V$ |
| $V$ | khối lượng giao dịch, chỉ ở Ch.4 và Phụ lục A |
| $\tilde U$, $\varsigma_j$ | ma trận tải và giá trị kỳ dị của PCA ($\varsigma_j^2$ là giá trị riêng); $U$ là ma trận tải đã nhân hệ số |
| $\lambda_1$, $\lambda_{2,i}$ | hệ số phạt L1 và phạt bậc hai; không dùng $\lambda_j$ cho giá trị riêng |
| $g_t$ | lợi suất gộp của danh mục |
| $\theta_t$ | hệ số mục tiêu biến động (Ch.5) |
| $\chi_{i,t}$, $\mathrm{ldv}_{i,t}$ | log giá trị giao dịch (đầu vào của ADV) và log ADV chuẩn hóa của hàng quy mô |
| $\phi(z)$ | hàm phạt theo biến tách $z$ của ADMM |
| $r_\eta$ | tỷ lệ nhiễu của bộ lọc Kalman ($r_\eta = 0{,}30$) |
| $q_{\text{tail}}$ | ngưỡng phân vị của IC đuôi ($5\%$) |
| $\bar k$ | số độ trễ của ước lượng HAC / Newey–West |
| $L$ | độ dài cửa sổ đầu vào ($L = 60$) |
| $\mathcal{S}_t$ | \eng{universe} tại ngày $t$ |
| $\mathcal{L}_t$, $\mathcal{B}_t$ | nhóm mua và nhóm bán khống của danh mục theo phân vị (mục 2.5) |
| $\mathcal{C}$, $\vartheta$ | tập cấu hình ứng viên và một cấu hình trong *walk-forward* lồng nhau (Phụ lục B) |

Danh mục chuẩn (*benchmark*) được gọi là "danh mục đồng tỷ trọng trên universe".

- Ký hiệu dùng font thường. `\mathbf` / `\bm` chỉ dành cho ma trận ($\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{M}, \mathbf{E}, \bm{\Sigma}, \mathbf{\Pi}, \mathbf{I}$), vector hằng ($\mathbf{0}, \mathbf{1}$) và $\mathbf{h}_\ell$.
- Mọi vector khác, Latin hay Hy Lạp, đều dùng font thường.

## 6. Công thức, hình, trích dẫn
- Phát biểu bằng lời trước, hình thức sau: trước mỗi định nghĩa hay công thức, dùng một hai câu giải thích khái niệm để người đọc hiểu ý, rồi mới viết "Về hình thức, …" kèm công thức.
- Dẫn vào công thức bằng một mệnh đề kết thúc bằng ":" hoặc "là", rồi định nghĩa ký hiệu bằng "trong đó…". Sau công thức có một câu nêu hệ quả.
- Tham chiếu hình đặt trong ngoặc ở cuối câu mà hình minh họa, hoặc cho hình làm chủ ngữ.
- Hình phải đọc được khi in trắng đen: không phân biệt thành phần bằng màu, và cũng không bằng độ đậm nhạt. Dùng hoa văn (pattern: gạch chéo, kẻ ngang, chấm, lưới), nét liền, đứt hoặc chấm, độ dày nét và nhãn chữ. Màu chỉ được dùng thêm, không mang nghĩa riêng.
- Trích dẫn dạng số `[n]`.
  - Khi tác giả là chủ ngữ, ghi tên tác giả trong câu: "Poh và cộng sự~\cite{Poh2021} chứng minh…".
  - Câu nêu luận điểm trước, trích dẫn sau.

## 7. Số liệu thực nghiệm
- Mọi số liệu về phương pháp phải khớp `plans/report-v4-review/01_v27fix_facts.md` (bảng fact v27 fix kèm file:line).
- Số liệu kết quả lấy từ output đã lưu của notebook tham chiếu.
- Báo cáo không chứa chú thích về nguồn gốc hay độ tin cậy của số liệu: không footnote, không ghi chú dưới bảng, không có câu kiểu "một lần chạy, chưa tái lập". Các lưu ý này ghi ở `plans/report-v4-notes.md`, bên ngoài repo.
- Vẫn giữ cách chia hai nhóm cấu hình theo Định nghĩa ở mục 5.4: nhóm định trước và nhóm chỉnh trên giai đoạn kiểm tra ($^\dagger$). Đây là nội dung phương pháp, không phải chú thích.
- Không dùng số của phương pháp khác (9 fold, giai đoạn từ 2007, peer graph, Russell-PIT theo kỳ 1/7).

## 8. Bảo toàn khi biên tập
- Không đổi nội dung kỹ thuật, công thức, `\label`, `\ref`, `\cite`, `\tbd`, `\todo` hay cấu trúc bảng.
- Hai ngoại lệ:
  - sửa fact sai so với code;
  - đổi mã cấu hình hoặc tên phiên bản thành tên mô tả.
