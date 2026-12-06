# Báo cáo ĐACN (CO4029) — bản nháp v2

**Bản nháp, chưa có số liệu thực:** ô `\tbd` (gạch cam) là số chờ điền, `\todo{...}` (chữ đỏ) là việc còn lại.

Biên dịch từ thư mục `repository/` (pdflatex + vntex, bibtex `unsrtnat`; tệp build nằm ngoài repo):
`latexmk -pdf -interaction=nonstopmode -outdir="$TMPDIR/dacn_v2" -cd reports/dacn_v2/main.tex`

Cấu trúc: `main.tex` (preamble, macro, bìa, thứ tự các phần) · `frontmatter/` (cam đoan, cảm ơn, tóm tắt, viết tắt, thuật ngữ) · `chapters/ch1.tex`…`ch8.tex` · `appendices/A.tex`…`E.tex` · `references.bib` · `images/` (chép từ `phase1/images/`).
Nhãn tham chiếu chéo và macro: `LABELS.md`. Khóa trích dẫn: `CITEKEYS.md`. Thuật ngữ mới thêm bằng tay vào `frontmatter/glossary.tex`.
