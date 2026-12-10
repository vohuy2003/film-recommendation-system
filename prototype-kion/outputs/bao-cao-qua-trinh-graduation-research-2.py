"""Build the Vietnamese A4 report with ReportLab and Windows Calibri fonts."""

from html import escape
import os
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle


OUTPUT = Path(__file__).with_suffix(".pdf")
PROGRAM = "Graduation Research 2"
DATE = "25/11/2026"
STUDENT_NAME = ""
STUDENT_ID = ""
COURSE = ""
ADVISOR = ""

MARGIN = 49
CONTENT_EDGE = MARGIN + 6
WIDTH = A4[0] - 2 * CONTENT_EDGE
INK = colors.HexColor("#212C39")
ACCENT = colors.HexColor("#173A56")
MUTED = colors.HexColor("#4B5D6C")
RULE = colors.HexColor("#C9D4DD")
TINT = colors.HexColor("#EDF3F7")


def register_fonts():
    font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    fonts = {
        "Calibri": "calibri.ttf",
        "Calibri-Bold": "calibrib.ttf",
        "Calibri-Italic": "calibrii.ttf",
        "Calibri-BoldItalic": "calibriz.ttf",
        "Consolas": "consola.ttf",
    }
    for family, name in fonts.items():
        pdfmetrics.registerFont(TTFont(family, str(font_dir / name)))
    pdfmetrics.registerFontFamily(
        "Calibri", normal="Calibri", bold="Calibri-Bold",
        italic="Calibri-Italic", boldItalic="Calibri-BoldItalic",
    )


def make_styles():
    body = ParagraphStyle(
        "Body", fontName="Calibri", fontSize=11.2, leading=15.3,
        textColor=INK, spaceAfter=6.4,
    )
    return {
        "body": body,
        "kicker": ParagraphStyle(
            "Kicker", parent=body, fontName="Calibri-Bold", fontSize=11, leading=14,
            textColor=ACCENT, spaceAfter=7,
        ),
        "title": ParagraphStyle(
            "Title", parent=body, fontName="Calibri-Bold", fontSize=29, leading=32,
            textColor=ACCENT, spaceAfter=5, keepWithNext=True,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle", parent=body, fontSize=14.4, leading=18, textColor=MUTED, spaceAfter=12,
        ),
        "heading": ParagraphStyle(
            "Heading", parent=body, fontName="Calibri-Bold", fontSize=15.2, leading=19,
            textColor=ACCENT, spaceBefore=10, spaceAfter=6, keepWithNext=True,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=body, fontName="Calibri-Bold", fontSize=10.9,
            leading=14, textColor=ACCENT, spaceBefore=1, spaceAfter=5, keepWithNext=True,
        ),
        "cell": ParagraphStyle("Cell", parent=body, fontSize=10.9, leading=14, spaceAfter=0),
        "number": ParagraphStyle(
            "Number", parent=body, fontSize=10.9, leading=14, alignment=TA_RIGHT, spaceAfter=0,
        ),
        "small": ParagraphStyle(
            "Small", parent=body, fontSize=10.1, leading=13, textColor=MUTED, spaceAfter=5,
        ),
    }


def make_table(rows, widths, styles, *, numeric_after=None, highlight_last=False, header=True):
    cells = [
        [
            Paragraph(value, styles["number" if numeric_after is not None and col >= numeric_after else "cell"])
            for col, value in enumerate(row)
        ]
        for row in rows
    ]
    table = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=int(header), spaceAfter=8)
    rules = [
        ("FONTNAME", (0, 0), (-1, -1), "Calibri"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 5.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.2),
        ("LINEABOVE", (0, 0), (-1, 0), 0.7, RULE),
        ("LINEBELOW", (0, 0), (-1, -1), 0.45, RULE),
    ]
    if header:
        rules.append(("BACKGROUND", (0, 0), (-1, 0), TINT))
    if highlight_last:
        rules.append(("BACKGROUND", (0, -1), (-1, -1), TINT))
    table.setStyle(TableStyle(rules))
    return KeepTogether([table])


def draw_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.55)
    canvas.line(CONTENT_EDGE, 36, A4[0] - CONTENT_EDGE, 36)
    canvas.setFont("Calibri", 9.2)
    canvas.setFillColor(MUTED)
    canvas.drawString(CONTENT_EDGE, 23, PROGRAM)
    canvas.drawRightString(A4[0] - CONTENT_EDGE, 23, f"Trang {doc.page}")
    canvas.restoreState()


def report_story(styles):
    def paragraph(text, kind="body"):
        return Paragraph(text, styles[kind])

    story = [
        paragraph(f"{PROGRAM} &nbsp; / &nbsp; {DATE}", "kicker"),
        paragraph("Báo cáo quá trình", "title"),
        paragraph("Hệ gợi ý phim ứng dụng Graph Database", "subtitle"),
    ]
    identification = (
        ("Sinh viên", STUDENT_NAME), ("Mã sinh viên", STUDENT_ID),
        ("Học phần", COURSE), ("Giảng viên", ADVISOR),
    )
    for label, value in identification:
        if value:
            story.append(paragraph(f"<b>{label}</b> &nbsp; {escape(value)}", "small"))
    story.extend([
        paragraph(
            "<b>Kết quả đến thời điểm báo cáo.</b> Đồ án đã có bản demo chạy trên Neo4j, "
            "biết cập nhật 10 phim gợi ý khi người dùng tương tác. "
            "Cách chọn phim trong demo dựa trên kết quả so sánh các phương pháp trên dữ liệu xem Kion."
        ),
        paragraph("1. Ứng dụng làm gì?", "heading"),
        paragraph(
            "Mục tiêu là giúp một người tìm phim phù hợp ngay cả khi họ hiếm khi chấm sao. "
            "Khi người đó mới vào, ứng dụng gợi ý các phim được nhiều người xem. "
            "Sau khi họ mở phim hoặc thêm vào Yêu thích, ứng dụng dùng lịch sử đó để đổi thứ tự gợi ý."
        ),
        paragraph(
            "<b>Ví dụ.</b> Mai mới vào nên thấy các phim phổ biến. Sau khi Mai thêm một phim hoạt hình vào "
            "Yêu thích, các phim cùng thể loại có thể lên hạng. Khi lịch sử đủ ba phim khác nhau, ứng dụng "
            "tìm thêm phim mà những người từng xem các phim đó cũng thường xem. "
            "Phim Mai vừa tương tác rời danh sách khám phá để nhường chỗ cho phim khác."
        ),
        make_table(
            [
                ("<b>Số phim đã tương tác</b>", "<b>Cách chọn 10 phim gợi ý</b>"),
                ("0 phim", "Xếp theo số người đã xem phim trong dữ liệu Kion."),
                ("1-2 phim", "Ưu tiên theo thể loại của những phim trong lịch sử, kết hợp độ phổ biến."),
                ("Từ 3 phim", "Dùng ItemKNN để tìm phim thường được xem cùng bởi một nhóm người."),
            ],
            [153, WIDTH - 153], styles,
        ),
        paragraph("Quy trình của đồ án", "heading"),
        paragraph(
            "Đồ án thực hiện ba phần theo góp ý của giảng viên. Trước hết, bổ sung Kion để lấy dữ liệu xem thực tế. "
            "Tiếp theo, xây và so sánh các cách gợi ý trên cùng một bộ dữ liệu. Cuối cùng, đưa cách gợi ý đã chọn "
            "vào ứng dụng và kiểm tra xem danh sách có đổi đúng sau từng thao tác."
        ),
        paragraph(
            "Bản demo mô phỏng nút <b>Xem phim</b> bằng thao tác mở phim. Lượt mở và Yêu thích được lưu riêng "
            "với lịch sử xem Kion. Tỷ lệ phim đã xem dùng trong thí nghiệm đến từ Kion."
        ),
        PageBreak(),
        paragraph("2. Xây dựng dữ liệu đồ thị và ứng dụng", "heading"),
        paragraph("Neo4j và Cypher dùng để lưu, đọc lịch sử", "caption"),
        paragraph(
            "<b>Neo4j là hệ quản trị cơ sở dữ liệu đồ thị (Graph Database).</b> Nếu quen với cơ sở dữ liệu quan hệ, "
            "có thể hình dung mỗi dòng người dùng hoặc phim thành một <b>nút</b>, còn một bản ghi kết nối người dùng "
            "với phim thành một <b>quan hệ</b>. Cả nút lẫn quan hệ đều có thể mang thuộc tính. Ví dụ, tên phim nằm "
            "trên nút phim, còn tỷ lệ đã xem nằm trên quan hệ của chính người dùng với phim đó."
        ),
        paragraph(
            "<b>Cách xây.</b> Từ tệp danh mục phim, tạo nút <b>Movie</b> theo mã phim. Từ tệp tương tác, tạo nút "
            "<b>User</b> theo mã người dùng. Với mỗi bản ghi xem, dùng hai mã để tìm đúng hai nút và nối bằng quan hệ "
            "<b>WATCHED</b>. Ngày xem gần nhất và tỷ lệ đã xem được lưu trên quan hệ. Khi dùng app, nút Xem phim tạo "
            "quan hệ <b>OPENED</b>, còn thao tác thêm Yêu thích tạo quan hệ <b>FAVORITED</b>."
        ),
        paragraph(
            "<b>Cách dùng.</b> Cypher là ngôn ngữ truy vấn của Neo4j. Truy vấn dưới đây tìm nút người dùng 705, "
            "đi theo quan hệ WATCHED tới các nút phim và lấy tên phim cùng tỷ lệ đã xem."
        ),
        paragraph(
            '<font name="Consolas">MATCH (u:User {user_id: 705})-[r:WATCHED]-&gt;(m:Movie)<br/>'
            'RETURN m.title, r.watched_pct</font>',
            "small",
        ),
        paragraph("Python và Streamlit ghép thành ứng dụng", "caption"),
        paragraph(
            "<b>Python</b> là ngôn ngữ dùng để xử lý dữ liệu và tính điểm gợi ý. Ứng dụng dùng thư viện kết nối "
            "Neo4j cho Python để gửi truy vấn Cypher và nhận dữ liệu. <b>Streamlit</b> là thư viện tạo giao diện web "
            "từ mã Python. Giao diện demo có ô chọn hồ sơ, bảng 10 phim kèm lý do và các nút tương tác."
        ),
        paragraph(
            "<b>Luồng xử lý một lần bấm.</b> Streamlit nhận thao tác → Python ghi quan hệ vào Neo4j → Python đọc "
            "lịch sử mới, chọn cách chấm điểm và lọc phim đã tương tác → Streamlit hiển thị 10 phim mới. "
            "Neo4j giữ dữ liệu sau khi đóng hoặc tải lại giao diện."
        ),
        PageBreak(),
        paragraph("3. Xây dựng các cách gợi ý", "heading"),
        paragraph("Độ phổ biến · Quy tắc dựa trên số người xem", "caption"),
        paragraph(
            "<b>Cách xây.</b> Với mỗi phim, đếm số người khác nhau đã xem trong dữ liệu Kion. "
            "<b>Cách dùng.</b> Khi hồ sơ chưa có lịch sử, xếp các phim có nhiều người xem lên trước. "
            "Đây cũng là mốc so sánh để xem cá nhân hóa có cải thiện kết quả hay không."
        ),
        paragraph("Gợi ý theo thể loại · Phương pháp dựa trên nội dung", "caption"),
        paragraph(
            "<b>Cách xây.</b> Mỗi phim có các nhãn như hoạt hình, phiêu lưu hoặc trinh thám. Cộng điểm vào "
            "những thể loại xuất hiện trong lịch sử của từng người. Với dữ liệu Kion, phim được xem nhiều phần "
            "đóng góp nhiều điểm hơn phim chỉ được xem một phần nhỏ. <b>Cách dùng.</b> Khi có 1-2 phim trong "
            "lịch sử, chấm điểm phim theo mức độ trùng với các thể loại đó rồi kết hợp độ phổ biến."
        ),
        paragraph("ItemKNN · Lọc cộng tác dựa trên phim đồng xem", "caption"),
        paragraph(
            "<b>Lọc cộng tác</b> là cách dùng hành vi của nhiều người để gợi ý cho một người. Chẳng hạn, nếu nhiều "
            "khán giả cùng xem phim A và phim B, thì B có thể là gợi ý cho Mai sau khi Mai xem A. "
            "<b>Cách xây.</b> Từ dữ liệu huấn luyện, đếm số người xem cả hai phim, rồi điều chỉnh theo số người xem "
            "từng phim để phim quá phổ biến bớt lấn át. Mỗi phim lưu tối đa 120 phim có điểm tương đồng cao nhất."
        ),
        paragraph(
            "<b>Cách dùng.</b> Khi hồ sơ có từ 3 phim khác nhau, tra danh sách tương đồng của từng phim trong lịch sử. "
            "Một phim xuất hiện nhiều lần có thể cộng điểm từ nhiều phim nguồn. Bộ xếp hạng lọc phim đã tương tác "
            "và lấy tối đa 10 phim theo điểm. Nếu còn chỗ, bổ sung phim phổ biến. Danh sách tương đồng được "
            "tính trước để ứng dụng tra ngay sau mỗi lần bấm."
        ),
        paragraph("LightGCN · Mô hình học sâu trên đồ thị", "caption"),
        paragraph(
            "<b>Cách xây.</b> Lấy đồ thị người dùng và phim từ dữ liệu huấn luyện. Thay vì gán điểm theo thể loại, "
            "mô hình biểu diễn mỗi người và mỗi phim bằng 16 số. Mỗi biểu diễn nhận thêm thông tin từ các nút "
            "lân cận qua hai bước trên đồ thị. Trong lúc huấn luyện, <b>PyTorch</b> điều chỉnh các con số để "
            "phim người dùng đã xem thường có điểm cao hơn phim chưa có bản ghi xem."
        ),
        paragraph(
            "<b>Cách dùng.</b> Sau huấn luyện, dùng dãy số đã học để tính điểm cho từng cặp người dùng và phim. "
            "Đồ án dùng LightGCN làm phương pháp đối chứng trong thực nghiệm. Bản demo dùng ItemKNN cho nhóm "
            "có đủ lịch sử vì ItemKNN đạt kết quả cao hơn trên nhóm đó."
        ),
        PageBreak(),
        paragraph("4. Dữ liệu và cách kiểm tra chất lượng", "heading"),
        paragraph(
            "<b>Dữ liệu.</b> MovieLens-1M có điểm sao. Kion bổ sung dữ liệu hành vi từ một dịch vụ xem phim, "
            "gồm ngày xem gần nhất, thời lượng và tỷ lệ phim đã xem. "
            "Chẳng hạn, một bản ghi cho biết người dùng A đã xem 80% phim B. "
            "Sau khi lọc chỉ giữ nội dung loại phim, đồ án dùng <b>4.137.134 bản ghi tương tác</b> để đánh giá."
        ),
        paragraph(
            "<b>Câu hỏi kiểm tra.</b> Nếu chỉ biết lịch sử cũ, trong 10 phim gợi ý có bao nhiêu phim mà "
            "người dùng thực sự có bản ghi xem ở khoảng thời gian sau?"
        ),
        make_table(
            [
                ("<b>Thời gian trong năm 2021</b>", "<b>Dùng để làm gì</b>"),
                ("Đến hết 04/08", "Học từ lịch sử và lập kho 11.531 phim có trong tập huấn luyện."),
                ("05-14/08", "Chọn cấu hình và cách gợi ý cho từng nhóm người dùng."),
                ("15-22/08", "Đo kết quả trên lịch sử về sau. Các cách dùng chung kho phim và loại phim đã xem trong dữ liệu học."),
            ],
            [162, WIDTH - 162], styles,
        ),
        paragraph(
            "<b>Recall@10</b> đo phần phim đúng mà danh sách tìm lại được. Ví dụ, nếu một người xem 4 phim "
            "trong kỳ kiểm tra và 2 phim xuất hiện trong top 10, Recall@10 của người đó là 50%. "
            "<b>NDCG@10</b> còn xét thứ hạng. Phim đúng đứng ở hạng 1 được tính cao hơn phim đúng đứng ở hạng 10."
        ),
        paragraph("So sánh trên cùng 3.000 người có ít nhất 3 phim trong lịch sử huấn luyện", "caption"),
        make_table(
            [
                ("<b>Phương pháp</b>", "<b>Recall@10</b>", "<b>NDCG@10</b>"),
                ("Độ phổ biến", "0,09325", "0,07067"),
                ("Thể loại và độ phổ biến, có xét tỷ lệ xem", "0,09691", "0,07460"),
                ("LightGCN", "0,10724", "0,08126"),
                ("<b>ItemKNN</b>", "<b>0,11837</b>", "<b>0,08673</b>"),
            ],
            [WIDTH - 161, 80.5, 80.5], styles, numeric_after=1, highlight_last=True,
        ),
        paragraph(
            "ItemKNN đạt điểm cao nhất trong nhóm trên. LightGCN được huấn luyện trên 3.341.444 bản ghi xem "
            "và được chấm trên cùng nhóm người, cùng kho phim với các phương pháp còn lại."
        ),
        paragraph(
            "Kion lưu ngày xem gần nhất cho mỗi cặp người dùng và phim. Kết quả phản ánh các bản ghi xem "
            "ở kỳ sau. Phép đo này chưa xác định được lần xem đầu tiên hay tỷ lệ bấm từ gợi ý trong ứng dụng.",
            "small",
        ),
        PageBreak(),
        paragraph("5. Kết quả đưa vào bản demo", "heading"),
        paragraph(
            "<b>Vì sao đổi cách gợi ý theo lịch sử?</b> Với nhóm chỉ có 1-2 phim, cách theo thể loại đạt "
            "NDCG@10 <b>0,12726</b>, cao hơn ItemKNN <b>0,10241</b>. Từ 3 phim trở lên, bảng trang trước "
            "cho thấy ItemKNN xếp hạng tốt nhất. Khi chưa có lịch sử, dùng độ phổ biến làm điểm xuất phát."
        ),
        paragraph(
            "Trên <b>9.000 người kiểm tra</b>, mỗi nhóm lịch sử lấy 3.000 người, quy tắc này đạt "
            "NDCG@10 <b>0,12425</b>. Mốc dùng phim phổ biến cho tất cả là <b>0,11781</b>. "
            "Mức tăng tương đối là <b>5,47%</b> trên mẫu kiểm tra này."
        ),
        paragraph("Hai ví dụ từ dữ liệu kiểm tra", "caption"),
        paragraph(
            "<b>Gợi ý tốt.</b> Với người dùng 359710, ItemKNN đưa <i>Moana</i> lên hạng 2 và "
            "<i>Rapunzel: A Tangled History</i> lên hạng 3. Người này có bản ghi xem cả hai phim ở kỳ sau. "
            "Cách theo thể loại bỏ sót cả hai trong top 10."
        ),
        paragraph(
            "<b>Gợi ý kém.</b> Với người dùng 118106, ItemKNN bỏ sót <i>Devyataev</i>. "
            "Cách theo thể loại xếp phim này hạng 1. Hai ca cho thấy chất lượng vẫn thay đổi theo từng hồ sơ."
        ),
        paragraph("Demo đã chạy đến đâu?", "heading"),
        paragraph(
            "Bản demo chạy với Neo4j <b>kion-learning</b> trên mẫu gồm <b>500 người dùng, 2.118 phim "
            "và 6.608 quan hệ xem</b>. Đã thử hồ sơ mới từ 0 đến 3 phim tương tác. "
            "Ứng dụng đổi danh sách, loại phim vừa tương tác và vẫn đọc được lịch sử sau khi mở phiên mới."
        ),
        paragraph(
            "<b>Mốc hiện tại.</b> Đã hoàn thành phần thực nghiệm và tích hợp luồng gợi ý vào bản demo, "
            "đạt mốc giữa bước 5 của lộ trình. Phần tiếp theo là hoàn thiện luồng tìm phim, xem chi tiết, "
            "quản lý lịch sử và kiểm tra lại cách cài đặt trên máy khác."
        ),
        paragraph("Nguồn tham khảo", "heading"),
        paragraph(
            "Trong phần khảo sát phương pháp mới, đồ án tìm hiểu <i>Beyond Immediate Click</i> (RecSys 2025). "
            "Bài báo nghiên cứu cách gợi ý phim tiếp theo dựa trên chuỗi hành vi và mức độ xem.",
            "small",
        ),
    ])
    references = (
        ("Kion Dataset", "https://github.com/irsafilo/KION_DATASET"),
        ("MovieLens-1M", "https://grouplens.org/datasets/movielens/1m/"),
        ("LightGCN (SIGIR 2020)", "https://arxiv.org/abs/2002.02126"),
        ("Beyond Immediate Click (RecSys 2025)", "https://doi.org/10.1145/3705328.3748076"),
    )
    story.extend(
        paragraph(
            f'{name} &nbsp; <link href="{url}" color="#173A56">{url}</link>',
            "small",
        )
        for name, url in references
    )
    return story


def main():
    register_fonts()
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=39, bottomMargin=48, title=f"Báo cáo quá trình - {PROGRAM}",
        subject="Hệ gợi ý phim ứng dụng Graph Database", author=STUDENT_NAME,
        initialFontName="Calibri", lang="vi-VN",
    )
    doc.build(report_story(make_styles()), onFirstPage=draw_footer, onLaterPages=draw_footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
