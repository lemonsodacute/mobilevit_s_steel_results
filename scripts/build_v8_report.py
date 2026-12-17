"""Build the V8 handoff report in Markdown, Word and PDF from the same sections.

Requires python-docx, reportlab, Pillow and Times New Roman (or set REPORT_FONT
and REPORT_BOLD to paths of two Unicode TrueType fonts).
"""
import csv
import os
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import WD_TABLE_ALIGNMENT
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports/v8"
REPO = "https://github.com/lemonsodacute/mobilevit_s_steel_results"
K = "https://github.com/codebypython/vision-attention-ml/blob/ddd364af9cc894a3c84a6931490233762fcf962a/src/models/rep_ms_dw.py"
title = "MobileViT-S V8 Clean trên bề mặt thép"
author = "Lê Nguyễn Châu Anh"
doc = Document()
doc.core_properties.author = author
doc.core_properties.title = title
doc.core_properties.comments = ""
sec = doc.sections[0]
sec.page_width,sec.page_height = Inches(8.5),Inches(11)
sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
for name, size in [("Normal",12),("Title",19),("Heading 1",17),("Heading 2",14),("Footer",10)]:
    s=doc.styles[name]
    s.font.name="Times New Roman"
    s.font.size=Pt(size)
    s.font.color.rgb=RGBColor.from_string("000000")
    s.font.bold=name not in ("Normal","Footer")
    for n in s.element.xpath("./w:rPr/w:rFonts"):
        for attr in list(n.attrib):
            if "theme" in attr.lower():
                n.attrib.pop(attr)
    for border in s.element.xpath("./w:pPr/w:pBdr"):
        border.getparent().remove(border)
    s.paragraph_format.space_after=Pt(6)
    s.paragraph_format.space_before=Pt(0 if name!="Heading 2" else 6)
    s.paragraph_format.line_spacing=1.1
footer=sec.footer.paragraphs[0]
footer.alignment=Align.CENTER
field=OxmlElement("w:fldSimple")
field.set(qn("w:instr"),"PAGE")
footer._p.append(field)
for name,key,file in [("Body","REPORT_FONT","times.ttf"),("Bold","REPORT_BOLD","timesbd.ttf")]:
    pdfmetrics.registerFont(TTFont(name,os.getenv(key,"C:/Windows/Fonts/"+file)))
pdf=Canvas(str(R/"Bao_Cao_Do_An.pdf"),pagesize=(612,792),invariant=1)
pdf.setAuthor(author)
pdf.setTitle(title)
md=[]
page=0
y=720


def text(content, style="Normal", size=None, link=None):
    global y
    p=doc.add_paragraph(style=style)
    size=size or doc.styles[style].font.size.pt
    run=p.add_run(content)
    run.font.size=Pt(size)
    bold=style!="Normal"
    if link:
        h=OxmlElement("w:hyperlink")
        h.set(qn("r:id"),p.part.relate_to(link,RT.HYPERLINK,is_external=True))
        run.font.color.rgb=RGBColor.from_string("0D646B")
        run.underline=True
        h.append(run._r)
        p._p.append(h)
        md.append(f"[{content}]({link})")
        content=f'<link href="{link}">{escape(content)}</link>'
    else:
        md.append({"Title":"# ","Heading 1":"## ","Heading 2":"### "}.get(style,"")+content)
        content=escape(content)
    if style=="Heading 2":
        y-=7
    flow=Paragraph(content,ParagraphStyle("line",fontName="Bold" if bold else "Body",
        fontSize=size,leading=size*1.24,textColor=colors.HexColor("#0D646B" if link else "#152833")))
    _,height=flow.wrap(468,720)
    y-=height
    flow.drawOn(pdf,72,y)
    y-=7
    return p


def finish():
    print("Page",page,"space remaining",round(y-65))
    if y<65:
        raise ValueError("Reflow report")
    pdf.setFillColor(colors.HexColor("#46616e"))
    pdf.setFont("Body",10)
    pdf.drawCentredString(306,36,str(page))
    pdf.showPage()


def section(name):
    global y,page
    if page:
        finish()
    page+=1
    y=720
    p=text(name,"Title" if page==1 else "Heading 1")
    if page>1:
        p.paragraph_format.page_break_before=True


def fig(idx,caption,width=6.4):
    global y
    path=next((R/"figures").glob(f"fig{idx:02d}_*.png"))
    with Image.open(path) as im:
        height=width*72*im.height/im.width
    p=doc.add_paragraph()
    p.alignment=Align.CENTER
    p.paragraph_format.keep_with_next=True
    p.paragraph_format.space_after=Pt(1)
    p.add_run().add_picture(str(path),width=Inches(width))
    y-=height
    pdf.drawImage(str(path),306-width*36,y,width*72,height)
    y-=5
    md.append(f"![{caption}](figures/{path.name})")
    text(caption,size=10)


def table(rows, widths):
    global y
    assert sum(widths)==468
    t=doc.add_table(rows=0,cols=len(widths))
    t.alignment=WD_TABLE_ALIGNMENT.CENTER
    t.autofit=False
    for col,width in zip(t.columns,widths):
        col.width=Pt(width)
    ls=[]
    for i,row in enumerate(rows):
        tr=t.add_row()
        if i==0:
            tr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        bg="224960" if i==0 else ("EDF3F5" if i%2 else "F8FAFC")
        fg="FFFFFF" if i==0 else "102A3B"
        y-=21
        x=72
        for j,(val,w,c) in enumerate(zip(row,widths,tr.cells)):
            c.width=Pt(w)
            shade=OxmlElement("w:shd")
            shade.set(qn("w:fill"),bg)
            c._tc.get_or_add_tcPr().append(shade)
            p=c.paragraphs[0]
            p.paragraph_format.space_after=p.paragraph_format.space_before=Pt(3)
            p.paragraph_format.line_spacing=1.0
            p.alignment=Align.RIGHT if j else Align.LEFT
            r=p.add_run(val)
            r.bold=i==0
            r.font.size=Pt(10.5)
            r.font.color.rgb=RGBColor.from_string(fg)
            pdf.setFillColor(colors.HexColor("#"+bg))
            pdf.rect(x,y,w,21,stroke=0,fill=1)
            pdf.setFillColor(colors.HexColor("#"+fg))
            pdf.setFont("Bold" if i==0 else "Body",10.5)
            (pdf.drawRightString if j else pdf.drawString)(x+w-6 if j else x+6,y+7,val)
            x+=w
        ls.append("| "+" | ".join(row)+" |")
    ls.insert(1,"|---|"+"---:|"*(len(widths)-1))
    md.append("\n".join(ls))
    y-=9


def data(name):
    with (R/"tables"/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


section(title)
text(author + ", thực nghiệm phân loại sáu loại khuyết tật",size=11)
text("V8 đạt 64,14 ± 6,53% Macro-F1 trên Blur gộp. So với V6 BlurPool, điểm trung bình tăng 2,91 điểm phần trăm nhưng còn cách mốc 65% khoảng 0,86 điểm. Enriched giảm 1,19 điểm. Hai trong ba seed vượt 65% trên Blur.")
text("Bốn chỉ số của nhóm","Heading 2")
comparisons=data("table2_main_comparison")
keys=["Phiên bản","Clean","Glare","Enriched","Blur"]
table([keys]+[[row[k].replace(".",",") for k in keys] for row in comparisons],[100,92,92,92,92])
text("Bảng 1. Macro-F1 (%) trung bình và độ lệch chuẩn mẫu của ba seed. V6 Clean là đối chứng đã thống nhất với nhóm. Các phiên bản còn lại là thí nghiệm bổ sung.",size=10)
text("Vì sao điểm Blur gộp cần xem theo seed?","Heading 2")
fig(5,"Hình 1. Mỗi đường nối hai kết quả cùng seed. Số trong ngoặc là thay đổi so với V6 BlurPool.",5.65)
text("Seed 42 tăng 10,35 điểm, seed 2026 tăng 1,84 điểm và seed 123 giảm 3,46 điểm. Độ lệch chuẩn tăng từ 2,66 lên 6,53 điểm. Với ba lần chạy, mức tăng trung bình chưa đủ để kết luận V8 luôn tốt hơn.")
text("Nguồn số liệu và mã tái lập của Lê Nguyễn Châu Anh",size=10,link=REPO+"/tree/4b6b0913267f32b611feefe866cc3f6711c88c7a/reports/tables")

section("Cách V8 xử lý một ảnh thép")
text("Mỗi vùng ảnh 224 × 224 tạo ba kênh đầu vào. Kênh xám giữ độ sáng ban đầu, CLAHE làm rõ tương phản cục bộ, còn Sobel lấy biên sau khi lọc song phương. Bộ chuẩn hóa dùng thống kê đã lưu trong checkpoint của từng seed.")
fig(1,"Hình 2. V8 kết hợp nhánh đặc trưng sâu với thống kê của ba tầng MobileViT.")
text("Từ đặc trưng cục bộ đến toàn ảnh","Heading 2")
text("Các khối MV2 trích xuất kết cấu cục bộ. Trong khối MobileViT, bước unfold sắp lại bản đồ đặc trưng thành các chuỗi. Transformer liên kết các vị trí giữa những vùng ảnh. Bước fold đưa các chuỗi về lưới không gian để ghép với đặc trưng cục bộ.")
text("Thay đổi so với V6 BlurPool","Heading 2")
text("V8 thay khối đa tỉ lệ ở stages 2, 3 và 4 bằng RepMSDW. Bốn nhánh tích chập theo kênh dùng nhân 3×3, 5×5, 1×5 và 5×1. Mô hình cộng chúng với đường tắt sau BatchNorm và giữ SiLU ở phép chiếu. Các nhánh ngang và dọc có thể học tín hiệu khác hướng. Thí nghiệm này chưa tách riêng tác động của từng nhánh.")
text("V8 giữ bộ lọc BlurPool tại năm lần giảm kích thước, SE và Residual Coordinate Attention. Trung bình và độ lệch chuẩn từ ba tầng tạo 768 giá trị. Mô hình chiếu chúng về 640 chiều, nhân 0,35 rồi cộng với đặc trưng sâu trước khi phân loại.")
text("Mã RepMSDW của Kiên, codebypython, commit ddd364a (MIT)",size=10,link=K)
text("Chi phí suy luận","Heading 2")
text("Mô hình chưa gộp nhánh có 5,5213 triệu tham số và 1,4873 G MACs theo THOP. Độ trễ Tesla T4 ở batch 1 là 12,70 ± 0,09 ms/ảnh. Đây là phép đo riêng của V8 trên Kaggle.")

section("Điều kiện huấn luyện và cách chấm điểm")
text("Trong 6.600 mẫu huấn luyện ngoại tuyến có 1.938 ảnh gốc và 6.599 mã băm pixel khác nhau. Một cặp ảnh patches trùng nhau trong tập huấn luyện. Kiểm tra theo ảnh gốc và pixel không phát hiện trùng giữa các phân vùng gốc.")
text("Mỗi seed học từ đầu 80 epoch với batch 32 và AMP FP16. AdamW dùng tốc độ học 0,001, weight decay 0,0005, warmup 5 epoch rồi cosine đến 0,00001. Hàm mất mát dùng label smoothing 0,05. Ba nguồn có cùng trọng số. Không thêm nhòe, tăng cường trực tuyến, EMA hay dừng sớm.")
fig(4,"Hình 3. Dấu chấm thể hiện checkpoint được chọn theo Macro-F1 validation, ưu tiên loss thấp hơn khi hòa.")
text("Điểm theo seed trên bảy tập","Heading 2")
names=dict(val="Validation",test_neu_clean="Clean",test_glare="Glare",test_enriched="Enriched",
           test_blur="Blur gộp",test_blur_7px="Blur 7 px",test_blur_11px="Blur 11 px")
rows=[["Tập","Ảnh","42","123","2026","TB ± SD"]]
for r in data("table4_stress_test"):
    rows.append([names[r["split"]],r["n"]]+[f'{float(r[k]):.2f}'.replace(".",",") for k in ("seed42","seed123","seed2026")]+
                [(r['macro_f1_mean']+" ± "+r['macro_f1_std']).replace(".",",")])
table(rows,[104,50,62,62,62,128])
text("Bảng 2. Macro-F1 (%). Các epoch được chọn lần lượt là 55, 50 và 25. Tất cả ba lượt đều chạy hết 80 epoch.",size=10)
text("Glare và hai mức nhòe được tạo từ cùng 360 ảnh Clean. Để tính Blur gộp, cộng hai ma trận nhầm lẫn rồi tính Macro-F1 trên 720 dự đoán cho từng seed. Sau đó mới tính trung bình và độ lệch chuẩn mẫu giữa các seed.")

section("Những lỗi còn lại khi ảnh bị nhòe")
text("So với V6 BlurPool, V8 tăng 1,80 điểm Macro-F1 ở 7 px và 4,67 điểm ở 11 px. Trên Blur gộp, F1 của patches tăng 12,78 điểm và inclusion tăng 10,36 điểm. Riêng crazing giảm từ 16,60% xuống 9,79%.")
fig(6,"Hình 4. Thứ tự lớp trên hai trục giống nhau. Mỗi hàng gồm 60 ảnh được dự đoán bởi ba mô hình.")
text("Trong 360 lượt dự đoán crazing ở cả hai mức nhòe, mô hình đúng 19 lượt và nhầm 284 lượt sang rolled-in_scale. Ở 11 px, không seed nào nhận đúng crazing. Các vết nứt nhỏ có thể mất độ tương phản khi nhòe ngang, trong khi các vết xước dài vẫn còn đủ tín hiệu.")
fig(10,"Hình 5. Ảnh neu_crazing_0001 với seed 42. Khi ảnh nhòe, dự đoán đổi từ crazing sang rolled-in_scale. Grad-CAM biểu diễn nhánh đặc trưng sâu của lớp được dự đoán.",4.95)
text("Giới hạn và cách sử dụng kết quả","Heading 2")
text("Hướng V8 được chọn sau khi nhóm đã xem các lượt thử trước. Vì vậy, kết quả có giá trị thăm dò. Cần thêm dữ liệu độc lập để kiểm tra độ bền với nhòe trong sản xuất.")
finish()
pdf.save()
doc.save(R/"ML_report_final.docx")
(R/"Bao_Cao_Do_An.md").write_bytes(("\n\n".join(md)+"\n").encode())
