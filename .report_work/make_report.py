import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape
sys.path.insert(0, str(Path('.report_deps').resolve()))
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted, KeepTogether, PageBreak

root=Path.cwd()
source=(root/'.report_work'/'report.md').read_text(encoding='utf-8')
word_path=root/'Neuro_Snake_Project_Report.docx'
pdf_path=root/'Neuro_Snake_Project_Report.pdf'
if word_path.exists() or pdf_path.exists():
    raise FileExistsError('A report output already exists; not overwriting it.')

# Parse the Page's Markdown into shared blocks, preserving all paragraphs and tables.
lines=source.splitlines(); blocks=[]; i=0
while i<len(lines):
    line=lines[i]
    if not line.strip(): i+=1; continue
    if line.startswith('```'):
        language=line[3:].strip(); i+=1; code=[]
        while i<len(lines) and not lines[i].startswith('```'):
            code.append(lines[i]); i+=1
        i+=1
        if language=='mermaid':
            code=['Rank 0: game snapshot', '    |', 'MPI_Scatter: observation packets', '    |', 'Ranks 0, 1, 2, 3: each calculates its snake\'s action', '    |', 'MPI_Gather: collect all actions', '    |', 'Rank 0: resolve the game step, then repeat']
        blocks.append(('code','\n'.join(code))); continue
    if line.startswith('|'):
        rows=[]
        while i<len(lines) and lines[i].startswith('|'):
            row=[x.strip() for x in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r'[:\- ]+',x or ' ') for x in row): rows.append(row)
            i+=1
        blocks.append(('table',rows)); continue
    m=re.match(r'^(#{1,3})\s+(.*)',line)
    if m: blocks.append(('heading', (len(m.group(1)),m.group(2)))); i+=1; continue
    m=re.match(r'^(-|\d+\.)\s+(.*)',line)
    if m: blocks.append(('list',(m.group(1),m.group(2)))); i+=1; continue
    p=[line]; i+=1
    while i<len(lines) and lines[i].strip() and not re.match(r'^(#{1,3}\s|\||```|-\s|\d+\.\s)',lines[i]):
        p.append(lines[i]);i+=1
    blocks.append(('paragraph',' '.join(p)))

def pieces(value):
    # Preserve bold and inline code instead of leaving Markdown markers visible.
    parts=re.split(r'(\*\*.*?\*\*|`[^`]+`)',value)
    for part in parts:
        if not part: continue
        if part.startswith('**') and part.endswith('**'): yield part[2:-2], 'bold'
        elif part.startswith('`') and part.endswith('`'): yield part[1:-1], 'code'
        else: yield part, 'normal'

def doc_text(paragraph, value):
    for part,kind in pieces(value):
        run=paragraph.add_run(part)
        if kind=='bold': run.bold=True
        if kind=='code': run.font.name='Consolas';run.font.size=Pt(9)

def pdf_text(value):
    parts=[]
    for part,kind in pieces(value):
        safe=escape(part)
        if kind=='bold': safe='<b>'+safe+'</b>'
        if kind=='code': safe='<font face="Courier" size="8.4">'+safe+'</font>'
        parts.append(safe)
    return ''.join(parts)

# Word document, editable and with real tables.
doc=Document(); section=doc.sections[0]
section.top_margin=Inches(.75);section.bottom_margin=Inches(.70);section.left_margin=Inches(.80);section.right_margin=Inches(.80)
styles=doc.styles
normal=styles['Normal'];normal.font.name='Calibri';normal.font.size=Pt(10.5);normal.paragraph_format.space_after=Pt(6)
for n,size in [('Title',27),('Heading 1',17),('Heading 2',12.5)]:
    style=styles[n];style.font.name='Calibri';style.font.size=Pt(size);style.font.color.rgb=RGBColor.from_string('173C54')
header=section.header.paragraphs[0];header.text='NEURO SNAKE  |  PROJECT REPORT';header.style='Caption'
footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run('Neuro Snake  |  Page ')
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
doc.add_heading('Neuro Snake',0)
p=doc.add_paragraph('Project and Parallel Computing Report');p.style='Subtitle'
p=doc.add_paragraph('Project status as documented on 23 December 2026');p.runs[0].italic=True
p=doc.add_paragraph('Game design  •  Neural networks  •  OpenMP  •  MPI  •  CUDA  •  Viva preparation');p.paragraph_format.space_after=Pt(14)
for kind,data in blocks:
    if kind=='heading':
        level,value=data;doc.add_heading(value,level=min(level,3))
    elif kind=='paragraph':
        p=doc.add_paragraph();doc_text(p,data)
    elif kind=='list':
        marker,value=data;p=doc.add_paragraph(style='List Bullet' if marker=='-' else 'List Number');doc_text(p,value)
    elif kind=='code':
        p=doc.add_paragraph();p.paragraph_format.left_indent=Inches(.18);p.paragraph_format.space_after=Pt(7)
        run=p.add_run(data);run.font.name='Consolas';run.font.size=Pt(8);run.font.color.rgb=RGBColor.from_string('244A60')
    elif kind=='table':
        if not data: continue
        cols=max(map(len,data));table=doc.add_table(rows=0,cols=cols);table.style='Light Shading Accent 1';table.alignment=WD_TABLE_ALIGNMENT.CENTER
        table.autofit=True
        for ri,row in enumerate(data):
            cells=table.add_row().cells
            for j in range(cols):
                cell=cells[j];cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER;p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(3)
                doc_text(p,row[j] if j<len(row) else '')
                if ri==0:
                    for run in p.runs:run.bold=True
        doc.add_paragraph().paragraph_format.space_after=Pt(1)
doc.save(word_path)

# PDF is independently typeset from the same source, with wrapping and page numbers.
pdfmetrics.registerFont(TTFont('Segoe','C:/Windows/Fonts/segoeui.ttf'))
pdfmetrics.registerFont(TTFont('Segoe-Bold','C:/Windows/Fonts/segoeuib.ttf'))
pdfmetrics.registerFontFamily('Segoe',normal='Segoe',bold='Segoe-Bold',italic='Segoe',boldItalic='Segoe-Bold')
pstyle=getSampleStyleSheet()
body=ParagraphStyle('ReportBody',fontName='Segoe',fontSize=9.2,leading=14.0,spaceAfter=6,textColor=colors.HexColor('#243646'))
h1=ParagraphStyle('ReportH1',fontName='Segoe-Bold',fontSize=15,leading=19,textColor=colors.HexColor('#173c54'),spaceBefore=13,spaceAfter=7,keepWithNext=True)
h2=ParagraphStyle('ReportH2',parent=h1,fontSize=11.5,leading=15,spaceBefore=9,spaceAfter=5)
small=ParagraphStyle('TableCell',parent=body,fontSize=8.1,leading=11,spaceAfter=0)
cover=ParagraphStyle('ReportCover',fontName='Segoe-Bold',fontSize=26,leading=32,textColor=colors.HexColor('#173c54'),spaceAfter=6)
subtitle=ParagraphStyle('ReportSubtitle',parent=body,fontSize=14,leading=19,textColor=colors.HexColor('#35637b'),spaceAfter=12)
code_style=ParagraphStyle('CodeBlock',fontName='Courier',fontSize=7.5,leading=10,leftIndent=8,spaceBefore=3,spaceAfter=8,textColor=colors.HexColor('#244a60'))
page=SimpleDocTemplate(str(pdf_path),pagesize=A4,rightMargin=19*mm,leftMargin=19*mm,topMargin=19*mm,bottomMargin=18*mm,title='Neuro Snake: Project and Parallel Computing Report',author='Neuro Snake Project')
story=[Paragraph('Neuro Snake',cover),Paragraph('Project and Parallel Computing Report',subtitle),Paragraph('Project status as documented on 23 December 2026',body),Spacer(1,8)]
for kind,data in blocks:
    if kind=='heading':
        level,value=data;story.append(Paragraph(escape(value),h1 if level==1 else h2))
    elif kind=='paragraph':story.append(Paragraph(pdf_text(data),body))
    elif kind=='list':
        marker,value=data; bullet='•' if marker=='-' else marker
        style=ParagraphStyle('ListLine',parent=body,leftIndent=16,firstLineIndent=-13)
        story.append(Paragraph(escape(bullet)+'  '+pdf_text(value),style))
    elif kind=='code':
        # Source code uses ASCII text; use a plain-language diagram for the Mermaid block.
        safe=data.replace('→','->').replace('×','x')
        story.append(Preformatted(safe,code_style))
    elif kind=='table' and data:
        cols=max(map(len,data)); available=A4[0]-38*mm
        widths=([available*.34,available*.66] if cols==2 else [available*.22,available*.49,available*.29] if cols==3 else [available/cols]*cols)
        rows=[[Paragraph(pdf_text(row[j] if j<len(row) else ''),small) for j in range(cols)] for row in data]
        t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#d9e8ee')),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#b9cbd2')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6)]))
        story.extend([t,Spacer(1,7)])
def footer_pdf(canvas,doc):
    canvas.saveState();canvas.setFont('Segoe',8);canvas.setFillColor(colors.HexColor('#6b7e88'))
    canvas.drawString(19*mm,10*mm,'Neuro Snake | Project and Parallel Computing Report')
    canvas.drawRightString(A4[0]-19*mm,10*mm,str(doc.page));canvas.restoreState()
page.build(story,onFirstPage=footer_pdf,onLaterPages=footer_pdf)
print('DOCX:',word_path,word_path.stat().st_size,'bytes')
print('PDF:',pdf_path,pdf_path.stat().st_size,'bytes')
print('Parsed blocks:',len(blocks))
