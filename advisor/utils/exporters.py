"""
FASE 5 - Ekspor laporan Excel & PDF langsung dari memori (BytesIO).

Input: dict hasil run_prediction() (+ kunci 'input' yang diisi view).
Semua kunci opsional dibaca dengan .get(), jadi file ini tetap jalan walau
anggota lain menambah/menghapus sebagian field hasil prediksi.
"""
import io
from datetime import datetime

from django.http import HttpResponse


def rp(n) -> str:
    try:
        return "Rp " + f"{float(n):,.0f}".replace(",", ".")
    except (TypeError, ValueError):
        return "-"


def _g(h: dict, *keys, default="-"):
    """Ambil nilai pertama yang ada dari beberapa kemungkinan nama kunci."""
    for k in keys:
        if h.get(k) is not None:
            return h[k]
    return default


_KNOWN_KEYS = {
    "input", "chart_data", "model_info", "saran_teks", "saran_langkah",
    "dti_ratio", "eir_ratio", "disposable_income", "risiko_rf", "prob_rf", "risiko_xgb", "prob_xgb",
    "rekomendasi_cicilan", "rekomendasi_kebutuhan", "rekomendasi_cadangan", "rekomendasi_tabungan",
    "sisa_bebas",
}


def _has_projection(h: dict) -> bool:
    cd = h.get("chart_data") or {}
    return bool(cd.get("labels") and cd.get("saldo_standar"))


def _fmt_extra(k: str, v):
    if k == "model_source" and str(v).lower() == "ml":
        return "Machine Learning (Random Forest & XGBoost)"
    if isinstance(v, bool):
        return "Ya" if v else "Tidak"
    if isinstance(v, float):
        return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if isinstance(v, int):
        return f"{v:,}".replace(",", ".")
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v)
    return str(v)


def _extras(h: dict) -> list:
    rows = []
    for k, v in h.items():
        if k in _KNOWN_KEYS or v is None or isinstance(v, dict):
            continue
        if isinstance(v, (list, tuple)) and any(isinstance(x, (dict, list)) for x in v):
            continue
        rows.append((str(k).replace("_", " ").title(), _fmt_extra(k, v)))
    return rows


def _sections(h: dict) -> dict:
    inp = h.get("input") or {}
    sections = _base_sections(h, inp)
    extra = _extras(h)
    if extra:
        sections["Informasi Tambahan"] = extra
    return sections


def _base_sections(h: dict, inp: dict) -> dict:
    cadangan = _g(h, "rekomendasi_cadangan", "rekomendasi_tabungan", default=0)
    sisa = h.get("sisa_bebas") or 0
    total = (h.get("rekomendasi_cicilan") or 0) + (h.get("rekomendasi_kebutuhan") or 0) + cadangan + sisa
    return {
        "Data Input": [
            ("Nama / label hutang", str(inp.get("nama_hutang") or "Pinjaman Utama")),
            ("Pemasukan / bulan", rp(inp.get("pemasukan"))),
            ("Total hutang", rp(inp.get("total_hutang"))),
            ("Tenor", f"{inp.get('tenor_bulan', '-')} bulan"),
            ("Pengeluaran pokok / bulan", rp(inp.get("pengeluaran_pokok"))),
            ("Tanggal jatuh tempo", f"Setiap tanggal {inp.get('tanggal_jatuh_tempo', '-')}"),
        ],
        "Hasil Feature Engineering": [
            ("Debt-to-Income Ratio (DTI)", f"{_g(h, 'dti_ratio')}%"),
            ("Expense-to-Income Ratio (EIR)", f"{_g(h, 'eir_ratio')}%"),
            ("Disposable Income", rp(h.get("disposable_income"))),
        ],
        "Rekomendasi Alokasi Anggaran Bulanan": [
            ("Cicilan hutang", rp(h.get("rekomendasi_cicilan"))),
            ("Kebutuhan sehari-hari", rp(h.get("rekomendasi_kebutuhan"))),
            ("Dana cadangan / tabungan", rp(cadangan)),
            ("Sisa bebas (belum dialokasikan)", rp(sisa)),
            ("TOTAL (= pemasukan)", rp(total)),
        ],
    }


def _model_rows(h: dict) -> list:
    return [
        ["Model", "Prediksi Risiko", "Confidence / Probabilitas"],
        ["Random Forest", _g(h, "risiko_rf"), f"{_g(h, 'prob_rf')}%"],
        ["XGBoost", _g(h, "risiko_xgb"), f"{_g(h, 'prob_xgb')}%"],
    ]


def _saran(h: dict) -> list:
    out = [h["saran_teks"]] if h.get("saran_teks") else []
    out += list(h.get("saran_langkah") or [])
    return out


# --------------------------------------------------------------------------- #
# Excel
# --------------------------------------------------------------------------- #
def export_excel_response(h: dict, username: str = "") -> HttpResponse:
    from openpyxl import Workbook
    from openpyxl.chart import LineChart, Reference
    from openpyxl.styles import Alignment, Font, PatternFill

    cd = h.get("chart_data") or {}
    fill, font = PatternFill("solid", fgColor="0D6EFD"), Font(bold=True, color="FFFFFF")

    def section_header(ws, row, title):
        ws.cell(row=row, column=1, value=title)
        for c in range(1, 4):
            cell = ws.cell(row=row, column=c)
            cell.fill, cell.font = fill, font
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=3)

    wb = Workbook()
    ws = wb.active
    ws.title = "Ringkasan"
    ws["A1"] = "Laporan Smart Debt & Cashflow Advisor"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = f"Dibuat: {datetime.now():%d-%m-%Y %H:%M}" + (f"  |  Pengguna: {username}" if username else "")

    r = 4
    for judul, rows in _sections(h).items():
        section_header(ws, r, judul)
        r += 1
        for k, v in rows:
            ws.cell(row=r, column=1, value=k)
            ws.cell(row=r, column=2, value=v)
            ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=3)
            r += 1
        r += 1

    section_header(ws, r, "Komparasi Model ML")
    r += 1
    for idx_m, row in enumerate(_model_rows(h)):
        for c, v in enumerate(row, 1):
            cell = ws.cell(row=r, column=c, value=v)
            if idx_m == 0:
                cell.font = Font(bold=True)
        r += 1
    r += 1

    section_header(ws, r, "Saran Otomatis")
    r += 1
    for s in _saran(h):
        ws.cell(row=r, column=1, value=s).alignment = Alignment(wrap_text=True, vertical="center")
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=3)
        ws.row_dimensions[r].height = 42
        r += 1

    ws.column_dimensions["A"].width = 36
    ws.column_dimensions["B"].width = 24
    ws.column_dimensions["C"].width = 28

    if _has_projection(h):
        ws2 = wb.create_sheet("Proyeksi_Pelunasan")
        for c, v in enumerate(["Bulan", "Sisa Hutang (Cicilan Standar)", "Sisa Hutang (Akselerasi ML)"], 1):
            cell = ws2.cell(row=1, column=c, value=v)
            cell.fill, cell.font = fill, font
        for i, label in enumerate(cd["labels"]):
            ws2.append([label, cd["saldo_standar"][i], cd["saldo_akselerasi"][i]])
            ws2.cell(row=ws2.max_row, column=2).number_format = "#,##0"
            ws2.cell(row=ws2.max_row, column=3).number_format = "#,##0"
        for col, w in zip("ABC", (12, 30, 30)):
            ws2.column_dimensions[col].width = w
        n = len(cd["labels"])
        chart = LineChart()
        chart.title, chart.y_axis.title, chart.x_axis.title = "Proyeksi Sisa Hutang", "Rupiah", "Bulan"
        chart.add_data(Reference(ws2, min_col=2, max_col=3, min_row=1, max_row=n + 1), titles_from_data=True)
        chart.set_categories(Reference(ws2, min_col=1, min_row=2, max_row=n + 1))
        chart.height, chart.width = 8, 18
        ws2.add_chart(chart, "E2")

    buf = io.BytesIO()
    wb.save(buf)
    resp = HttpResponse(buf.getvalue(),
                        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    resp["Content-Disposition"] = 'attachment; filename="Laporan_Smart_Debt_Advisor.xlsx"'
    return resp


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def export_pdf_response(h: dict, username: str = "") -> HttpResponse:
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing, String
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    cd = h.get("chart_data") or {}
    styles = getSampleStyleSheet()
    esc = lambda t: str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def table(data, widths, header_row=False):
        t = Table(data, colWidths=widths, hAlign="LEFT")
        st = [
            ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F4F7FB")]),
        ]
        if header_row:
            st += [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D6EFD")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        t.setStyle(TableStyle(st))
        return t

    story = [
        Paragraph("Laporan Smart Debt &amp; Cashflow Advisor", styles["Title"]),
        Paragraph(
            f"Dibuat: {datetime.now():%d-%m-%Y %H:%M}"
            + (f" &nbsp;|&nbsp; Pengguna: {esc(username)}" if username else ""),
            styles["Normal"],
        ),
        Spacer(1, 10),
    ]

    idx = 1
    for judul, rows in _sections(h).items():
        story += [
            Paragraph(f"{idx}. {judul}", styles["Heading3"]),
            table([[esc(a), esc(b)] for a, b in rows], [7 * cm, 9 * cm]),
            Spacer(1, 6),
        ]
        idx += 1

    story += [
        Paragraph(f"{idx}. Komparasi Model Klasifikasi Risiko", styles["Heading3"]),
        table(_model_rows(h), [5 * cm, 5.5 * cm, 5.5 * cm], header_row=True),
        Spacer(1, 6),
    ]
    idx += 1

    story.append(Paragraph(f"{idx}. Saran Tindakan", styles["Heading3"]))
    for i, s in enumerate(_saran(h)):
        story.append(Paragraph(esc(s) if i == 0 else "&bull; " + esc(s), styles["Normal"]))
    story.append(Spacer(1, 8))
    idx += 1

    if _has_projection(h):
        n = len(cd["labels"])
        d = Drawing(16 * cm, 6.2 * cm)
        lp = LinePlot()
        lp.x, lp.y, lp.width, lp.height = 45, 25, 14.5 * cm, 4.4 * cm
        lp.data = [
            [(i + 1, v / 1e6) for i, v in enumerate(cd["saldo_standar"])],
            [(i + 1, v / 1e6) for i, v in enumerate(cd["saldo_akselerasi"])],
        ]
        lp.lines[0].strokeColor, lp.lines[1].strokeColor = colors.HexColor("#0D6EFD"), colors.HexColor("#198754")
        lp.xValueAxis.valueMin, lp.xValueAxis.valueMax = 1, max(n, 2)
        lp.yValueAxis.valueMin = 0
        lp.xValueAxis.labels.fontSize = lp.yValueAxis.labels.fontSize = 7
        d.add(lp)
        d.add(String(45, 6.2 * cm - 12, "Sisa hutang (juta Rp) per bulan | biru: cicilan standar, hijau: akselerasi ML", fontSize=7))
        story += [
            PageBreak(),
            Paragraph(f"{idx}. Proyeksi Sisa Hutang", styles["Heading3"]),
            Spacer(1, 4),
            d,
        ]

    buf = io.BytesIO()
    SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Laporan Smart Debt Advisor",
    ).build(story)
    resp = HttpResponse(buf.getvalue(), content_type="application/pdf")
    resp["Content-Disposition"] = 'attachment; filename="Laporan_Smart_Debt_Advisor.pdf"'
    return resp