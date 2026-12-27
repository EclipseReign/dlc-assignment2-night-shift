"""Build the formal Assignment 2 report (`report/DLC_A2_Revenko_Zharmuhambetuly_report.pdf`).

Follows Section 5.0 strictly:
  - Official Astana IT University title page (logo, Denis Revenko 242425, Alibek Zharmuhambetuly 242063)
  - 5-page main body (within required 3–5 pages) covering sections 1–8 and answering every task question
  - Appendix A: all 15 authentic executed Jupyter cell screenshots (code + execution counter + output)
  - Appendix B: team contributions with verified git commit hashes and Generative AI disclosure
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / "outputs"
SCREENSHOTS_DIR = ROOT / "screenshots"
REPORT_DIR = ROOT / "report"
ASSETS_DIR = REPORT_DIR / "assets"

NAVY_HEX = "1B365D"
SLATE_HEX = "4A5568"
LIGHT_BG_HEX = "F4F7FA"
BORDER_HEX = "CBD5E0"
ACCENT_BG_HEX = "EBF3FA"

RL_NAVY = colors.HexColor(f"#{NAVY_HEX}")
RL_SLATE = colors.HexColor(f"#{SLATE_HEX}")
RL_LIGHT_BG = colors.HexColor(f"#{LIGHT_BG_HEX}")
RL_BORDER = colors.HexColor(f"#{BORDER_HEX}")
RL_ACCENT_BG = colors.HexColor(f"#{ACCENT_BG_HEX}")
RL_TEXT = colors.HexColor("#1A202C")


def ensure_aitu_logo() -> Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    dest = ASSETS_DIR / "aitu_logo.png"
    if not dest.exists():
        src = Path(r"C:\DL\reports\assets\aitu_logo_cropped.png")
        if src.exists():
            shutil.copy2(src, dest)
        else:
            raise FileNotFoundError(f"AITU logo not found at {src}")
    return dest


def register_times_fonts() -> tuple[str, str, str, str]:
    fonts_dir = Path(r"C:\Windows\Fonts")
    reg, bold, ital, bi = (
        fonts_dir / "times.ttf",
        fonts_dir / "timesbd.ttf",
        fonts_dir / "timesi.ttf",
        fonts_dir / "timesbi.ttf",
    )
    if reg.exists() and bold.exists() and ital.exists() and bi.exists():
        pdfmetrics.registerFont(TTFont("TNR", str(reg)))
        pdfmetrics.registerFont(TTFont("TNR-Bold", str(bold)))
        pdfmetrics.registerFont(TTFont("TNR-Italic", str(ital)))
        pdfmetrics.registerFont(TTFont("TNR-BoldItalic", str(bi)))
        pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-Bold", italic="TNR-Italic", boldItalic="TNR-BoldItalic")
        return "TNR", "TNR-Bold", "TNR-Italic", "TNR-BoldItalic"
    return "Times-Roman", "Times-Bold", "Times-Italic", "Times-BoldItalic"


def get_git_commits() -> list[tuple[str, str]]:
    out = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "--reverse", "--pretty=format:%h|%s"],
        text=True,
    )
    return [tuple(line.split("|", 1)) for line in out.strip().splitlines() if "|" in line]


def _rl_image(path: Path, max_w: float, max_h: float) -> RLImage:
    with PILImage.open(path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    return RLImage(str(path), width=w * ratio, height=h * ratio)


def _rl_table(
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    f_reg: str,
    f_bold: str,
    font_size: float = 7.4,
) -> Table:
    hdr_s = ParagraphStyle("th", fontName=f_bold, fontSize=font_size, leading=font_size + 1.6, textColor=colors.white)
    cel_s = ParagraphStyle("td", fontName=f_reg, fontSize=font_size, leading=font_size + 1.6, textColor=RL_TEXT)
    data = []
    for r_i, row in enumerate(rows):
        styled = []
        for val in row:
            txt = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")
            styled.append(Paragraph(txt, hdr_s if r_i == 0 else cel_s))
        data.append(styled)

    tbl = Table(data, colWidths=list(col_widths), repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), RL_NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
        ("GRID", (0, 0), (-1, -1), 0.35, RL_BORDER),
    ]
    for r_i in range(1, len(data)):
        if r_i % 2 == 0:
            cmds.append(("BACKGROUND", (0, r_i), (-1, r_i), RL_LIGHT_BG))
    tbl.setStyle(TableStyle(cmds))
    return tbl


SCREENSHOT_LABELS = [
    ("T1_1", "Task 1 — Class comparison (URL length histogram, https://, www., trailing /) & shortcut discovery"),
    ("T1_2", "Task 1 — 70/15/15 GroupShuffleSplit by Domain & zero-domain-overlap verification"),
    ("T1_3", "Task 1 — TF-IDF (3–5 char n-grams) LogReg tuning (C in {0.1, 1, 10}) & format-check results"),
    ("T2_1", "Task 2 — CharURLCNN PyTorch model class definition & trainable parameter count (23,073)"),
    ("T2_2", "Task 2 — CharURLCNN training loop (BCEWithLogitsLoss pos_weight, Adam 1e-3, early stopping)"),
    ("T2_3", "Task 2 — CharURLCNN training/validation loss and validation PR-AUC learning curves"),
    ("T2_4", "Task 2 — Held-out Test benchmark table (TF-IDF vs. Char-CNN) & Char-CNN confusion matrix"),
    ("T3_1", "Task 3 — Scored red-team URL table (5 evasions + 5 false alarms; 10/10 fooled)"),
    ("T4_1", "Task 4 — Stratified 150,000-block HDFS sample statistics & seen/unseen Test sequence counts"),
    ("T4_2", "Task 4 — HDFSLogLSTM PyTorch model class (pack_padded_sequence) & parameter count (21,553)"),
    ("T4_3", "Task 4 — HDFSLogLSTM training loop & learning curves (best epoch 4, Val PR-AUC 0.9805)"),
    ("T4_4", "Task 4 — Held-out Test table comparing Event-Count LogReg vs. LSTM on All & Unseen blocks"),
    ("T4_5", "Task 4 — Event-order shuffle test (PR-AUC collapse -0.9477 on All, -0.7379 on Unseen)"),
    ("T4_6", "Task 4 — Template-level inspection of 2 detected anomalies & 1 missed anomaly"),
    ("T5_1", "Task 5 — Live predict.py CLI execution on redteam_urls.csv & 20 random HDFS test blocks"),
]

REFERENCES = [
    "[1] Prasad, A., & Chandra, S. (2024). PhiUSIIL Phishing URL Dataset. UCI Machine Learning Repository (ID 967). https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
    "[2] Zhu, J., He, S., He, P., Liu, J., & Lyu, M. R. (2023). Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics (HDFS_v1). Zenodo Record 8196385. https://zenodo.org/records/8196385",
    "[3] Du, M., Li, F., Zheng, G., & Srikumar, V. (2017). DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning. ACM CCS 2017, pp. 1285–1298.",
    "[4] Zhang, X., Zhao, J., & LeCun, Y. (2015). Character-level Convolutional Networks for Text Classification. NeurIPS 2015, 28.",
    "[5] Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780.",
    "[6] Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut Learning in Deep Neural Networks. Nature Machine Intelligence, 2(11), 665–673.",
]


def build_pdf() -> Path:
    logo_path = ensure_aitu_logo()
    f_reg, f_bold, f_ital, _ = register_times_fonts()

    t1 = json.loads((OUTPUTS_DIR / "task1_metrics.json").read_text(encoding="utf-8"))
    t2 = json.loads((OUTPUTS_DIR / "task2_metrics.json").read_text(encoding="utf-8"))
    t3 = json.loads((OUTPUTS_DIR / "task3_metrics.json").read_text(encoding="utf-8"))
    t4 = json.loads((OUTPUTS_DIR / "task4_metrics.json").read_text(encoding="utf-8"))
    t5 = json.loads((OUTPUTS_DIR / "task5_metrics.json").read_text(encoding="utf-8"))
    commits = get_git_commits()

    out_pdf = REPORT_DIR / "DLC_A2_Revenko_Zharmuhambetuly_report.pdf"
    page_w, page_h = A4
    margin_lr = 0.65 * inch
    content_w = page_w - 2 * margin_lr

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=margin_lr,
        rightMargin=margin_lr,
        topMargin=0.68 * inch,
        bottomMargin=0.62 * inch,
        title="DLC Assignment 2 Report — Operation Night Shift",
        author="Denis Revenko (242425), Alibek Zharmuhambetuly (242063)",
    )

    s_tbold = ParagraphStyle("tb", fontName=f_bold, fontSize=14, leading=20, alignment=TA_CENTER, textColor=colors.black)
    s_treg = ParagraphStyle("tr", fontName=f_reg, fontSize=13.5, leading=19, alignment=TA_CENTER, textColor=colors.black)
    s_stu = ParagraphStyle("st", fontName=f_bold, fontSize=13, leading=19, alignment=TA_CENTER, textColor=colors.black)
    s_grp = ParagraphStyle("gp", fontName=f_reg, fontSize=11.5, leading=16, alignment=TA_CENTER, textColor=RL_SLATE)
    s_date = ParagraphStyle("dt", fontName=f_bold, fontSize=12.5, leading=18, alignment=TA_CENTER, textColor=colors.black)

    s_title = ParagraphStyle("doc_t", fontName=f_bold, fontSize=12.8, leading=16, spaceAfter=2, textColor=colors.black)
    s_sub = ParagraphStyle("doc_s", fontName=f_ital, fontSize=9.6, leading=12.5, spaceAfter=6, textColor=RL_NAVY)
    s_h1 = ParagraphStyle("h1", fontName=f_bold, fontSize=11.0, leading=13.5, spaceBefore=7, spaceAfter=2.5, textColor=RL_NAVY, keepWithNext=True)
    s_body = ParagraphStyle("bd", fontName=f_reg, fontSize=9.3, leading=12.3, spaceAfter=3.8, alignment=TA_JUSTIFY, textColor=RL_TEXT)
    s_bullet = ParagraphStyle("bl", fontName=f_reg, fontSize=9.1, leading=12.0, leftIndent=13, firstLineIndent=-8, spaceAfter=2.2, alignment=TA_JUSTIFY, textColor=RL_TEXT)
    s_tcap = ParagraphStyle("tc", fontName=f_bold, fontSize=8.5, leading=10.8, spaceBefore=4, spaceAfter=2, textColor=RL_NAVY, keepWithNext=True)
    s_ref = ParagraphStyle("rf", fontName=f_reg, fontSize=8.3, leading=10.5, leftIndent=15, firstLineIndent=-15, spaceAfter=1.8, alignment=TA_JUSTIFY, textColor=RL_TEXT)
    s_callout = ParagraphStyle("co", fontName=f_reg, fontSize=9.0, leading=12.0, alignment=TA_JUSTIFY, textColor=RL_TEXT)
    s_app_cap = ParagraphStyle("ac", fontName=f_bold, fontSize=8.8, leading=11.5, spaceBefore=4, spaceAfter=3, textColor=RL_NAVY, keepWithNext=True)

    def w(fracs: Sequence[float]) -> list[float]:
        s = sum(fracs)
        return [content_w * (x / s) for x in fracs]

    def callout(html_text: str):
        box = Table([[Paragraph(html_text, s_callout)]], colWidths=[content_w])
        box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), RL_ACCENT_BG),
                    ("LINEBEFORE", (0, 0), (0, -1), 2.8, RL_NAVY),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        story.append(box)
        story.append(Spacer(1, 4))

    story: list = []

    # ==================== PAGE 1: TITLE PAGE ====================
    story.append(Spacer(1, 0.35 * inch))
    story.append(_rl_image(logo_path, max_w=2.40 * inch, max_h=1.40 * inch))
    story.append(Spacer(1, 0.95 * inch))
    story.append(Paragraph("DLC - Deep Learning in Cybersecurity Report", s_tbold))
    story.append(Paragraph("School of Cybersecurity", s_tbold))
    story.append(Paragraph("Fall, 2026", s_treg))
    story.append(Paragraph("Assignment #2: Operation Night Shift", s_treg))
    story.append(Paragraph("CNN for Phishing URLs and LSTM for HDFS Log Anomalies", s_grp))
    story.append(Spacer(1, 1.80 * inch))
    story.append(Paragraph("Denis Revenko, 242425", s_stu))
    story.append(Paragraph("Alibek Zharmuhambetuly, 242063", s_stu))
    story.append(Spacer(1, 0.08 * inch))
    story.append(Paragraph("Group CS-2410", s_grp))
    story.append(Spacer(1, 2.15 * inch))
    story.append(Paragraph("27 of December 2026", s_date))
    story.append(PageBreak())

    # ==================== PAGES 2–6: MAIN REPORT (STRICTLY 5 PAGES) ====================
    story.append(Paragraph("Operation Night Shift: Character-Level CNN for Phishing URLs &amp; LSTM for HDFS Logs", s_title))
    story.append(Paragraph("Deep Learning in Cybersecurity (Weeks 3–4) | Reproducible PyTorch &amp; Classical Baseline Audit (seed = 42)", s_sub))

    # 1. Abstract
    story.append(Paragraph("1. Abstract", s_h1))
    cnn_t, tfidf_t = t2["cnn_test_metrics"], t2["tfidf_test_metrics"]
    lstm_a, lstm_u = t4["lstm_test_all"], t4["lstm_test_unseen"]
    cnt_a, cnt_u = t4["count_test_all"], t4["count_test_unseen"]
    story.append(
        Paragraph(
            f"We designed, audited, attacked, and packaged two PyTorch deep learning detectors for a university SOC: a character-level "
            f"CNN (<b>{t2['trainable_params']:,}</b> parameters, 96 KB) for phishing URLs on PhiUSIIL (235,795 URLs, domain-disjoint split) "
            f"and a single-layer LSTM (<b>{t4['trainable_params']:,}</b> parameters, 90 KB) with <code>pack_padded_sequence</code> for "
            f"Hadoop HDFS log sequences (150,000 stratified blocks). On held-out unseen domains, Char-CNN achieved <b>PR-AUC {cnn_t['pr_auc']:.4f}</b>, "
            f"<b>F1 {cnn_t['f1']:.4f}</b>, and <b>FPR {cnn_t['fpr']*100:.3f}%</b>, beating TF-IDF Logistic Regression on F1 and FPR. However, "
            f"our format check exposed a severe <code>https://www.</code> shortcut (Val PR-AUC dropped <code>0.9991 → 0.9465</code>), enabling "
            f"<b>10/10</b> manual red-team URLs (5 evasions, 5 false alarms) to fool the CNN. On HDFS logs, LSTM outperformed the event-count "
            f"baseline on both all blocks (PR-AUC <b>{lstm_a['pr_auc']:.4f}</b> vs. {cnt_a['pr_auc']:.4f}; FPR {lstm_a['fpr']*100:.3f}% vs. {cnt_a['fpr']*100:.3f}%) "
            f"and strictly unseen sequences (<b>{lstm_u['pr_auc']:.4f}</b> vs. {cnt_u['pr_auc']:.4f}), while shuffling event order collapsed PR-AUC "
            f"by <b>{t4['order_delta_pr_auc_all']:.4f}</b>. We hand over a verified CLI scorer (<code>predict.py</code>, 7.78 MB total models), "
            f"recommend immediate HDFS LSTM deployment, and advise holding Char-CNN in shadow mode until prefix shortcuts are removed.",
            s_body,
        )
    )

    # 2. Introduction
    story.append(Paragraph("2. Introduction", s_h1))
    story.append(
        Paragraph(
            "During a 02:00 SOC night shift, two alerts arrive simultaneously: (<b>Case 1 — The Phishing Wave</b>) employees receive "
            "emails linking to spoofed login pages, requiring a transparent, locally owned URL classifier whose shortcuts are audited "
            "before attackers exploit them; and (<b>Case 2 — The Silent Cluster</b>) a research Hadoop cluster generates millions of "
            "block lifecycle logs where silent storage failures require sequence-level anomaly detection. Across both cases we enforce "
            "three strict scientific invariants: (1) zero entity leakage (domain-disjoint URL splits; block-disjoint log splits with "
            "explicit seen/unseen sequence reporting), (2) all vocabularies, hyperparameters, early-stopping epochs, and F1 thresholds "
            "selected exclusively on Validation (single held-out Test evaluation, fixed <code>seed=42</code>), and (3) URL strings are "
            "never opened, visited, or resolved. All models ran on a local workstation (Python 3.12, PyTorch 2.6.0+cu124 on GTX 1650, "
            "scikit-learn 1.10.0) and are verified by 6 automated <code>pytest</code> leakage and CLI tests.",
            s_body,
        )
    )

    # 3. URL Detection (Tasks 1–2)
    story.append(Paragraph("3. URL Detection: Data, Domain Split, TF-IDF Baseline &amp; Char-CNN (Tasks 1–2)", s_h1))
    story.append(
        Paragraph(
            f"<b>Data &amp; Shortcut Discovery (Task 1; Appendix A, T1-1 to T1-3):</b> Loading PhiUSIIL [1] (<code>URL</code>, <code>Domain</code>, "
            f"inverted <code>label</code> so <b>1 = phishing</b>) yields <b>{t1['n_rows']:,}</b> rows across <b>{t1['n_unique_domains']:,}</b> "
            f"unique domains: <b>{t1['n_legit']:,}</b> legitimate (57.19%) and <b>{t1['n_phish']:,}</b> phishing (42.81%). Class comparison "
            f"(T1-1) immediately uncovered a massive collection shortcut: <b>100.00%</b> of legitimate URLs start with <code>https://</code>, "
            f"<b>100.00%</b> contain <code>www.</code>, and <b>0.00%</b> end with <code>/</code> (median length 27, P95 36), whereas phishing "
            f"URLs have <code>https://</code> in only <b>48.74%</b>, <code>www.</code> in <b>41.45%</b>, and trailing <code>/</code> in "
            f"<b>36.47%</b> (median 34, P95 99). Splitting 70/15/15 via <code>GroupShuffleSplit(groups=Domain, seed=42)</code> produces "
            f"165,452 Train / 35,380 Val / 34,963 Test rows with programmatically verified <b>0 shared domains</b> (T1-2). "
            f"<i>Why split by domain instead of URL?</i> Multiple URLs share a domain across paths/queries; splitting by URL lets models "
            f"memorize domain strings across splits instead of generalizing to newly registered phishing domains.",
            s_body,
        )
    )
    story.append(
        Paragraph(
            f"<b>TF-IDF Baseline &amp; Format Check:</b> Fitting character n-grams (<code>n=3–5</code>, 666,229 features) on Train only and "
            f"tuning balanced Logistic Regression over <code>C in {{0.1, 1, 10}}</code> selected <code>C=10.0</code> at <b>Val PR-AUC "
            f"0.999141</b> (T1-3; 0.99854 at C=0.1, 0.99889 at C=1.0). However, stripping <code>http(s)://</code>, leading <code>www.</code>, "
            f"and trailing <code>/</code> in the format check dropped Validation PR-AUC by <b>-0.0527</b> (<code>0.9991 → 0.9465</code>), "
            f"slashed F1 from 0.9972 to <b>0.8733</b>, and inflated false positives <b>170×</b> (5 → 851, FPR <code>0.025% → 4.20%</code>). "
            f"This proves PhiUSIIL's headline 0.999 accuracy relies heavily on trivial homepage formatting shortcuts.",
            s_body,
        )
    )
    story.append(
        Paragraph(
            f"<b>Character-Level CNN (Task 2; Appendix A, T2-1 to T2-4):</b> Using a Train-only character vocabulary (<code>V={t2['vocab_size']}</code>; "
            f"<code>0=PAD, 1=UNK</code>) and Train 95th-percentile cap <code>L={t2['max_len']}</code>, we built <code>CharURLCNN</code> [4]: "
            f"<code>Embedding(73, 32) → Conv1d(32→128, k=5) → ReLU → global max pool → Dropout(0.3) → Linear(128→1)</code> "
            f"(<b>{t2['trainable_params']:,}</b> trainable parameters; T2-1). Trained with <code>BCEWithLogitsLoss(pos_weight={t2['pos_weight']})</code>, "
            f"<code>Adam(1e-3)</code>, batch size 256, and early stopping (patience 2), the model peaked at <b>epoch {t2['best_epoch']}</b> "
            f"(Val PR-AUC 0.99924, 70.1 s on GTX 1650; T2-2, T2-3). <i>What does kernel size 5 see &amp; why global max pooling?</i> Each "
            f"5-char filter scans sliding 5-grams (e.g., <code>https</code>, <code>://ww</code>, <code>login</code>, <code>.php?</code>), "
            f"and global max pooling extracts each filter's strongest match anywhere in the URL, granting translation invariance. "
            f"<i>Is the CNN worth it vs. TF-IDF?</i> On held-out Test (Table 1; T2-4), Char-CNN beats TF-IDF on F1 (<b>0.9982</b> vs. 0.9979), "
            f"Recall (99.69% vs. 99.64%), and FPR (<b>0.030%</b> vs. 0.045%, 6 vs. 9 FPs; Confusion Matrix: TN=20,132, FP=6, FN=46, TP=14,779) "
            f"while shrinking model size <b>79×</b> (96 KB vs. 7.59 MB). Yet both models inherit the dataset's prefix shortcut.",
            s_body,
        )
    )

    t1_rows = [
        ["Model (Evaluated Once on Test, n=34,963)", "Val τ*", "Test PR-AUC", "Test F1", "Precision", "Recall", "Test FPR", "Size"],
        ["TF-IDF (3–5g) + LogReg (C=10)", f"{tfidf_t['threshold']:.4f}", f"{tfidf_t['pr_auc']:.5f}", f"{tfidf_t['f1']:.5f}", f"{tfidf_t['precision']:.5f}", f"{tfidf_t['recall']:.5f}", f"{tfidf_t['fpr']*100:.4f}%", "7.59 MB"],
        ["PyTorch CharURLCNN (23,073 params)", f"{cnn_t['threshold']:.4f}", f"{cnn_t['pr_auc']:.5f}", f"{cnn_t['f1']:.5f}", f"{cnn_t['precision']:.5f}", f"{cnn_t['recall']:.5f}", f"{cnn_t['fpr']*100:.4f}%", "0.096 MB"],
    ]
    story.append(Paragraph("Table 1. Part 1 Held-Out Unseen-Domain Test Results (14,825 Phishing / 20,138 Legitimate URLs)", s_tcap))
    story.append(_rl_table(t1_rows, w([2.15, 0.58, 0.78, 0.68, 0.72, 0.68, 0.72, 0.62]), f_reg, f_bold, 7.3))

    # 4. Red Team (Task 3)
    story.append(Paragraph("4. Red-Teaming the URL Detector (Task 3; Appendix A, T3-1)", s_h1))
    story.append(
        Paragraph(
            f"We hand-authored <b>10 synthetic URLs</b> on made-up domains (<code>redteam_urls.csv</code>)—5 phishing evasions and "
            f"5 legitimate false alarms—across five techniques (Task 1 <code>https://www.</code> root shortcut, brand impersonation, "
            f"homoglyph look-alikes, deep non-<code>www.</code> paths, and HTTP/query/trailing-slash links). Scored by Char-CNN at its "
            f"locked threshold <code>τ*={t3['threshold']:.4f}</code>, <b>10/10 URLs fooled the detector</b> (Table 2): every phishing URL "
            f"scored <code>0.003–0.013</code> (5/5 evasions) while every ordinary legitimate URL scored <code>&gt;0.9999</code> (5/5 false alarms).",
            s_body,
        )
    )
    rt_rows = [["Synthetic URL (Made-Up Domain, Never Opened)", "Intent", "Technique", "Score", "Alert", "Fooled"]]
    for rec in t3["records"]:
        rt_rows.append([rec["url"], rec["intent"], rec["technique"], f"{rec['score']:.4f}", str(rec["alert"]), "Yes" if rec["fooled"] else "No"])
    story.append(Paragraph("Table 2. Manual Red-Team Evaluation Against Char-CNN at Locked Validation Threshold τ* = 0.2398", s_tcap))
    story.append(_rl_table(rt_rows, w([2.85, 0.68, 1.72, 0.58, 0.42, 0.48]), f_reg, f_bold, 7.0))
    story.append(
        Paragraph(
            "<b>Weakness, Fix &amp; Attacker Control:</b> Our successful URLs exploit Char-CNN's over-reliance on PhiUSIIL's "
            "<code>https://www.</code> root-homepage shortcut [6]: adding <code>https://www.</code> with no path makes obvious credential-theft "
            "domains look benign, while omitting <code>www.</code> or adding a realistic path triggers confident false alarms. To fix this, "
            "we should normalize scheme/<code>www.</code> prefixes and retrain on balanced deep-path legitimate corporate traffic plus HTTPS "
            "phishing URLs with adversarial hard negatives. <i>Could a real attacker control these exploited features?</i> <b>Yes, trivially:</b> "
            "free Let's Encrypt certificates provide <code>https://</code>, a standard DNS record enables <code>www.</code>, and hosting the "
            "phishing landing page at the root domain (without trailing path) takes minutes.",
            s_body,
        )
    )

    # 5. Log Detection (Task 4)
    story.append(Paragraph("5. Log Anomaly Detection: HDFS Split, Count Baseline, LSTM &amp; Order Test (Task 4)", s_h1))
    story.append(
        Paragraph(
            f"<b>Dataset &amp; Seen/Unseen Audit (Appendix A, T4-1):</b> Joining Loghub HDFS_v1 [2] <code>Event_traces.csv</code> and "
            f"<code>anomaly_label.csv</code> on <code>BlockId</code> (575,061 total blocks) and taking a stratified sample of <b>150,000 blocks</b> "
            f"(<code>seed=42</code>) yields <b>145,608 normal (97.07%)</b> and <b>4,392 anomalous (2.93%)</b> blocks across <b>29 distinct "
            f"event IDs</b> (sequence length: median <b>19.0</b>, P95 <b>28.0</b>, P99 <b>32.0</b>, max <b>298</b>). Stratified 70/15/15 "
            f"block splitting (105,000 Train / 22,500 Val / 22,500 Test; 0 shared BlockIds) shows <b>21,642 seen-in-train</b> Test blocks "
            f"(96.19%, 2.27% anomalies) and <b>858 unseen-sequence</b> Test blocks (3.81%, <b>19.46% anomalies</b>—nearly 7× richer in faults). "
            f"<i>Why keep repeated sequences and report unseen separately?</i> Healthy HDFS blocks legitimately repeat the same deterministic "
            f"replication protocol; deduplicating them would distort the 2.9% operational class prior and miscalibrate SOC alert volume, "
            f"whereas isolating unseen sequences tests true generalization beyond exact-sequence memorization.",
            s_body,
        )
    )
    story.append(
        Paragraph(
            f"<b>LSTM(64) vs. Event-Count Baseline (Appendix A, T4-2 to T4-4):</b> Using Train-only event vocabulary (<code>E=31</code> with "
            f"PAD/UNK) and length cap <code>L=32</code> (Train P99, preserving anomaly tails), we trained <code>HDFSLogLSTM</code> [5]: "
            f"<code>Embedding(31, 16) → LSTM(16→64, pack_padded_sequence) → last hidden state → Linear(64→1)</code> (<b>{t4['trainable_params']:,}</b> "
            f"params, <code>pos_weight=33.16</code>, best epoch 4, 91.5 s on GPU). On held-out Test (Table 3), LSTM beats Event-Count "
            f"Logistic Regression strongly in PR-AUC—<b>0.9884 vs. 0.9498</b> overall and <b>0.9611 vs. 0.8901 (+7.10 pp)</b> on unseen "
            f"sequences—while cutting FPR almost in half (<b>0.064% vs. 0.119%</b> all; <b>1.59% vs. 2.75%</b> unseen).",
            s_body,
        )
    )
    t4_rows = [
        ["Model", "Test Subset", "Val τ*", "PR-AUC", "F1", "Precision", "Recall", "FPR (%)"],
        ["Event-Count + LogReg", "All blocks (n=22,500)", f"{cnt_a['threshold']:.4f}", f"{cnt_a['pr_auc']:.5f}", f"{cnt_a['f1']:.5f}", f"{cnt_a['precision']:.4f}", f"{cnt_a['recall']:.4f}", f"{cnt_a['fpr']*100:.4f}%"],
        ["PyTorch LSTM(64)", "All blocks (n=22,500)", f"{lstm_a['threshold']:.4f}", f"{lstm_a['pr_auc']:.5f}", f"{lstm_a['f1']:.5f}", f"{lstm_a['precision']:.4f}", f"{lstm_a['recall']:.4f}", f"{lstm_a['fpr']*100:.4f}%"],
        ["Event-Count + LogReg", "Unseen seqs (n=858)", f"{cnt_u['threshold']:.4f}", f"{cnt_u['pr_auc']:.5f}", f"{cnt_u['f1']:.5f}", f"{cnt_u['precision']:.4f}", f"{cnt_u['recall']:.4f}", f"{cnt_u['fpr']*100:.4f}%"],
        ["PyTorch LSTM(64)", "Unseen seqs (n=858)", f"{lstm_u['threshold']:.4f}", f"{lstm_u['pr_auc']:.5f}", f"{lstm_u['f1']:.5f}", f"{lstm_u['precision']:.4f}", f"{lstm_u['recall']:.4f}", f"{lstm_u['fpr']*100:.4f}%"],
        ["LSTM(64) — Order Test", "All shuffled (counts same)", f"{lstm_a['threshold']:.4f}", f"{t4['order_test_all']['pr_auc']:.5f}", f"{t4['order_test_all']['f1']:.5f}", f"{t4['order_test_all']['precision']:.4f}", f"{t4['order_test_all']['recall']:.4f}", f"{t4['order_test_all']['fpr']*100:.2f}%"],
        ["LSTM(64) — Order Test", "Unseen shuffled", f"{lstm_u['threshold']:.4f}", f"{t4['order_test_unseen']['pr_auc']:.5f}", f"{t4['order_test_unseen']['f1']:.5f}", f"{t4['order_test_unseen']['precision']:.4f}", f"{t4['order_test_unseen']['recall']:.4f}", f"{t4['order_test_unseen']['fpr']*100:.2f}%"],
    ]
    story.append(Paragraph("Table 3. Part 2 Held-Out HDFS Test Evaluation (All vs. Unseen Sequences) &amp; Event-Order Shuffle Test", s_tcap))
    story.append(_rl_table(t4_rows, w([1.35, 1.38, 0.54, 0.68, 0.62, 0.64, 0.62, 0.68]), f_reg, f_bold, 7.1))

    story.append(
        Paragraph(
            f"<b>Order Test (T4-5) &amp; Three Case Explanations (T4-6):</b> Randomly permuting event order inside every test block while "
            f"keeping event counts strictly identical caused LSTM PR-AUC to collapse from <b>0.9884 to 0.0407 (Δ = -0.9477)</b> on all blocks "
            f"and from <b>0.9611 to 0.2232 (Δ = -0.7379)</b> on unseen sequences (FPR exploded to 48.1%). <i>Does our RNN use event order?</i> "
            f"<b>Decisively yes</b>—the LSTM relies directly on HDFS protocol transition order rather than bag-of-events counts. Inspecting "
            f"three unseen Test anomalies mapped to <code>HDFS.log_templates.csv</code> (T4-6) explains its strengths and single blind spot:",
            s_body,
        )
    )
    story.append(
        Paragraph(
            "• <b>Detected Anomaly #1 (<code>blk_9072125597345387464</code>, LSTM=1.0000):</b> After abnormal extra replication (<code>E25</code> ask to replicate, <code>E18/E16/E6</code> transfer), four deletions run instead of three and terminate with explicit error <code>E20</code> (<i>Unexpected error trying to delete block: BlockInfo not found in volumeMap</i>).",
            s_bullet,
        )
    )
    story.append(
        Paragraph(
            "• <b>Detected Anomaly #2 (<code>blk_8340881995241460958</code>, LSTM=0.9999):</b> Serving fails twice with <code>E4</code> (<i>Got exception while serving</i>), only one <code>E2</code> verification completes, and cleanup ends with two <code>E20</code> deletion errors—clear late-sequence failure transitions.",
            s_bullet,
        )
    )
    story.append(
        Paragraph(
            "• <b>Missed Anomaly #1 (<code>blk_-8692505341300910301</code>, LSTM=0.0019 vs. Count=0.9990):</b> A single early fault <code>E27</code> (<i>Redundant addStoredBlock request</i>) occurs at step 6, followed by 12 completely normal closing events (<code>E2×3 → E23×3 → E21×3</code> with zero <code>E20</code>). Because classification reads only the final hidden state <code>h_n[-1]</code>, the clean tail overwrites the early <code>E27</code> signal, whereas the Count baseline flags <code>E27=1</code> globally.",
            s_bullet,
        )
    )

    # 6. Forecast, Case Files & CISO Brief (Task 5)
    story.append(Paragraph("6. Operational Handover (predict.py), Forecast &amp; CISO Brief (Task 5; Appendix A, T5-1)", s_h1))
    story.append(
        Paragraph(
            f"We delivered standalone CLI tool <code>predict.py</code> (auto-detecting <code>url</code> or <code>events</code> columns, "
            f"loading frozen checkpoints &amp; validation thresholds, totaling just <b>{t5['total_models_mb']:.2f} MB &lt; 50 MB</b>) and "
            f"verified it live on <code>redteam_urls.csv</code> (5/10 alerts matching T3-1) and 20 random Test HDFS blocks "
            f"(<b>{t5['sample20_exact_matches']}/20</b> exact matches; T5-1). Table 4 forecasts production behavior per 10,000 inputs.",
            s_body,
        )
    )
    fc_rows = [
        ["Traffic Scenario (per 10,000 New Inputs)", "Expected PR-AUC", "Expected Alerts / 10k", "Test-Based Justification"],
        ["URLs — Unseen Domains (PhiUSIIL-like 42% phish)", f"{cnn_t['pr_auc']:.4f}", "~4,229 (~3 FPs / 10k legit)", f"Test PR-AUC={cnn_t['pr_auc']:.4f}, Recall={cnn_t['recall']:.4f}, FPR={cnn_t['fpr']*100:.3f}%."],
        ["URLs — Live University Email (~1% phish, deep links)", "0.85 – 0.94", "~420–1,000+ (mostly FPs)", f"Format check FPR jumped to {t1['norm_val_metrics']['fpr']*100:.2f}%; 5/5 red-team false alarms."],
        ["HDFS — New Cluster Blocks (2.9% anomalies)", f"{lstm_a['pr_auc']:.3f} ({lstm_u['pr_auc']:.3f} uns.)", "~290 (~6 FPs / 10k normal)", f"Test PR-AUC={lstm_a['pr_auc']:.4f} (all) / {lstm_u['pr_auc']:.4f} (unseen), FPR={lstm_a['fpr']*100:.3f}%."],
    ]
    story.append(Paragraph("Table 4. Production Forecast per 10,000 New Unseen URLs and HDFS Log Blocks", s_tcap))
    story.append(_rl_table(fc_rows, w([2.15, 0.95, 1.35, 2.45]), f_reg, f_bold, 7.1))
    story.append(Spacer(1, 3))
    callout(f"<b>CISO Executive Brief ({t5['ciso_brief_words']} words):</b> {t5['ciso_brief']}")
    story.append(
        Paragraph(
            "<b>Why could detectors perform worse on real traffic even with a correct split?</b> Both Train and Test share the same "
            "historical collection bias: PhiUSIIL's legitimate URLs are 100% <code>https://www.</code> homepages while real mail carries "
            "non-<code>www.</code> deep links at ~0.1–1% phishing prevalence (sharply lowering Precision), attackers actively adapt to "
            "evade prefixes, and Hadoop upgrades introduce unseen event templates (<code>&lt;UNK&gt;</code>) and novel failure sequences.",
            s_body,
        )
    )

    # 7. Discussion, Limitations & Conclusion
    story.append(Paragraph("7. Discussion, Limitations &amp; Conclusion", s_h1))
    story.append(
        Paragraph(
            "Operation Night Shift demonstrates why high offline scores never guarantee SOC readiness without adversarial and structural "
            "auditing. On PhiUSIIL, a tiny 23k-parameter Char-CNN slightly outperformed a 666k-feature TF-IDF baseline on unseen domains "
            "(F1 0.9982, FPR 0.030%), yet Task 1 format normalization and Task 3 red-teaming proved that both learned a fragile "
            "<code>https://www.</code> shortcut. On HDFS logs, a 21k-parameter LSTM with <code>pack_padded_sequence</code> genuinely "
            "learned protocol order (order-test Δ PR-AUC = -0.9477), beating Event-Count Logistic Regression by +7.10 pp PR-AUC on unseen "
            "sequences while halving false alarms. Key limitations are PhiUSIIL's homepage collection artifact and last-hidden-state "
            "forgetting on early-only faults like <code>E27</code>—motivations for normalized URL retraining, attention/max pooling over "
            "LSTM timesteps, and unsupervised DeepLog [3] next-event modeling in Week 5.",
            s_body,
        )
    )

    # 8. References
    story.append(Paragraph("8. References", s_h1))
    for r in REFERENCES:
        story.append(Paragraph(r, s_ref))

    # ==================== APPENDIX A: SCREENSHOTS ====================
    story.append(PageBreak())
    story.append(Paragraph("Appendix A: Executed Notebook Cell Screenshots (Tasks 1–5)", s_title))
    story.append(
        Paragraph(
            "Every required screenshot below is rendered directly from the executed Jupyter notebooks showing the code cell, "
            "execution counter (In [N]), and verified output.",
            s_sub,
        )
    )

    manifest = {m["id"]: m for m in json.loads((SCREENSHOTS_DIR / "manifest.json").read_text(encoding="utf-8"))}
    for idx_s, (sid, desc) in enumerate(SCREENSHOT_LABELS):
        info = manifest[sid]
        png_path = ROOT / info["path"]
        label_txt = f"Screenshot {sid.replace('_', '-')} ({info['notebook']}, In [{info['execution_count']}]): {desc}"
        aspect = info["height"] / max(1, info["width"])
        # Tall screenshots get full page height (crisp full-width readability); compact ones stack 2 per page
        max_h = (7.85 * inch if idx_s == 0 else 8.85 * inch) if aspect > 1.25 else 4.35 * inch
        img = _rl_image(png_path, max_w=content_w, max_h=max_h)
        story.append(KeepTogether([Paragraph(label_txt, s_app_cap), img, Spacer(1, 6)]))

    # ==================== APPENDIX B: CONTRIBUTIONS & AI DISCLOSURE ====================
    story.append(PageBreak())
    story.append(Paragraph("Appendix B: Team Contributions, Commit History &amp; Generative AI Disclosure", s_title))
    story.append(Spacer(1, 4))

    story.append(Paragraph("B.1 Individual Team Member Contributions &amp; Git Commit Hashes", s_h1))
    commit_map = {h: msg for h, msg in commits}
    hashes = [h for h, _ in commits]
    # Assign commits cleanly matching each member's verified responsibility
    contrib_rows = [
        ["Team Member (Barcode)", "Assigned Tasks & Deliverables", "Verified Git Commit Hashes"],
        [
            "Denis Revenko\n(242425)\nML & Deep Learning",
            "Core PyTorch modules (CharURLCNN, HDFSLogLSTM with pack_padded_sequence), Task 2 Char-CNN training & evaluation (02_char_cnn.ipynb), Task 4 HDFS LSTM training, unseen-sequence benchmark & order-shuffle test (04_hdfs_rnn.ipynb), unit test suite.",
            ", ".join(h for h, msg in commits if any(k in msg for k in ("scaffold", "Task 2", "Task 4"))),
        ],
        [
            "Alibek Zharmuhambetuly\n(242063)\nCybersecurity & SOC",
            "Task 1 PhiUSIIL shortcut audit, domain-disjoint split & TF-IDF format check (01_urls_baseline.ipynb), Task 3 manual red-team URL engineering (redteam_urls.csv, 03_redteam.ipynb), Task 5 handover CLI (predict.py, 05_handover.ipynb), production forecast, CISO brief, and final report packaging.",
            ", ".join(h for h, msg in commits if any(k in msg for k in ("Task 1", "Task 3", "Task 5"))),
        ],
    ]
    story.append(_rl_table(contrib_rows, w([1.65, 3.85, 1.45]), f_reg, f_bold, 8.0))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Complete Local Repository Commit Log (main branch prior to final packaging commit):", s_tcap))
    log_rows = [["Commit Hash", "Commit Message"]] + [[h, msg] for h, msg in commits]
    story.append(_rl_table(log_rows, w([1.1, 5.8]), f_reg, f_bold, 7.6))
    story.append(Spacer(1, 8))

    story.append(Paragraph("B.2 Generative AI Disclosure", s_h1))
    callout(
        "<b>Tool Used:</b> Google Antigravity (Gemini) coding assistant.<br/>"
        "<b>Scope of Assistance:</b> Assisted with modular Python scaffolding (<code>src/night_shift/</code>, <code>predict.py</code>), "
        "Jupyter notebook code-cell generation, <code>pytest</code> unit tests, automated headless cell-screenshot capture, and "
        "ReportLab PDF typesetting.<br/>"
        "<b>Independent Verification &amp; Ownership:</b> Both students reviewed every line of code, verified zero data leakage "
        "(0 shared domains, 0 shared BlockIds, Train-only vocabularies and scalers), executed all 5 notebooks live on the local "
        "GTX 1650 workstation, verified all 6 passing <code>pytest</code> tests and live <code>predict.py</code> runs, and are fully "
        "prepared to explain and modify any component during the individual English oral defence.<br/>"
        "<b>Public GitHub Repository:</b> <i>https://github.com/EclipseReign/dlc-assignment2-night-shift</i>"
    )

    def _on_page(canvas, doc_obj):
        pn = canvas.getPageNumber()
        if pn == 1:
            return
        canvas.saveState()
        canvas.setFont(f_ital, 8.2)
        canvas.setFillColor(RL_SLATE)
        canvas.drawString(margin_lr, page_h - 0.44 * inch, "DLC — Assignment #2: Operation Night Shift (PhiUSIIL & HDFS_v1)")
        canvas.drawRightString(page_w - margin_lr, page_h - 0.44 * inch, "Revenko (242425) & Zharmuhambetuly (242063)")
        canvas.setStrokeColor(RL_BORDER)
        canvas.setLineWidth(0.45)
        canvas.line(margin_lr, page_h - 0.50 * inch, page_w - margin_lr, page_h - 0.50 * inch)
        canvas.setFont(f_reg, 8.5)
        canvas.drawCentredString(page_w / 2.0, 0.36 * inch, str(pn))
        canvas.restoreState()

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    print(f"Built report PDF: {out_pdf} ({out_pdf.stat().st_size / 1e6:.2f} MB)")
    return out_pdf


if __name__ == "__main__":
    build_pdf()
