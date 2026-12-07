from pathlib import Path
import json
from PIL import Image as PILImage, ImageDraw, ImageFont

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak,
    Image, Table, TableStyle, KeepTogether, Flowable, HRFlowable)

ROOT = Path(r"C:\Users\hacks\Documents\Codex\2026-11-26\how-x20")
BASE = ROOT / "outputs" / "objective3_height"
OUT = BASE / "Tree_Height_Estimation_Report.pdf"
TMP = ROOT / "work" / "height_report_figures"
TMP.mkdir(parents=True, exist_ok=True)

metrics = json.loads((BASE / "model_evaluation" / "metrics.json").read_text())
eda = json.loads((BASE / "eda" / "eda_summary.json").read_text())
bands = metrics["height_bands"]

NAVY = colors.HexColor("#173F5F")
TEAL = NAVY
PALE = colors.HexColor("#EEF1F3")
INK = colors.black
MUTED = colors.HexColor("#333333")
GOLD = NAVY

names = [b["height_band_m"] for b in bands]
maes = [b["mae_m"] for b in bands]
ns = [b["n"] for b in bands]
band_chart = TMP / "height_bands.png"
canvas = PILImage.new("RGB", (1500, 620), "white")
d = ImageDraw.Draw(canvas)
font_path = r"C:\Windows\Fonts\arial.ttf"
font_bold_path = r"C:\Windows\Fonts\arialbd.ttf"
font = ImageFont.truetype(font_path, 23)
small = ImageFont.truetype(font_path, 19)
titlefont = ImageFont.truetype(font_bold_path, 26)
d.text((72, 25), "Test error varies with tree height; tallest band has few examples", fill="#000000", font=titlefont)
left, right, top, bottom = 110, 1450, 100, 490
maxy = 7.0
for tick in range(0, 8):
    y = bottom - (bottom-top)*tick/maxy
    d.line((left,y,right,y), fill="#E0E7EB", width=2)
    d.text((45,y-13), str(tick), fill="#000000", font=small)
d.line((left,top,left,bottom), fill="#637381", width=2)
d.line((left,bottom,right,bottom), fill="#637381", width=2)
slot=(right-left)/len(names)
for i,(name,val,n) in enumerate(zip(names,maes,ns)):
    x0=left+i*slot+38; x1=left+(i+1)*slot-38
    y=bottom-(bottom-top)*val/maxy
    d.rectangle((x0,y,x1,bottom), fill="#23445E")
    label=f"{val:.2f} m"
    box=d.textbbox((0,0),label,font=font)
    d.text(((x0+x1-(box[2]-box[0]))/2,y-49),label,fill="#000000",font=font)
    count=f"n={n}"
    box=d.textbbox((0,0),count,font=small)
    d.text(((x0+x1-(box[2]-box[0]))/2,y-25),count,fill="#000000",font=small)
    box=d.textbbox((0,0),name,font=font)
    d.text(((x0+x1-(box[2]-box[0]))/2,bottom+15),name,fill="#000000",font=font)
d.text((520, 555), "LiDAR reference height band (m)", fill="#000000", font=font)
canvas.save(band_chart)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=21, leading=26, textColor=INK, alignment=TA_CENTER, spaceAfter=13))
styles.add(ParagraphStyle(name="CoverSub", parent=styles["Normal"], fontName="Times-Roman", fontSize=12, leading=17, textColor=INK, alignment=TA_CENTER, spaceAfter=7))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=14.5, leading=18, textColor=INK, spaceBefore=3, spaceAfter=8, keepWithNext=True))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=INK, spaceBefore=6, spaceAfter=3, keepWithNext=True))
styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontName="Times-Roman", fontSize=10, leading=13.5, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6))
styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontName="Times-BoldItalic", fontSize=8, leading=10, textColor=INK, alignment=TA_LEFT, spaceAfter=3))
styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontName="Times-Bold", fontSize=10, leading=13, textColor=INK, backColor=PALE, borderColor=colors.HexColor("#AEB8BE"), borderWidth=0, borderPadding=7, spaceBefore=4, spaceAfter=7))
styles.add(ParagraphStyle(name="Cell", parent=styles["BodyText"], fontName="Times-Roman", fontSize=8.5, leading=10.2, textColor=INK))
styles.add(ParagraphStyle(name="CellHead", parent=styles["BodyText"], fontName="Times-Bold", fontSize=8.5, leading=10.2, textColor=INK))
styles.add(ParagraphStyle(name="Ref", parent=styles["BodyText"], fontName="Times-Roman", fontSize=8.8, leading=11, textColor=INK, leftIndent=12, firstLineIndent=-12, spaceAfter=6))
styles.add(ParagraphStyle(name="Index", parent=styles["BodyText"], fontName="Times-Roman", fontSize=10, leading=18, textColor=INK, spaceAfter=2))

def P(text, style="Bodyx"):
    return Paragraph(text, styles[style])

def make_table(rows, widths, header=True, repeatRows=1):
    cooked=[]
    for ri,row in enumerate(rows):
        cooked.append([c if isinstance(c, Flowable) else P(str(c), "CellHead" if header and ri==0 else "Cell") for c in row])
    t=Table(cooked, colWidths=widths, repeatRows=repeatRows if header else 0, hAlign="LEFT")
    cmds=[("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#C8D3DA")),("ROWBACKGROUNDS",(0,1 if header else 0),(-1,-1),[colors.white,colors.HexColor("#F4F7F8")])]
    if header: cmds += [("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E4E9EC"))]
    t.setStyle(TableStyle(cmds)); return t

class Architecture(Flowable):
    def __init__(self, width=170*mm, height=44*mm):
        super().__init__(); self.width=width; self.height=height
    def draw(self):
        c=self.canv; gap=5*mm; n=5; bw=(self.width-gap*(n-1))/n; bh=24*mm; y=10*mm
        labels=[("RGB UAV tile", "3 channels"),("Crown box", "annotation bbox"),("Context crop", "1.35 x crown"),("Residual CNN", "128 x 128 input"),("Height", "CHM P99, m")]
        for i,(a,b) in enumerate(labels):
            x=i*(bw+gap)
            c.setFillColor(PALE); c.setStrokeColor(TEAL); c.roundRect(x,y,bw,bh,5,fill=1,stroke=1)
            c.setFillColor(NAVY); c.setFont("Helvetica-Bold",8.3); c.drawCentredString(x+bw/2,y+14*mm,a)
            c.setFillColor(MUTED); c.setFont("Helvetica",7); c.drawCentredString(x+bw/2,y+8*mm,b)
            if i<n-1:
                c.setStrokeColor(TEAL); c.setLineWidth(1.2); sx=x+bw+1*mm; ex=x+bw+gap-1*mm; cy=y+bh/2
                c.line(sx,cy,ex,cy); c.line(ex-2*mm,cy+1.5*mm,ex,cy); c.line(ex-2*mm,cy-1.5*mm,ex,cy)

def footer(canvas, doc):
    canvas.saveState(); w,h=A4
    if doc.page > 1:
        canvas.setFont("Times-Roman",9); canvas.setFillColor(INK)
        canvas.drawCentredString(w/2,10*mm,str(doc.page))
    canvas.restoreState()

doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=18*mm,leftMargin=18*mm,topMargin=19*mm,bottomMargin=21*mm,title="Objective 3: Tree Height Estimation",author="Minor Project")
story=[]
exec(compile((ROOT / "work" / "height_report_story.py").read_text(encoding="utf-8"), "height_report_story.py", "exec"), globals())
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
raise SystemExit

# Cover, following the attached report's centered title-page format
story += [Spacer(1,14*mm), P("PROJECT REPORT", "CoverSub"), Spacer(1,27*mm), P("Tree Height Estimation", "CoverTitle"), Spacer(1,28*mm), P("Submitted by", "CoverSub"), Spacer(1,5*mm)]
for author in ["Akshat Singh (BTECH/10239/24)", "Shiwansh Das (BTECH/10653/24)", "Kumar Anshuman (BTECH/10546/24)"]:
    story += [P(author, "CoverSub"), Spacer(1,9*mm)]
story += [PageBreak()]

# Contents and figure index retain the front matter used in the reference PDF.
story += [P("Contents", "H1x")]
for item in [
    "Abstract ............................................................................................................................. 4",
    "1 Introduction and Scope ..................................................................................................... 4",
    "2 System Architecture .......................................................................................................... 5",
    "3 Dataset Audit .................................................................................................................... 6",
    "4 Model Performance ........................................................................................................... 7",
    "5 Error Analysis and Experimental Results ........................................................................... 8",
    "6 Successful Outcomes ........................................................................................................ 9",
    "7 Data and Representation Limitations ................................................................................ 9",
    "8 Modelling and Evaluation Limitations ................................................................................ 9",
    "9 Proposed Data Improvement Methodology ..................................................................... 10",
    "10 Proposed Model Comparison ........................................................................................ 10",
    "11 Proposed Experimental Programme .............................................................................. 10",
    "Conclusion .......................................................................................................................... 11",
    "References .......................................................................................................................... 11",
]: story.append(P(item, "Index"))
story += [PageBreak(), P("List of Figures", "H1x")]
for item in [
    "Figure 1 Implemented RGB-to-height inference pipeline ...................................................... 5",
    "Figure 2 Quebec Trees exploratory data analysis .................................................................. 6",
    "Figure 3 Held-out test prediction and error evaluation .......................................................... 7",
    "Figure 4 Test error by LiDAR reference-height band ............................................................. 8",
]: story.append(P(item, "Index"))
story += [PageBreak()]

# Abstract and scope
story += [P("Abstract", "H1x"), P("This work implements an end-to-end prototype for estimating an individual tree's height from an overhead RGB image. The model takes a crown-centered image crop and predicts the annotation field <b>chm_p99_b10</b>, a LiDAR-derived 99th-percentile canopy height in meters. A compact residual convolutional neural network was trained and selected using validation MAE, then evaluated on the complete held-out test split."), P("Across 5,525 test trees, the model achieved <b>2.13 m MAE</b>, <b>2.70 m RMSE</b>, and <b>R-squared = 0.642</b>. This improves substantially over a training-mean baseline (5.02 m MAE), showing that the RGB crops contain useful height signal. Error is not uniform: the model tends to overestimate short trees and underestimate the sparsely represented tallest trees. These results establish a working prototype, while site transfer, image quality and tall-tree performance remain open research issues."), P("1. Introduction and Scope", "H1x"), P("The objective is to estimate tree height from aerial imagery. Height is a continuous quantity, so this is a regression task rather than a species classification task. LiDAR provides the reference measurement used during training and evaluation; at prediction time the prototype needs RGB imagery and a bounding box for the target crown."), P("Problem statement", "H2x"), P("Given an RGB UAV tile and the pixel bounding box of one tree crown, predict that tree's LiDAR CHM P99 height in meters. In a larger system, the tree detector from Objective 1 can supply the bounding box."), P("Project boundary", "H2x"), P("The current model estimates one tree at a time. It does not detect every tree in a scene, generate a canopy-height raster, measure trunk height, or infer field-measured total height. Its target is the dataset's LiDAR CHM P99 annotation. Results apply most directly to the Quebec Trees imagery and acquisition conditions used here."), PageBreak()]

# system and data
story += [P("2. System Architecture", "H1x"), Architecture(), P("Figure 1. Implemented RGB-to-height inference pipeline. The same crop convention is used for training and prediction.", "Smallx"), P("The RGB bands are read from each 512 x 512 GeoTIFF tile. The COCO annotation bounding box is expanded to include modest surrounding context, cropped and resized to 128 x 128 pixels. Pixel values are normalized before passing through a residual CNN with a single scalar output. Training uses horizontal and vertical flips and right-angle rotations. Model selection uses validation MAE; the saved checkpoint is then measured on the held-out test set."), P("Training and evaluation protocol", "H2x"), make_table([["Stage","Implementation"],["Input preparation","Read RGB bands; use crown box plus context; resize to 128 x 128; normalize"],["Target","chm_p99_b10 from the LiDAR canopy height model, in meters"],["Model","Custom compact residual CNN with scalar regression head"],["Training","Smooth L1 loss; augment with flips and 90-degree rotations; CPU execution"],["Selection","Checkpoint selected using validation MAE"],["Evaluation","MAE, RMSE, R-squared, signed error, threshold accuracy, height-band errors"]],[35*mm,133*mm]), Spacer(1,7), P("Checkpoint history", "H2x"), P("The model began from the earlier subset run and was continued on the full official training split. The saved full-split evaluation records checkpoint epoch 6, after validation-based selection. This history is reported plainly so the work is not mistaken for six epochs of training from scratch on the full dataset."), PageBreak()]

story += [P("3. Dataset Audit", "H1x"), P("The experiment uses the Quebec Trees portion of the BIRCH-Trees benchmark. The RGB tile and COCO annotation manifest provide the image path, crown box, tree category and precomputed LiDAR height target. The training workflow reads only these RGB tiles and annotations; it does not use the DSM as an inference input."), Image(str(BASE/"eda"/"quebec_trees_eda.png"), width=174*mm, height=116*mm), P("Figure 2. Exploratory analysis of height labels, split distributions, tree categories and an annotated RGB crown. Source: project EDA outputs.","Smallx"), make_table([["Split","Trees","Mean height","Median height","Site coverage"],["Train","13,659","15.32 m","15.83 m","Zones 1 and 2"],["Validation","3,749","13.89 m","14.11 m","Zone 1"],["Test","5,525","11.52 m","10.94 m","Zones 1 and 3"]],[22*mm,25*mm,31*mm,31*mm,59*mm]), Spacer(1,6), P("The audit found no missing height labels and no missing RGB tiles among the collected examples. The split distributions differ: test trees are shorter on average than training trees, and the test set includes Zone 3. This matters because a model can face both a shifted height distribution and different site conditions at evaluation time. The test is not fully site-disjoint: it includes Zone 1 as well as Zone 3."), PageBreak()]

# performance
story += [P("4. Model Performance", "H1x"), P("The primary result is calculated over the complete 5,525-tree official test split, using the saved model checkpoint and per-tree predictions."), make_table([["Metric","Height model","Training-mean baseline","Interpretation"],["MAE","2.13 m","5.02 m","Average absolute error"],["RMSE","2.70 m","5.90 m","Penalizes large errors more"],["R-squared","0.642","-0.710","Explained variation vs mean baseline"],["Mean signed error","+0.84 m","+3.80 m","Positive means overprediction"],["Within 1 m","29.4%","10.2%","Share of predictions within tolerance"],["Within 2 m","55.5%","20.4%","Share of predictions within tolerance"],["Within 3 m","74.0%","30.8%","Share of predictions within tolerance"],["90th percentile abs. error","4.40 m","9.29 m","90% have error no larger than this"]],[36*mm,29*mm,37*mm,66*mm]), Spacer(1,9), P("The MAE is about 57% lower than the mean baseline on this test set. The correlation between predicted and reference heights is 0.823. The overall mean signed error is +0.84 m, indicating a modest average overprediction, even though the error direction changes across height ranges."), Image(str(BASE/"model_evaluation"/"model_test_evaluation.png"), width=174*mm, height=118*mm), P("Figure 3. Prediction agreement, residual distribution, errors by height and baseline comparison on the held-out test set. Source: saved model evaluation.","Smallx"), PageBreak()]

story += [P("5. Error Analysis and Experimental Results", "H1x"), P("The model tracks the general relationship between RGB appearance and LiDAR height, but the prediction range is compressed: low trees are often predicted too tall, while the tallest trees are often predicted too short. This is consistent with the positive overall bias and the height-band results below."), Image(str(band_chart), width=165*mm, height=68*mm), P("Figure 4. MAE for the test set by reference-height band. Counts above each bar show the available examples.","Smallx"), make_table([["Reference band","n","MAE","Mean signed error","Reading"],["0-5 m","316","2.92 m","+2.87 m","Short trees overpredicted"],["5-10 m","1,997","2.26 m","+1.86 m","Common short-to-mid range"],["10-15 m","1,971","1.88 m","+0.80 m","Best supported band"],["15-20 m","1,012","1.84 m","-0.80 m","Small underprediction"],["20-25 m","221","3.36 m","-3.24 m","Large-tree underprediction"],["25-30 m","8","5.55 m","-5.55 m","Too few cases for a stable estimate"]],[34*mm,15*mm,25*mm,35*mm,59*mm]), Spacer(1,7), P("The strongest performance is in the well represented 10-20 m range. The 25-30 m band has only eight test trees, so its error is a warning signal rather than a reliable population estimate. More balanced examples of tall trees and site-aware validation are needed before making claims about performance at the extremes."), PageBreak()]

# outcomes limits
story += [P("6. Successful Outcomes", "H1x"), P("The completed work provides a functioning research pipeline and a reproducible demonstration base."), make_table([["Outcome","Evidence"],["Objective implemented","RGB crown crops produce a continuous height estimate in meters"],["Full official split evaluation","13,659 train; 3,749 validation; 5,525 test trees"],["Useful predictive signal","2.13 m test MAE versus 5.02 m training-mean baseline"],["Per-tree error analysis","Saved predictions, metrics and plots for the held-out set"],["Demonstration workflow","Streamlit demo packages the checkpoint, evaluation chart, metrics and prediction interface"]],[45*mm,123*mm]), Spacer(1,10), P("7. Data and Representation Limitations", "H1x"), P("RGB is a two-dimensional view of a three-dimensional structure. Tree height is therefore inferred indirectly from crown shape, texture, shadow, species, site and acquisition cues. These cues can be weak or change between sites. LiDAR CHM P99 is a proxy reference label, not a field tape measurement; any CHM or crown-boundary error can affect the target."), P("The training mean is 15.32 m and the test mean is 11.52 m. This shift can contribute to calibration and error changes. Test data combine a familiar Zone 1 with unseen Zone 3, so the overall score is neither a pure same-site score nor a wholly external-site score. The tallest test group is small. The dataset also contains 18 tree categories in training and 17 in test; this report focuses on height, but tree type can still influence the image-to-height relationship."), P("8. Modelling and Evaluation Limitations", "H1x"), P("This is a compact custom CNN baseline, not an exhaustive comparison of modern pretrained models. Training ran on CPU, and the full-split continuation used one recorded epoch after the subset initialization. The saved metrics provide a clear measured baseline, but more training schedules, repeated seeds and model families could improve stability and performance. The test has already been used for this project evaluation; it should not be reused repeatedly for model selection."), P("The current single-tree predictor requires a correct crown box. Ordinary ground-level or close-up photographs are outside the training domain. A prediction on such an image should not be presented as a validated height measurement."), PageBreak()]

# future and conclusion
story += [P("9. Proposed Data Improvement Methodology", "H1x"), P("The next stage should improve the evidence and evaluation design before increasing model complexity."), make_table([["Priority","Next investigation","Assessment"],["P0","Audit image quality, crown boxes, near duplicates and site membership","Documented sample accounting and group integrity"],["P0","Reserve additional geographic sites for an untouched external test","Report transfer performance separately from familiar-site results"],["P0","Review LiDAR target and crown alignment for a stratified sample","Estimate label and boundary uncertainty"],["P1","Acquire or oversample trees above 20 m and underrepresented site conditions","Reduce height-range imbalance; report counts per band"],["P1","Measure blur, shadow, crown size and image resolution","Relate image quality to error and prediction coverage"],["P1","Compare crop context margins and crown masks","Improved error without losing the held-out evaluation"],["P2","Evaluate RGB plus DSM or LiDAR-derived inputs where allowed","Ablation on the same eligible cohort"]],[18*mm,91*mm,59*mm]), Spacer(1,9), P("10. Proposed Model Comparison", "H1x"), P("A small, controlled comparison is preferable to a broad unstructured search. Candidate models include a compact pretrained ResNet or EfficientNet, a pretrained visual embedding with a shallow regression head, and the current CNN baseline. All candidates should use the same splits, crop policy, validation selection rule, seed protocol and test metric set. A pretrained transformer-based system such as DINOvTree on the BIRCH-Trees benchmark is relevant prior work, but it was not implemented in this project and its reported results must not be attributed to this model [1]."), P("11. Proposed Experimental Programme", "H1x"), P("Freeze the current checkpoint and metrics as the baseline. First audit geographic and target-label quality; next compare input and crop policies on training and validation only; then compare a short model shortlist using repeated seeds. Select one model and one prediction policy before opening a newly reserved geographic test. Report MAE, RMSE, R-squared, signed bias, within-tolerance rates, height-band performance and uncertainty intervals. Preserve the per-tree prediction file and configuration with each run."), P("Demonstration use", "H2x"), P("The included Streamlit dashboard can show the test-set evaluation and accept an image for a trial prediction. For a multi-tree aerial image, the user must provide the target crown box in pixel coordinates. Present uploaded-image outputs as model estimates, not ground-truth measurements; reliable operation requires imagery similar to the overhead UAV training data."), PageBreak()]

story += [P("Conclusion", "H1x"), P("Objective 3 was implemented as an RGB-to-height regression pipeline using crown-centered UAV crops and LiDAR-derived CHM P99 labels. The saved model achieved 2.13 m MAE, 2.70 m RMSE and R-squared 0.642 on 5,525 held-out trees, outperforming a training-mean baseline. The result demonstrates useful predictive signal and provides a tangible demonstration system."), P("The principal weaknesses are errors at the short and tall ends of the height range, limited evidence for very tall trees, a test set with both seen and unseen zones, dependence on a supplied crown box, and incomplete model-family comparisons. The next project phase should focus on geographic testing, balanced height coverage, label and image audit, and controlled pretrained-model comparisons. These steps would make the accuracy claims more reliable and the demonstration easier to defend."), P("References", "H1x"), P("[1] J. Endres, E. Laliberté, D. Rolnick, and A. Ouaknine, “Estimating Individual Tree Height and Species from UAV Imagery,” BIRCH-Trees benchmark and DINOvTree, 2026. https://arxiv.org/abs/2603.23669", "Ref"), P("[2] J. Tolan et al., “Very High Resolution Canopy Height Maps from RGB Imagery Using Self-Supervised Vision Transformer and Convolutional Decoder Trained on Aerial LiDAR,” Remote Sensing of Environment, 2023. https://doi.org/10.1016/j.rse.2023.113888", "Ref"), P("[3] BIRCH-Trees dataset and benchmark card. https://huggingface.co/datasets/jannikend/birch-trees", "Ref"), P("[4] Quebec Trees dataset, Zenodo record 8148479. https://zenodo.org/records/8148479", "Ref"), P("[5] Project artifacts: full_dataset/metrics.json; model_evaluation/metrics.json and test_predictions.csv; eda/eda_summary.json; train_height.py; streamlit_demo/README.md. Local records used for the reported implementation and results.", "Ref")]

doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
