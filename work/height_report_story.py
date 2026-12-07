# Full report structure, adapted from the reference report to Objective 3.
from PIL import Image as PILImage, ImageDraw, ImageFont

def make_zone_figure(path):
    im = PILImage.new("RGB", (1500, 570), "white")
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 23)
    fb = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 27)
    d.text((65, 22), "Geographic split coverage", fill="black", font=fb)
    d.text((65, 62), "Tree counts by zone and evaluation partition", fill="black", font=f)
    left, right, top, bottom = 190, 1430, 120, 450
    maxv = 14000
    for t in range(0, 14001, 2000):
        x = left + (right-left)*t/maxv
        d.line((x,top,x,bottom), fill="#D8DEE3", width=2)
        d.text((x-20,bottom+15), f"{t//1000}k" if t else "0", fill="black", font=f)
    partitions = [
        ("Train", [("Zone 1",6070,"#23445E"),("Zone 2",7589,"#A7B9C7")]),
        ("Validation", [("Zone 1",3749,"#23445E")]),
        ("Test", [("Zone 1",880,"#23445E"),("Zone 3",4645,"#7A8F9F")]),
    ]
    rowh=76
    for i,(name,parts) in enumerate(partitions):
        y=145+i*rowh
        d.text((65,y+9),name,fill="black",font=f)
        x=left
        for label,count,color in parts:
            w=(right-left)*count/maxv
            d.rectangle((x,y,x+w,y+42),fill=color)
            if w>80:
                d.text((x+8,y+10),f"{label}: {count:,}",fill="white" if color=="#23445E" else "black",font=f)
            x+=w
    d.rectangle((215,500,245,525),fill="#23445E"); d.text((255,499),"Zone 1",fill="black",font=f)
    d.rectangle((405,500,435,525),fill="#A7B9C7"); d.text((445,499),"Zone 2",fill="black",font=f)
    d.rectangle((595,500,625,525),fill="#7A8F9F"); d.text((635,499),"Zone 3",fill="black",font=f)
    im.save(path)

zone_chart=TMP/"geographic_split.png"
make_zone_figure(zone_chart)

class ResearchSequence(Flowable):
    def __init__(self,width=174*mm,height=43*mm):
        super().__init__(); self.width=width; self.height=height
    def draw(self):
        c=self.canv; labels=["Audit labels\nand sites","Improve data\ncoverage","Compare RGB\nmodels","Lock test\nand evaluate","Package and\ndemonstrate"]
        gap=4*mm; bw=(self.width-gap*4)/5; bh=23*mm; y=10*mm
        for i,label in enumerate(labels):
            x=i*(bw+gap); c.setFillColor(PALE); c.setStrokeColor(NAVY); c.roundRect(x,y,bw,bh,3,fill=1,stroke=1)
            c.setFillColor(INK); c.setFont("Helvetica-Bold",7.4)
            lines=label.split("\n"); c.drawCentredString(x+bw/2,y+14*mm,lines[0]); c.drawCentredString(x+bw/2,y+9*mm,lines[1])
            if i<4:
                ex=x+bw+gap-1*mm; cy=y+bh/2; c.setStrokeColor(NAVY); c.line(x+bw+1*mm,cy,ex,cy); c.line(ex-2*mm,cy+1.5*mm,ex,cy); c.line(ex-2*mm,cy-1.5*mm,ex,cy)

# Cover page follows the centered title and author layout of the reference report.
story += [Spacer(1,14*mm), P("PROJECT REPORT", "CoverSub"), Spacer(1,27*mm), P("Tree Height Estimation", "CoverTitle"), Spacer(1,28*mm), P("Submitted by", "CoverSub"), Spacer(1,5*mm)]
for author in ["Akshat Singh (BTECH/10239/24)", "Shiwansh Das (BTECH/10653/24)", "Kumar Anshuman (BTECH/10546/24)"]:
    story += [P(author, "CoverSub"), Spacer(1,9*mm)]
story += [PageBreak(), P("Contents", "H1x")]
contents=[
    "Abstract ............................................................................................................................. 4",
    "1 Introduction and Scope ..................................................................................................... 4",
    "2 System Architecture .......................................................................................................... 5",
    "3 Dataset Audit .................................................................................................................... 6",
    "4 Geographic Evaluation and Distribution Shift ................................................................. 7",
    "5 Model Performance ........................................................................................................... 8",
    "6 Experimental Results ......................................................................................................... 9",
    "7 Successful Outcomes ........................................................................................................ 10",
    "8 Data and Representation Limitations .............................................................................. 11",
    "9 Modelling and Evaluation Limitations .............................................................................. 12",
    "10 Analysis of the Accuracy Target ..................................................................................... 13",
    "11 Proposed Data Improvement Methodology ................................................................... 14",
    "12 Proposed Preprocessing and Feature Methodology ...................................................... 15",
    "13 Proposed Model Comparison ........................................................................................ 16",
    "14 Ensembles and Additional Modalities ............................................................................ 17",
    "15 Proposed Experimental Programme .............................................................................. 18",
    "Conclusion .......................................................................................................................... 19",
    "References .......................................................................................................................... 19",
]
for item in contents: story.append(P(item,"Index"))
story += [PageBreak(),P("List of Figures","H1x")]
for item in [
    "Figure 1 Implemented RGB-to-height inference pipeline ...................................................... 5",
    "Figure 2 Quebec Trees exploratory data analysis .................................................................. 6",
    "Figure 3 Geographic coverage of the train, validation and test splits ................................... 7",
    "Figure 4 Held-out test prediction and error evaluation .......................................................... 8",
    "Figure 5 Test error across LiDAR reference-height bands ...................................................... 9",
    "Figure 6 Proposed sequence for the next research stage ...................................................... 18",
]: story.append(P(item,"Index"))
story += [PageBreak()]

# Abstract and scope
story += [P("Abstract","H1x"),
 P("This work implements an end-to-end prototype for estimating an individual tree's height from overhead RGB imagery. The model takes a crown-centered image crop and predicts <b>chm_p99_b10</b>, a LiDAR-derived 99th-percentile canopy height in meters. A compact residual convolutional neural network was trained, selected using validation MAE and evaluated on the official held-out test split."),
 P("Across 5,525 test trees, the model achieved <b>2.13 m MAE</b>, <b>2.70 m RMSE</b> and <b>R-squared = 0.642</b>. This is substantially better than a training-mean baseline (5.02 m MAE). Errors are not uniform: short trees tend to be overestimated, while the sparsely represented tallest trees tend to be underestimated. The work establishes a functioning baseline and a local demonstration; transfer across sites, target quality and tall-tree performance remain research questions."),
 P("Research direction","H2x"),P("The next phase should strengthen geographic evaluation and the height-label and crown-image audit, then compare a small set of RGB models under one fixed protocol. This direction follows the shared report's emphasis on evidence, limitations and a staged experimental programme; proposed work is distinguished from measured results."),
 P("1. Introduction and Scope","H1x"),
 P("Problem statement","H2x"),P("Given an RGB UAV tile and a bounding box for one tree crown, predict its LiDAR CHM P99 height in meters. In an integrated system, the tree detector from Objective 1 can provide the crown box."),
 P("Objectives","H2x"),P("The implemented objective is to train an image model that estimates the dataset's tree-height target from RGB imagery and to evaluate it against a held-out set. Evaluation reports error in meters and comparison with a simple mean predictor."),
 P("Boundaries","H2x"),P("The current model estimates one tree at a time. It does not detect every tree in a scene, produce a per-pixel height map, measure trunk height or establish field-measured total height. Its reference target is LiDAR CHM P99. Results apply most directly to Quebec Trees imagery and acquisition conditions."),PageBreak()]

# 2 System architecture
story += [P("2. System Architecture","H1x"),Architecture(),P("Figure 1. Implemented RGB-to-height inference pipeline. The training and prediction paths use the same crop convention.","Smallx"),
 P("The RGB bands are read from each 512 x 512 GeoTIFF tile. The annotated crown box is expanded to include context, cropped and resized to 128 x 128 pixels. Normalized pixels pass through a residual CNN with a single scalar output. Training uses flips and right-angle rotations. Validation MAE selects the checkpoint; held-out predictions are used for final metrics."),
 P("Engineering value","H2x"),P("The pipeline uses an explicit target field, a saved checkpoint, per-tree predictions and reusable prediction code. This makes the measured results traceable and supports the Streamlit demonstration. The evaluation chart and metrics are bundled with the demo."),
 P("Current state","H2x"),P("The saved full-split checkpoint is recorded at epoch 6 after an initial subset run and continued training on the full official training split. Training ran on CPU. The upload demonstration needs an aerial image and the target crown box; it does not perform automatic tree detection."),PageBreak()]

# 3 Dataset audit
story += [P("3. Dataset Audit","H1x"),
 P("The experiment uses the Quebec Trees subset of BIRCH-Trees. COCO manifests link RGB tiles to crown boxes, tree categories and LiDAR-derived height labels. The training pipeline reads RGB and the target annotations; it does not use DSM bands as model inputs."),
 Image(str(BASE/"eda"/"quebec_trees_eda.png"),width=174*mm,height=116*mm),P("Figure 2. Height-label distributions, split summaries, tree-category counts and an example RGB crown crop. Source: project EDA output.","Smallx"),
 make_table([["Split","Trees","Mean","Median","Height range / coverage"],["Train","13,659","15.32 m","15.83 m","0.16-29.45 m; Zones 1 and 2"],["Validation","3,749","13.89 m","14.11 m","0.82-29.94 m; Zone 1"],["Test","5,525","11.52 m","10.94 m","0.83-27.77 m; Zones 1 and 3"]],[22*mm,23*mm,25*mm,27*mm,64*mm]),Spacer(1,6),
 P("Label and coverage audit","H2x"),P("The saved EDA reports zero missing height labels and zero missing RGB tiles among collected examples. Training includes 18 tree categories and test includes 17. Category is not a model output in this objective, but tree type may affect the visual relationship between crown appearance and height. The LiDAR target is a proxy reference label and may carry crown-boundary or CHM measurement error."),PageBreak()]

# 4 Geographic evaluation
story += [P("4. Geographic Evaluation and Distribution Shift","H1x"),
 Image(str(zone_chart),width=174*mm,height=66*mm),P("Figure 3. Tree counts by zone across the official data partitions. Zone 3 appears only in the test split.","Smallx"),
 P("The training split covers Zones 1 and 2; validation uses Zone 1; test contains Zones 1 and 3. The test is therefore mixed: part of it shares a zone with training, while Zone 3 adds a new geographic condition. The test score is useful evidence of transfer, but it is not a wholly independent site test."),
 make_table([["Partition","Zone 1","Zone 2","Zone 3","Mean target height"],["Train","6,070","7,589","-","15.32 m"],["Validation","3,749","-","-","13.89 m"],["Test","880","-","4,645","11.52 m"]],[33*mm,28*mm,28*mm,28*mm,44*mm]),Spacer(1,7),
 P("Consequences for interpretation","H2x"),P("The test mean is 3.80 m below the training mean. A changed mix of sites and tree heights can affect calibration and error, so one pooled test score does not fully describe performance at each site. The next evaluation should report Zone 1 and Zone 3 separately and reserve additional locations before model selection."),PageBreak()]

# 5 Model performance
story += [P("5. Model Performance","H1x"),P("The primary result below is computed on the complete official test split using the saved full-split checkpoint and its per-tree predictions."),
 make_table([["Metric","Height model","Training-mean baseline","Interpretation"],["MAE","2.13 m","5.02 m","Average absolute error"],["RMSE","2.70 m","5.90 m","Penalizes large errors more"],["R-squared","0.642","-0.710","Fit relative to the test mean"],["Mean signed error","+0.84 m","+3.80 m","Positive means overprediction"],["Within 1 m","29.4%","10.2%","Share within tolerance"],["Within 2 m","55.5%","20.4%","Share within tolerance"],["Within 3 m","74.0%","30.8%","Share within tolerance"],["90th percentile absolute error","4.40 m","9.29 m","90% have smaller errors"]],[38*mm,29*mm,38*mm,61*mm]),Spacer(1,7),
 P("MAE is about 57% lower than the mean baseline. The Pearson correlation is 0.823. The signed mean error is +0.84 m, showing modest average overprediction across the whole test set, although bias changes by height range."),
 Image(str(BASE/"model_evaluation"/"model_test_evaluation.png"),width=174*mm,height=118*mm),P("Figure 4. Predicted versus LiDAR reference height, residual distribution, error by height and baseline comparison. Source: saved model evaluation.","Smallx"),PageBreak()]

# 6 Experimental results
story += [P("6. Experimental Results","H1x"),P("Two saved training stages are available. The first run used a deterministic subset to make the initial model and local pipeline manageable. Training was then continued from that checkpoint on all official training examples, with full validation and test splits."),
 make_table([["Run","Training / validation / test","Recorded outcome","Interpretation"],["Initial subset","8,000 / 1,500 / 1,500","5 epochs; validation MAE 2.45 m; test MAE 2.74 m, RMSE 3.36 m, R-squared 0.455","Initial working baseline"],["Full-split continuation","13,659 / 3,749 / 5,525","Checkpoint epoch 6; validation MAE 2.16 m; full test MAE 2.13 m, RMSE 2.70 m, R-squared 0.642","Saved full-split result"]],[31*mm,42*mm,54*mm,39*mm]),Spacer(1,8),
 P("These runs do not form a controlled comparison because the subset run uses smaller validation and test cohorts. The full-split metrics are the main reported result. No separate pretrained CNN, transformer, U-Net, allometric or ensemble experiment was completed in this project."),
 P("Error structure by height","H2x"),Image(str(band_chart),width=174*mm,height=66*mm),P("Figure 5. MAE by reference-height band. The number above each bar is the available test count.","Smallx"),
 make_table([["Reference height","n","MAE","Mean signed error"],["0-5 m","316","2.92 m","+2.87 m"],["5-10 m","1,997","2.26 m","+1.86 m"],["10-15 m","1,971","1.88 m","+0.80 m"],["15-20 m","1,012","1.84 m","-0.80 m"],["20-25 m","221","3.36 m","-3.24 m"],["25-30 m","8","5.55 m","-5.55 m"]],[47*mm,22*mm,31*mm,66*mm]),
 P("The best-supported region is 10-20 m. The very-tall band contains only eight trees, so its error is unstable and calls for more examples rather than a strong population-level conclusion."),PageBreak()]

# 7 Outcomes
story += [P("7. Successful Outcomes","H1x"),P("A working end-to-end baseline and demonstration were produced."),
 make_table([["Outcome","Evidence"],["Objective implemented","RGB crown crops produce continuous height estimates in meters"],["Full split used","13,659 training; 3,749 validation; 5,525 held-out test trees"],["Predictive signal","2.13 m MAE versus 5.02 m for the training-mean baseline"],["Evaluation artifacts","Saved checkpoint, metrics, chart and individual test predictions"],["Demonstration","Streamlit dashboard can show evaluation and accept an aerial image plus crown box"]],[43*mm,125*mm]),Spacer(1,8),
 P("Meaningful evaluation","H2x"),P("The work reports errors in the target's units, includes a simple baseline, keeps validation and test roles distinct, and records predictions per tree. Height-band analysis exposes shortcomings hidden by a single average. This gives a defensible baseline for future model comparison."),
 P("Demonstration boundary","H2x"),P("The dashboard is a model demonstration, not a field measuring instrument. A single upload prediction is meaningful only when the image resembles the overhead UAV training domain and the correct crown box is provided."),PageBreak()]

# 8 Data limitations
story += [P("8. Data and Representation Limitations","H1x"),P("Height from a single RGB view is an indirect estimate. The image contains two-dimensional appearance, while height is a vertical property. Crown size, texture, shadows, species, site, sun angle and flight conditions can correlate with height, but those relationships can change across forests."),
 P("Reference-label limitations","H2x"),P("The target is the 99th-percentile value from a LiDAR canopy-height model, not a direct field tape measurement. Crown delineation, LiDAR sampling, registration and CHM construction may introduce uncertainty. A model can inherit label error even when the RGB crop is clear."),
 P("Coverage and selection","H2x"),P("The test height distribution is lower on average than training, the tall end is sparse, and Zone 3 contributes most of the test records. Data represent one benchmark subset and its acquisition conditions; performance should not be assumed for other forests, sensors, seasons or close-up ground photos."),
 P("Input detail","H2x"),P("Resizing a crop to 128 x 128 standardizes the CNN input but cannot add native image detail. The current analysis does not yet quantify blur, crown pixels, shadow, clipping or image quality against height error."),PageBreak()]

# 9 Modeling limitations
story += [P("9. Modelling and Evaluation Limitations","H1x"),P("The current model is a custom compact residual CNN, trained with Smooth L1 loss. It provides a useful baseline, but the project has not performed a controlled comparison with standard pretrained vision models or a dedicated height-estimation benchmark model."),
 P("Training scope","H2x"),P("The saved full-split run was continued from the subset checkpoint and records one full-data continuation epoch at checkpoint epoch 6. Training used CPU. Additional schedules and repeated random seeds were not tested, so run-to-run variation and the effect of longer optimization are unknown."),
 P("Evaluation scope","H2x"),P("The test includes Zone 1 and Zone 3, while validation is Zone 1. Results are therefore informative but not a wholly geographic holdout. The test has already been inspected for this project report and should not be reused for repeated model selection."),
 P("Prediction interface","H2x"),P("The upload path depends on a supplied crown box and compatible aerial imagery. It does not contain a detector or an out-of-domain warning calibrated on ordinary photos. End-to-end accuracy would also depend on the box quality supplied by Objective 1."),PageBreak()]

# 10 Objective and accuracy target
story += [P("10. Analysis of the Accuracy Target","H1x"),P("The project objective specifies predicting tree height from RGB imagery using LiDAR-derived height labels, but the available objective statement does not prescribe a numeric MAE or RMSE threshold. Therefore, the measured result can be reported and compared with a baseline, but a numeric acceptance target cannot be claimed as achieved."),
 P("Measured evidence","H2x"),P("The full test MAE of 2.13 m summarizes average absolute deviation. RMSE of 2.70 m weights large errors more heavily. R-squared of 0.642 indicates substantial but incomplete fit on this test distribution. The 55.5% within-2-m and 74.0% within-3-m rates make practical tolerances explicit."),
 P("Where error remains","H2x"),P("Short trees are overpredicted on average; trees above 20 m are underpredicted, with the 25-30 m estimate based on only eight examples. The benchmark's new Zone 3 test subset also needs its own metric breakdown. Aggregate performance alone is not enough to establish robust deployment."),
 P("Prospective acceptance protocol","H2x"),P("Before the next experiment, the project should define an application-specific allowable error in meters, the population of sites and tree heights where it must hold, and minimum subgroup support. A future locked geographic test should then assess MAE, RMSE, signed bias, tolerance rates and uncertainty intervals against those predeclared criteria."),PageBreak()]

# 11 Data improvement
story += [P("11. Proposed Data Improvement Methodology","H1x"),P("Data quality and independent evaluation are the first priorities because model quality cannot be separated from target quality and site coverage."),
 P("Diagnostic cohort","H2x"),P("Review an initial stratified batch of trees across height bands and zones, including examples with large residuals and uncertain crown boundaries. Retain image identity, site, source scene, tree category, target value, crown geometry and reviewer decision. Record identity uncertainty separately from height-label uncertainty."),
 P("Reference review","H2x"),P("For a sampled set, inspect RGB-to-CHM alignment and crown masks, and compare the CHM P99 label with the underlying LiDAR surface and any available field reference. Adjudicate boundary or registration concerns using a written protocol. Do not use the model's own estimate as a replacement label."),
 P("Geographic coverage","H2x"),P("Reserve additional sites before training. Consider acquiring more high trees and varied stand conditions, especially in ranges above 20 m. Version the manifests and keep an untouched site-level test cohort for final assessment."),
 P("Sampling and learning curves","H2x"),P("Track MAE and bias by site and height band as training examples are added. This will show whether new collection should target tall trees, particular forest conditions or broader overall coverage. Do not claim improvement from sample counts alone; compare on the same locked evaluation design."),PageBreak()]

# 12 Preprocessing and features
story += [P("12. Proposed Preprocessing and Feature Methodology","H1x"),P("The current preprocessing standardizes a context crop around the crown box. A controlled study can determine how much the estimate depends on crown extent, surrounding canopy and image quality."),
 P("Image-quality characterization","H2x"),P("Measure native crown width and height in pixels, blur, clipping, shadow, contrast, saturation and background fraction. Compare their distributions across zones and height bands, then report whether error and prediction coverage change with each factor."),
 P("Crop, mask and context study","H2x"),P("Compare the current 1.35-times crown context with tighter and wider margins and, where trustworthy masks exist, a crown-only crop. Keep the same samples and geographic folds. Test whether the model uses crown structure or surrounding context that may not transfer."),
 P("Resize and augmentation","H2x"),P("Compare 128-pixel input with larger inputs where native detail supports them. Use modest flips, rotations and color perturbations only when appropriate for UAV acquisition geometry. Resizing cannot recover absent detail; synthetic augmentation should not distort height cues."),
 P("RGB feature tracks","H2x"),P("Retain the compact CNN as the baseline. Candidate feature tracks include pretrained CNN embeddings and vision-foundation-model embeddings followed by a small regression head. Fit normalization and selection on training data only, preserving the validation and geographic test boundaries."),PageBreak()]

# 13 Model comparison
story += [P("13. Proposed Model Comparison","H1x"),P("The next comparison should be staged. Model names alone do not establish performance; every candidate must use the same eligible examples, crop policy, validation rule and evaluation metrics."),
 make_table([["Priority / family","Candidate comparison","Reason and condition"],["First: baseline","Current residual CNN; repeat with fixed seeds","Establish run-to-run variation and retain a reference"],["First: compact CNN","ResNet-18/34, EfficientNet-B0 or MobileNetV3","Transfer-learning baselines with modest compute"],["First: pretrained features","Frozen DINOv2 or similar vision embeddings plus a regularized regressor","Test representation value without extensive end-to-end fitting"],["Second: fine-tuning","Gradual unfreezing of a compact pretrained backbone","Evaluate learning curves and overfitting risk"],["Second: transformer","Small ViT or DINOvTree-compatible approach","Relevant if input scale and training data support it"],["Separate task","U-Net canopy-height map model","Only if the objective changes from per-tree scalar regression to pixel-level maps"],["Auxiliary baseline","Allometric equations","Require inputs such as DBH and species; not directly comparable to RGB-only inference"]],[34*mm,63*mm,71*mm]),Spacer(1,8),
 P("Selection principle","H2x"),P("Screen a short list on training and validation data, repeat leading candidates across seeds and compare subgroup errors. Use the untouched geographic test only after fixing the final model and prediction policy. Report the added compute cost alongside accuracy."),PageBreak()]

# 14 Ensembles and modalities
story += [P("14. Ensembles and Additional Modalities","H1x"),P("Ensembles should be considered only if independently trained models make meaningfully different errors."),
 P("Regression ensemble complementarity","H2x"),P("Generate group-disjoint out-of-fold predictions from the CNN and any selected pretrained feature model. Compare residual correlations by zone and height range. If errors complement one another, test simple prediction averaging first; fit blend weights only within development folds. An oracle combination is a diagnostic upper bound, not a deployable result."),
 P("DSM and LiDAR modalities","H2x"),P("The current objective is RGB-only at inference. DSM or LiDAR inputs would change the task and may directly reveal the target. Any such study must establish that the added modality would truly be available at prediction time and cannot leak the CHM-derived target."),
 P("Other possible inputs","H2x"),P("Multispectral or multi-date imagery may contribute structural or seasonal information, but requires aligned acquisitions and a clear availability policy. Field variables such as DBH can support allometric equations but represent a different input setting. Compare each modality on the same eligible trees and report exclusions and ablations."),PageBreak()]

# 15 Programme
story += [P("15. Proposed Experimental Programme","H1x"),P("P0 denotes data validity and reproducibility; P1 denotes the primary RGB height experiments; P2 denotes conditional extensions. These entries are planned work, not measured gains."),ResearchSequence(),P("Figure 6. Proposed dependency order for the next research stage.","Smallx"),
 make_table([["ID","Priority","Investigation","Assessment criterion"],
 ["E01","P0","Review CHM target and crown alignment","Documented label uncertainty and review protocol"],
 ["E02","P0","Audit duplicate trees, scenes and zone membership","No identity leakage across partitions"],
 ["E03","P0","Reserve new geographic test sites","Locked site cohort untouched during development"],
 ["E04","P0","Version split, crop and training configuration","Run can be replayed from recorded inputs"],
 ["E05","P1","Measure image quality and error by height/site","Subgroup counts and error patterns reported"],
 ["E06","P1","Compare context margins, masks and image sizes","Same-fold gain without loss of valid coverage"],
 ["E07","P1","Compare compact pretrained CNNs","Repeated-seed MAE and bias vs current CNN"],
 ["E08","P1","Test pretrained visual embeddings","Stable validation gain across site groups"],
 ["E09","P1","Acquire more trees above 20 m","Improved support and measured tall-range error"],
 ["E10","P1","Calibrate prediction uncertainty","Coverage and error measured on separate groups"],
 ["E11","P2","Evaluate ensembles","Out-of-fold error complementarity and stable gain"],
 ["E12","P2","Study additional sensors or field inputs","Modality availability and leakage controls documented"],
 ["E13","P0","Evaluate frozen final model on locked test","Full metrics, intervals and saved predictions"]],[14*mm,17*mm,77*mm,60*mm]),PageBreak()]

# Conclusion and references
story += [P("Conclusion","H1x"),P("Objective 3 was implemented as a per-tree RGB-to-height regression pipeline using crown-centered UAV crops and LiDAR-derived CHM P99 labels. On 5,525 held-out trees, the saved CNN achieved 2.13 m MAE, 2.70 m RMSE and R-squared 0.642, outperforming the training-mean baseline. The project also produced per-tree predictions, evaluation visuals and a Streamlit demonstration."),P("The evidence identifies specific next needs: a fully geographic holdout, stronger target and image audits, more tall-tree examples, controlled preprocessing and pretrained-model comparisons, and a predeclared acceptable error for the application. Proposed methods in this report remain future work until those experiments are run."),P("Study limitations","H2x"),P("This report describes one model family and a full-split continuation from a subset checkpoint. The held-out test has been used in the current project evaluation and includes both familiar Zone 1 and new Zone 3. The model needs a supplied crown box and the LiDAR label is a CHM-derived reference. These constraints limit claims beyond the current benchmark conditions."),P("References","H1x"),
 P("[1] J. Endres, E. Laliberté, D. Rolnick, and A. Ouaknine, “Estimating Individual Tree Height and Species from UAV Imagery,” BIRCH-Trees benchmark and DINOvTree, 2026. https://arxiv.org/abs/2603.23669","Ref"),
 P("[2] J. Tolan et al., “Very High Resolution Canopy Height Maps from RGB Imagery Using Self-Supervised Vision Transformer and Convolutional Decoder Trained on Aerial LiDAR,” Remote Sensing of Environment, 2023. https://doi.org/10.1016/j.rse.2023.113888","Ref"),
 P("[3] BIRCH-Trees benchmark and dataset card. https://huggingface.co/datasets/jannikend/birch-trees","Ref"),
 P("[4] Quebec Trees dataset, Zenodo record 8148479. https://zenodo.org/records/8148479","Ref"),
 P("[5] Project records: full_dataset/metrics.json; model_evaluation/metrics.json and test_predictions.csv; eda/eda_summary.json; train_height.py; streamlit_demo/README.md. These local artifacts support the reported counts, metrics and implementation details.","Ref")]
