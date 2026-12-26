"""Export presentation-ready figures from the frozen measurements."""

from collections import Counter
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from src.evaluation.final_ocr_protocol import OUT, verify
from src.utils import load_config, resolve_path


NAMES = ("paddleocr","easyocr","knn")
LABELS = ("PaddleOCR","EasyOCR","HOG + K-NN")
COLORS = ("#155e75","#2563eb","#64748b")
GOOD = "#087f68"
BAD = "#b4493e"
REVIEW = "#d19a26"
MISS = "#d9e2eb"


def _percent(value):
    return f"{value:.1%}".replace(".",",")


def _figure(title, note):
    fig = plt.figure(figsize=(12.6,7.1),facecolor="#f4f7fb",layout="constrained")
    fig.get_layout_engine().set(rect=(.014,.067,.972,.920))
    fig.suptitle(title,fontweight="bold",fontsize=23,color="#102039")
    fig.text(.025,.022,note,color="#41546d",fontsize=9)
    return fig


def _bars(ax,values,labels,colors,limit,render):
    ax.set_facecolor("#f4f7fb")
    positions = np.arange(len(values))[::-1]
    for pos,value,color in zip(positions,values,colors,strict=True):
        ax.barh(pos,value,height=.55,color=color)
        ax.text(value+limit*.019,pos,render(value),va="center",color="#102039",fontweight="medium")
    ax.set_yticks(positions,labels)
    ax.set_xlim(0,limit)
    ax.set_xticks([])
    ax.tick_params(axis="y",length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _detection(summary):
    r = summary["detection"]
    fig = _figure("Détection des plaques sur le test Kaggle",
                  "Appariement univoque à IoU ≥ 0,50. AP Ultralytics mesurée séparément sur la partition préparée.")
    a,b = fig.subplots(1,2,gridspec_kw={"width_ratios":[1.05,1]})
    a.set_title(f"{summary['images']} images · {summary['reference_plates']} plaques",loc="left",fontsize=15,pad=10)
    _bars(a,[r["tp"],r["fp"],r["fn"]],["Vrais positifs","Faux positifs","Plaques manquées"],
          [GOOD,BAD,"#8da0b5"],max(r["tp"],r["fp"],r["fn"])*1.20,str)
    b.set_title("Précision, rappel et AP",loc="left",fontsize=15,pad=10)
    _bars(b,[r["precision"],r["recall"],r["f1"],r["map50"],r["map50_95"]],
          ["Précision","Rappel","F1","mAP@50","mAP@50:95"],
          [*COLORS,"#7944a5","#976db5"],1.14,_percent)
    return fig


def _recognition(summary):
    engines = [summary["recognition"][name] for name in NAMES]
    n = summary["readable"]
    fig = _figure("Lecture des plaques avant le filtre d’incertitude",
                  f"{n} plaques lisibles. Les plaques non détectées comptent comme lectures vides.")
    a,b = fig.subplots(1,2)
    a.set_title("Plaques exactement reconnues",loc="left",fontsize=15,pad=10)
    a.set_facecolor("#f4f7fb")
    _bars(a,[r["exact_rate"] for r in engines],LABELS,COLORS,.86,
          lambda v:f"{round(v*n)}/{n}  ({_percent(v)})")
    b.set_title("Taux d’erreur caractère (CER)",loc="left",fontsize=15,pad=10)
    max_value = max(r["CER"]["cer"] for r in engines)
    _bars(b,[r["CER"]["cer"] for r in engines],LABELS,COLORS,max(.76,max_value*1.28),_percent)
    return fig


def _coverage(summary):
    pd,ez = [summary["recognition"][name]["acceptance"] for name in NAMES[:2]]
    fig = _figure("Lectures acceptées et lectures à vérifier",
                  "Le K-NN reste expérimental et ne publie pas de lectures acceptées automatiquement.")
    ax = fig.subplots()
    names = ("PaddleOCR","EasyOCR")
    groups = ("Acceptées exactes","Acceptées fausses","Détectées à vérifier","Plaques non détectées")
    amounts = [(pd[k],ez[k]) for k in ("correct","wrong","rejected_detected","no_detection")]
    starts = np.zeros(2)
    y = np.arange(2)[::-1]
    for label,size,color in zip(groups,amounts,(GOOD,BAD,REVIEW,MISS),strict=True):
        ax.barh(y,size,left=starts,height=.46,color=color,label=label)
        for row,n,left in zip(y,size,starts,strict=True):
            if n:
                ax.text(left+n/2,row,str(n),va="center",ha="center",fontweight="bold",
                        color="white" if color in (GOOD,BAD) else "#102039")
        starts += size
    ax.set_yticks(y,names)
    ax.set_xlim(0,summary["readable"])
    ax.set_xlabel("Plaques annotées lisibles")
    ax.set_facecolor("#f4f7fb")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


def _cpu(summary):
    fig = _figure("Temps CPU par image de véhicule",
                  "Modèles préchauffés sur validation. La détection et le recadrage sont partagés. E/S disque exclues.")
    a,b = fig.subplots(1,2)
    data = [summary["recognition"][name]["timings"]["end_to_end"] for name in NAMES]
    for ax,key,title in ((a,"p50_ms","Médiane"),(b,"p95_ms","95e percentile")):
        ax.set_title(title,loc="left",fontsize=15,pad=10)
        values = [r[key] for r in data]
        _bars(ax,values,LABELS,COLORS,max(values)*1.22,lambda v:f"{v:.0f} ms")
    return fig


def _examples(summary, config):
    readable = [row for row in summary["plates"] if row["readability"]=="readable"]
    def selected(row):
        return row["readings"]["paddleocr"]
    selectors = [
        ("Lecture exacte acceptée",GOOD,lambda r: selected(r)["accepted"]==r["truth"]),
        ("Lecture exacte à vérifier",REVIEW,lambda r:r["matched"] and selected(r)["accepted"] is None
         and selected(r)["prediction"]==r["truth"]),
        ("Lecture erronée acceptée",BAD,lambda r:selected(r)["accepted"] is not None
         and selected(r)["accepted"]!=r["truth"]),
        ("Plaque non détectée", "#41546d",lambda r:not r["matched"]),
    ]
    fig = _figure("Quatre situations observées sur les images de test",
                  "Crops YOLO pour les détections. Crop de référence pour l’exemple non détecté.")
    raw = resolve_path(config["paths"]["raw_images_dir"])
    grid = fig.add_gridspec(2,2,hspace=.25)
    for idx,(title,color,predicate) in enumerate(selectors):
        current = next((r for r in readable if predicate(r)),None)
        outer = grid[idx//2,idx%2].subgridspec(2,1,height_ratios=[3,1])
        top = fig.add_subplot(outer[0])
        bottom = fig.add_subplot(outer[1])
        top.axis("off")
        bottom.axis("off")
        top.set_title(title,loc="left",fontweight="bold",color=color,fontsize=13,pad=6)
        if current is None:
            bottom.text(.02,.6,"Aucun cas observé.",fontsize=10)
            continue
        image = cv2.imread(str(raw/(current["image"]+".png")))
        x0,y0,x1,y1 = (round(v) for v in (current["detected_box"] or current["bbox_xyxy"]))
        crop = image[max(0,y0):max(0,y1),max(0,x0):max(0,x1)]
        top.imshow(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB),interpolation="nearest",aspect="equal")
        paddle = selected(current)["prediction"] or "∅"
        bottom.text(.02,.75,f"{current['image']} · Référence {current['truth']} · PaddleOCR {paddle}",
                    fontsize=11,color="#102039",transform=bottom.transAxes)
        if current["matched"]:
            score = selected(current)["confidence"]
            bottom.text(.02,.23,f"YOLO {_percent(current['detection_confidence'])} · score OCR {_percent(score)}",
                        fontsize=9,color="#41546d",transform=bottom.transAxes)
    return fig


def main():
    verify()
    out = resolve_path(OUT)
    report = json.loads((out/"results.json").read_text(encoding="utf-8"))
    figures = out/"figures"
    figures.mkdir(exist_ok=True)
    pages = [("detection",_detection(report)),("reconnaissance",_recognition(report)),
             ("couverture",_coverage(report)),("latence_cpu",_cpu(report)),
             ("exemples",_examples(report,load_config()))]
    with PdfPages(out/"figures_soutenance.pdf") as pdf:
        for name,fig in pages:
            fig.savefig(figures/f"{name}.png",dpi=165)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"{len(pages)} figures exportées dans {figures}")


if __name__=="__main__":
    main()
