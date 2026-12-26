"""Audit glyph isolation from the original Roboflow boxes before feature extraction."""

from collections import defaultdict
import hashlib
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import pairwise_distances

from src.recognition.validation_optimizer import _features
from src.segmentation.char_segmenter import resize_char_32x32


def read_plate(root, source, aspect):
    image = cv2.imread(str(root / "train" / "images" / source), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unreadable training image: {source}")
    gray = cv2.resize(image, (round(144 * aspect), 144), interpolation=cv2.INTER_AREA)
    annotations = []
    path = root / "train" / "labels" / Path(source).with_suffix(".txt").name
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            label, x, y, w, h = map(float, line.split())
            annotations.append((int(label), np.clip([x-w/2,y-h/2,x+w/2,y+h/2],0,1)))
    return gray, annotations


def overlap(first, second):
    a,b,c,d = first
    return max(0,min(c,second[2])-max(a,second[0])) * max(0,min(d,second[3])-max(b,second[1]))


def _area_mask(shape, bbox, origin):
    h,w = shape
    x,y = origin
    a,b,c,d = bbox
    a,c = np.clip([int(np.floor(a-x)),int(np.ceil(c-x))],0,w)
    b,d = np.clip([int(np.floor(b-y)),int(np.ceil(d-y))],0,h)
    mask = np.zeros(shape,np.uint8)
    mask[b:d,a:c] = 1
    return mask.astype(bool)


def _isolate(gray, target, neighbors, label):
    h,w = gray.shape
    x,y,r,b = target
    height,width = b-y,r-x
    margin = max(2,round(.12*height))
    x0,y0 = max(0,int(x-margin)),max(0,int(y-margin))
    r0,b0 = min(w,int(np.ceil(r+margin))),min(h,int(np.ceil(b+margin)))
    patch = gray[y0:b0,x0:r0]
    anchor = _area_mask(patch.shape,target,(x0,y0))
    core = _area_mask(patch.shape,(x+.20*width,y+.10*height,r-.20*width,b-.10*height),(x0,y0))
    foreign = np.zeros_like(anchor)
    for nx,ny,nr,nb in neighbors:
        dx,dy = (nr-nx)*.27,(nb-ny)*.17
        foreign |= _area_mask(patch.shape,(nx+dx,ny+dy,nr-dx,nb-dy),(x0,y0))
    lo,hi = np.percentile(patch[anchor],[10,90])
    if hi-lo < 30:
        return None,"low_contrast",{}
    rim = patch[~anchor]
    prefer_dark = not rim.size or np.median(rim)>=(lo+hi)/2
    smooth = cv2.GaussianBlur(patch,(3,3),.65)
    choices = []
    reasons = set()
    for dark,flag in ((True,cv2.THRESH_BINARY_INV),(False,cv2.THRESH_BINARY)):
        gaussian = max(11,int(height*.39)|1)
        masks = (cv2.threshold(smooth,0,255,flag|cv2.THRESH_OTSU)[1],
                 cv2.adaptiveThreshold(smooth,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,flag,
                                       gaussian,6 if dark else -6))
        for method,mask in zip(("otsu","gaussian"),masks,strict=True):
            count,ids,stats,centers = cv2.connectedComponentsWithStats(mask,connectivity=8)
            for i in range(1,count):
                a,t,c,d,pixels = map(int,stats[i])
                cx,cy = centers[i]+[x0,y0]
                if abs(cx-(x+r)/2)>.39*width or abs(cy-(y+b)/2)>.24*height or d<.42*height:
                    continue
                component = ids==i
                if (min(c,d)<2 or d<.66*height or d>1.16*height or pixels<.09*width*height
                        or np.count_nonzero(component&core)<.26*pixels):
                    reasons.add("partial_or_unreadable")
                    continue
                if (a+x0<=1 or t+y0<=1 or a+c+x0>=w-1 or t+d+y0>=h-1):
                    reasons.add("truncated_at_edge")
                    continue
                occupation = pixels/(c*d)
                aspect = c/d
                if (np.count_nonzero(component&foreign)>.075*pixels or np.count_nonzero(component&anchor)<.94*pixels
                        or aspect>(1.12 if label in "MW" else .91) or c>1.04*width):
                    reasons.add("fused_or_foreign")
                    continue
                if occupation<.15 or occupation>(.94 if label in "1I" else .85):
                    reasons.add("solid_or_unreadable")
                    continue
                competing = (mask>0)&anchor&~component
                sizeable = sum(s[4] for j,s in enumerate(stats) if j not in (0,i)
                               and s[3]>=.50*height and np.any((ids==j)&core))
                if sizeable>.55*pixels:
                    reasons.add("ambiguous_components")
                    continue
                foreground = float(np.median(patch[component]))
                surround_mask = (cv2.dilate(component.astype(np.uint8),np.ones((5,5),np.uint8))>0)&~component
                if not surround_mask.any():
                    continue
                surround = float(np.median(patch[surround_mask]))
                contrast = (surround-foreground) * (1 if dark else -1)
                if contrast<25:
                    reasons.add("low_contrast")
                    continue
                contamination = np.count_nonzero(competing)/max(1,pixels)
                score = (1-abs(d/height-.89) - .38*abs(cx-(x+r)/2)/width
                         + .15*(dark==prefer_dark) + .27*min(1,contrast/120) - .20*min(1,contamination))
                choices.append((score,dark,method,component,[a,t,c,d],contamination,contrast))
    if not choices:
        order = ("fused_or_foreign","truncated_at_edge","ambiguous_components","partial_or_unreadable",
                 "solid_or_unreadable","low_contrast")
        return None,next((v for v in order if v in reasons),"no_isolated_component"),{}
    score,dark,method,component,box,pollution,contrast = max(choices,key=lambda item:item[0])
    # Preserve the real grayscale stroke and its antialiasing. Exterior pixels never enter the crop.
    edges = cv2.dilate(component.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))>0
    cleaned = np.where(edges,patch if dark else 255-patch,255).astype(np.uint8)
    a,t,c,d = box
    left,top = max(0,a-1),max(0,t-1)
    right,bottom = min(cleaned.shape[1],a+c+1),min(cleaned.shape[0],t+d+1)
    png = resize_char_32x32(cleaned,[left,top,right-left,bottom-top],"dark_on_light")
    return png,"isolated",{"score":float(score),"relative_foreign_ink":float(pollution),"contrast":contrast,
                            "polarity":"dark_on_light" if dark else "light_on_dark","threshold":method,
                            "foreground_box_xyxy":[a+x0,t+y0,a+c+x0,t+d+y0]}


def recover(gray, annotations, box, label, label_index):
    h,w = gray.shape
    scale = np.array([w,h,w,h])
    box = np.asarray(box)*scale
    neighbors = []
    consistent = False
    for cid, normalized in annotations:
        other = normalized*scale
        if np.max(np.abs(box-other))<.004*h:
            if cid != label_index:
                return None,"annotation_conflict",{}
            consistent = True
        elif overlap(box,other)>0:
            neighbors.append(other)
    if not consistent:
        return None,"annotation_missing",{}
    area = (box[2]-box[0])*(box[3]-box[1])
    if area<=0:
        return None,"invalid_box",{}
    intrusion = max((overlap(box,n)/area for n in neighbors),default=0.0)
    image,status,metrics = _isolate(gray,box,neighbors,label)
    metrics["box_overlap"] = float(intrusion)
    if image is None:
        return None,status,metrics
    status = "recovered" if intrusion >= .30 or metrics["relative_foreign_ink"] >= .18 else "kept"
    return image,status,metrics


def flag_label_disagreements(items, hog, classes):
    """Quarantine strong independent HOG disagreements. Never infer replacement labels."""
    matrix = _features([item["image"] for item in items],hog)
    label = np.array([classes.index(item["class"]) for item in items])
    source = np.array([item["group"] for item in items])
    distance_features = matrix/(np.linalg.norm(matrix,axis=1,keepdims=True)+1e-8)
    flagged = {}
    for start in range(0,len(items),128):
        stop = min(len(items),start+128)
        distances = pairwise_distances(distance_features[start:stop],distance_features,metric="cosine")
        distances[source[start:stop,None]==source] = np.inf
        best = np.argsort(distances,axis=1)[:,:5]
        for j,i in enumerate(range(start,stop)):
            k = best[j]
            neighbor = label[k[0]]
            if neighbor==label[i] or not np.all(label[k]==neighbor):
                continue
            same = np.min(distances[j,label==label[i]])
            opposite = distances[j,k[0]]
            if np.isfinite(same) and np.isfinite(opposite) and same > 1.43*opposite+.015:
                flagged[i] = {"nearest_label":classes[neighbor],"distance_same":float(same),
                              "distance_other":float(opposite)}
    return flagged


def balanced(items, cap=72):
    """Favor corpus diversity and a stable Kaggle contribution without copying glyphs."""
    pools = defaultdict(list)
    seen = defaultdict(set)
    for item in sorted(items,key=lambda r:(r["dataset"]!="Kaggle",-r["quality"],r["id"])):
        data = item["image"].tobytes()
        label = item["class"]
        identity = hashlib.sha256(data).digest()
        if identity in seen[label]:
            continue
        seen[label].add(identity)
        pools[label,item["dataset"]].append(item)
    selected = []
    for label in sorted({item["class"] for item in items}):
        kaggle = pools[label,"Kaggle"]
        roboflow = pools[label,"Roboflow"]
        # Keep a Roboflow allowance where verified examples exist, including classes with abundant Kaggle data.
        k_count = min(len(kaggle),cap-min(18,len(roboflow)))
        selected += kaggle[:k_count] + roboflow[:cap-k_count]
    return selected
