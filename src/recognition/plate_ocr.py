"""Independent sequence OCR over YOLO plate crops, without glyph segmentation."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import re
import unicodedata

import cv2
import numpy as np
import yaml

from src.detection.detector import PlateDetector
from src.detection.plate_extractor import crop_plate_from_original
from src.segmentation.layout_segmenter import _rectify
from src.utils import load_config, resolve_path


ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz -."


def normalized_text(value):
    return re.sub("[^A-Z0-9]", "", unicodedata.normalize("NFKC",value).upper())


class EasySequenceOCR:
    name = "easyocr"

    def __init__(self, model_dir):
        import easyocr

        self.reader = easyocr.Reader(["en"], model_storage_directory=str(model_dir),
                                     gpu=False, detector=False, download_enabled=False, verbose=False)

    def read(self, image):
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        result = self.reader.recognize(gray, decoder="greedy", batch_size=1, detail=1, workers=0,
                                       allowlist=ALPHABET, paragraph=False)
        if not result:
            return "",0.0
        _,value,score = result[0]
        return str(value),float(score)


class PaddleSequenceOCR:
    """Official PaddleOCR recognition graph executed by ONNX Runtime on CPU."""

    name = "paddleocr"

    def __init__(self, model_dir, threads=2):
        import onnxruntime as ort

        directory = Path(model_dir)
        conf = yaml.safe_load((directory/"inference.yml").read_text(encoding="utf-8"))
        operation = next(op["RecResizeImg"] for op in conf["PreProcess"]["transform_ops"] if "RecResizeImg" in op)
        self.channels,self.height,self.width = operation["image_shape"]
        self.symbols = list(conf["PostProcess"]["character_dict"])
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = threads
        settings.inter_op_num_threads = 1
        settings.log_severity_level = 3
        self.session = ort.InferenceSession(str(directory/"inference.onnx"),settings,
                                            providers=["CPUExecutionProvider"])
        metadata = self.session.get_inputs()[0]
        self.input = metadata.name
        self.fixed_width = metadata.shape[-1] if isinstance(metadata.shape[-1],int) else None

    def probability(self,image):
        h,w = image.shape[:2]
        content_width = int(np.ceil(self.height*w/h))
        width = self.fixed_width or max(self.width,content_width)
        content_width = min(width,content_width)
        resized = cv2.resize(image,(content_width,self.height),interpolation=cv2.INTER_LINEAR)
        pixels = (resized.astype(np.float32)/255-.5)/.5
        batch = np.zeros((1,self.channels,self.height,width),dtype=np.float32)
        batch[0,:,:,:content_width] = pixels.transpose(2,0,1)
        return self.session.run(None,{self.input:batch})[0][0]

    def read(self,image):
        return decode_ctc(self.probability(image),self.symbols)


def ctc_labels(probability,symbols):
    classes = ["",*symbols]
    if probability.shape[1] == len(classes)+1:
        classes.append(" ")
    if probability.shape[1] != len(classes):
        raise ValueError("OCR dictionary and model output do not match.")
    return classes


def decode_ctc(probability,symbols):
    """Collapse repeated labels and remove the CTC blank at index zero."""
    classes = ctc_labels(probability,symbols)
    raw = probability.argmax(axis=-1)
    kept = (raw!=0)&np.r_[True,raw[1:]!=raw[:-1]]
    indexes = np.flatnonzero(kept)
    text = "".join(classes[i] for i in raw[indexes])
    score = float(np.mean(probability[indexes,raw[indexes]])) if len(indexes) else 0.0
    return text,score


@dataclass
class PreparedPlate:
    image: np.ndarray
    lines: list[np.ndarray]
    rectification: str
    side_trim: tuple[int,int]


@dataclass
class SequenceReading:
    text: str
    raw_lines: list[str]
    confidence: float
    line_count: int
    cpu_ms: float


@dataclass
class OCRDecision:
    prediction: str
    published: str | None
    status: str
    reasons: list[str]
    score: float


def _scale(image):
    h,w = image.shape[:2]
    factor = min(800/w, 128/h, max(1,64/h))
    return cv2.resize(image,(max(1,round(w*factor)),max(1,round(h*factor))),
                      interpolation=cv2.INTER_CUBIC if factor>1 else cv2.INTER_AREA)


def _strip_side_bands(image):
    h,w = image.shape[:2]
    if w<24 or w/h<1.8:
        return image,(0,0)
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    v0,v1 = round(.12*h),round(.87*h)
    saturated = np.mean((hsv[v0:v1,:,1]>105)&(hsv[v0:v1,:,2]>67),axis=0)
    def margin(values):
        hits = np.flatnonzero(values[:max(1,round(.15*w))]>.65)
        if not len(hits) or hits[0]>.045*w:
            return 0
        breaks = np.flatnonzero(np.diff(hits)>max(2,.024*w))
        if len(breaks):
            hits = hits[:breaks[0]+1]
        return int(hits[-1])+1 if len(hits)>=3 else 0
    left,right = margin(saturated),margin(saturated[::-1])
    return image[:,left:w-right],(left,right)


def _text_lines(image):
    """Split only at a strong row-level gap on compact plates."""
    h,w = image.shape[:2]
    if w/h>2.85 or h<36:
        return [image]
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    start,end = round(.07*w),round(.93*w)
    edge = np.abs(cv2.Sobel(gray[:,start:end],cv2.CV_32F,1,0,ksize=3))
    activity = cv2.GaussianBlur(edge.mean(axis=1)[None,:],(5,1),0).ravel()
    lo,hi = round(.36*h),round(.66*h)
    cut = int(np.argmin(activity[lo:hi]))+lo
    above = activity[round(.15*h):cut]
    below = activity[cut:round(.88*h)]
    peaks = min(np.percentile(above,80),np.percentile(below,80))
    if peaks<14 or activity[cut]>.48*peaks:
        return [image]
    return [image[:cut],image[cut:]]


def prepare(crop, mode):
    if crop is None or min(crop.shape[:2])<4:
        return None
    if mode=="native":
        image = _scale(crop)
        return PreparedPlate(image,[image],"none",(0,0))
    if mode!="opencv":
        raise ValueError(f"Unknown preprocessing: {mode}")
    h,w = crop.shape[:2]
    image,_,rectification = _rectify(crop,(0,0,w-1,h-1))
    image,side_trim = _strip_side_bands(image)
    image = _scale(image)
    lightness, a,b = cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2LAB))
    enhanced = cv2.createCLAHE(1.6,(8,4)).apply(lightness)
    lightness = cv2.addWeighted(lightness,.63,enhanced,.37,0)
    image = cv2.cvtColor(cv2.merge([lightness,a,b]),cv2.COLOR_LAB2BGR)
    return PreparedPlate(image,_text_lines(image),rectification,side_trim)


def read_prepared(engine, plate):
    if plate is None:
        return SequenceReading("",[],0.0,0,0.0)
    start = perf_counter()
    reading = [engine.read(line) for line in plate.lines]
    duration = (perf_counter()-start)*1000
    raw = [value for value,_ in reading]
    score = min(score for _,score in reading)
    return SequenceReading(normalized_text("".join(raw)),raw,score,len(raw),duration)


def decision(primary, alternate, threshold, detection_score):
    reasons = []
    if not primary.text:
        reasons.append("lecture_vide")
    elif not 3<=len(primary.text)<=12:
        reasons.append("longueur_atypique")
    if not np.isfinite(primary.confidence) or primary.confidence<threshold:
        reasons.append("score_ocr_faible")
    if primary.text!=alternate.text:
        reasons.append("vues_en_desaccord")
    if detection_score<.40:
        reasons.append("detection_fragile")
    return OCRDecision(primary.text,primary.text if not reasons else None,
                       "lecture_proposee" if not reasons else "a_verifier",
                       reasons,primary.confidence)


class ModernPlatePipeline:
    """Use the existing detector and expose tentative and publishable readings separately."""

    def __init__(self,engine,mode,threshold,config=None):
        self.config = config or load_config()
        self.detector = PlateDetector(config=self.config)
        self.detector.device = "cpu"
        self.engine = engine
        self.mode = mode
        self.threshold = threshold

    def predict(self,image):
        detections,_ = self.detector.detect(image)
        options = self.config["plate_extraction"]
        plates = []
        for item in detections:
            crop,box = crop_plate_from_original(image,item["bbox_xyxy"],
                                               padding_px=int(options.get("padding_px",0)),
                                               min_crop_size=int(options.get("min_crop_size",4)))
            reads = {m:read_prepared(self.engine,prepare(crop,m)) for m in ("native","opencv")}
            other = "native" if self.mode=="opencv" else "opencv"
            plates.append({"bbox_xyxy":box,"confidence_yolo":item["confidence"],"readings":reads,
                           "decision":decision(reads[self.mode],reads[other],self.threshold,item["confidence"])})
        return plates


def make_engine(name,threads=2):
    if name=="easyocr":
        return EasySequenceOCR(resolve_path("models/easyocr"))
    if name=="paddleocr":
        return PaddleSequenceOCR(resolve_path("models/ocr/en_PP-OCRv5_mobile_rec_onnx"),threads)
    raise ValueError(f"Unknown OCR engine: {name}")
