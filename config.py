import os

PATHS = {
    "nih_root": os.environ.get("NIH_ROOT", "/kaggle/input"),
    "labels_root": os.environ.get("LABELS_ROOT", "/kaggle/input"),
    "indiana_root": os.environ.get("INDIANA_ROOT", "/kaggle/input"),
    "work": os.environ.get("WORK_DIR", "/kaggle/working/cxrlt"),
    "chexzero_weights": os.environ.get("CHEXZERO_WEIGHTS", ""),
}

IMG_SIZE = 224

CLASSES = [
    "Atelectasis", "Calcification of the Aorta", "Cardiomegaly", "Consolidation", "Edema",
    "Effusion", "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "No Finding",
    "Nodule", "Pleural Thickening", "Pneumomediastinum", "Pneumonia", "Pneumoperitoneum",
    "Pneumothorax", "Subcutaneous Emphysema", "Tortuous Aorta",
]

UNSEEN = [
    "Calcification of the Aorta", "Hernia", "Pneumomediastinum", "Pneumoperitoneum",
    "Subcutaneous Emphysema", "Tortuous Aorta",
]
SEEN = [c for c in CLASSES if c not in UNSEEN]

RARE_MAX = 1000

ENCODERS = {
    "resnet50_in":    {"family": "imagenet_cnn",  "vlm": False},
    "densenet121_in": {"family": "imagenet_cnn",  "vlm": False},
    "dinov2_b":       {"family": "general_ssl",   "vlm": False},
    "clip_b16":       {"family": "general_vlm",   "vlm": True},
    "biomedclip":     {"family": "biomed_vlm",    "vlm": True},
    "chexzero":       {"family": "cxr_vlm",       "vlm": True},
}

HEADS = ["linear", "mlp"]
LOSSES = ["bce", "wbce", "focal", "asl", "la"]
SEEDS = [0, 1, 2]

TEMPLATES_POS = ["{}", "chest x-ray showing {}", "a radiograph with {}",
                 "findings consistent with {}", "there is {}", "{} is present"]
TEMPLATES_NEG = ["no {}", "chest x-ray showing no {}", "a radiograph without {}",
                 "no evidence of {}", "there is no {}", "{} is absent"]
SYNONYMS = {
    "Atelectasis": ["atelectasis", "lung collapse"],
    "Calcification of the Aorta": ["aortic calcification", "calcification of the aorta", "calcified aortic knob"],
    "Cardiomegaly": ["cardiomegaly", "enlarged heart"],
    "Consolidation": ["consolidation", "airspace consolidation"],
    "Edema": ["pulmonary edema", "edema"],
    "Effusion": ["pleural effusion", "fluid in the pleural space"],
    "Emphysema": ["emphysema", "hyperinflated lungs"],
    "Fibrosis": ["pulmonary fibrosis", "fibrosis"],
    "Hernia": ["hiatal hernia", "hernia"],
    "Infiltration": ["infiltrate", "pulmonary infiltration"],
    "Mass": ["lung mass", "mass"],
    "No Finding": ["no acute cardiopulmonary abnormality", "normal chest"],
    "Nodule": ["lung nodule", "pulmonary nodule"],
    "Pleural Thickening": ["pleural thickening", "thickened pleura"],
    "Pneumomediastinum": ["pneumomediastinum", "air in the mediastinum"],
    "Pneumonia": ["pneumonia", "lung infection"],
    "Pneumoperitoneum": ["pneumoperitoneum", "free air under the diaphragm"],
    "Pneumothorax": ["pneumothorax", "collapsed lung with pleural air"],
    "Subcutaneous Emphysema": ["subcutaneous emphysema", "air in the soft tissues of the chest wall"],
    "Tortuous Aorta": ["tortuous aorta", "unfolded aorta"],
}

def wdir(*parts):
    p = os.path.join(PATHS["work"], *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p
