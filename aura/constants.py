import numpy as np

CLASSES = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
NEUTRAL = CLASSES.index("neutral")

AUS = ["AU1", "AU2", "AU4", "AU5", "AU6", "AU7", "AU9", "AU10",
       "AU12", "AU15", "AU17", "AU20", "AU23", "AU24", "AU25", "AU26"]

PROTOTYPICAL = {
    "anger": ["AU4", "AU5", "AU7", "AU23"],
    "disgust": ["AU9", "AU10"],
    "fear": ["AU1", "AU2", "AU4", "AU5", "AU20", "AU26"],
    "happiness": ["AU6", "AU12"],
    "sadness": ["AU1", "AU4", "AU15"],
    "surprise": ["AU1", "AU2", "AU5", "AU26"],
    "neutral": [],
}

COOCCURRING = {
    "anger": ["AU10", "AU17", "AU24"],
    "disgust": ["AU4", "AU15", "AU17"],
    "fear": ["AU7", "AU25"],
    "happiness": ["AU25"],
    "sadness": ["AU6", "AU17"],
    "surprise": ["AU25"],
    "neutral": [],
}

VERTEX_SETS = {
    "AU1": [107, 336],
    "AU2": [70, 300],
    "AU4": [9],
    "AU5": [159, 386],
    "AU6": [117, 346],
    "AU7": [145, 374],
    "AU9": [196, 419],
    "AU10": [37, 267],
    "AU12": [61, 291],
    "AU15": [57, 287],
    "AU17": [199],
    "AU20": [214, 434],
    "AU23": [0],
    "AU24": [17],
    "AU25": [13],
    "AU26": [152],
}

VERTEX_INDEX = np.array([VERTEX_SETS[au] if len(VERTEX_SETS[au]) == 2 else VERTEX_SETS[au] * 2 for au in AUS])

ALIGN_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                           [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64) / 112.0

MESH_FIVE_POINTS = [[33, 133], [362, 263], [1], [61], [291]]

OPENGRAPHAU_OUTPUTS = ["AU1", "AU2", "AU4", "AU5", "AU6", "AU7", "AU9", "AU10", "AU11", "AU12", "AU13", "AU14",
                       "AU15", "AU16", "AU17", "AU18", "AU19", "AU20", "AU22", "AU23", "AU24", "AU25", "AU26",
                       "AU27", "AU32", "AU38", "AU39", "AUL1", "AUR1", "AUL2", "AUR2", "AUL4", "AUR4", "AUL6",
                       "AUR6", "AUL10", "AUR10", "AUL12", "AUR12", "AUL14", "AUR14"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DATASET_NAMES = {
    "rafdb": "RAF-DB",
    "ferplus": "FERPlus",
    "affectnet": "AffectNet",
    "sfew": "SFEW2.0",
    "mma": "MMA",
    "ckplus": "CK+",
    "jaffe": "JAFFE",
    "fer2013": "FER2013",
    "expw": "ExpW",
}
