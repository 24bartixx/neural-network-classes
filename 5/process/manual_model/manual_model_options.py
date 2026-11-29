from enum import Enum, auto

# --- Manual model options ----

class TrainingMode(Enum):
    SGD = auto()
    BGD = auto()
    MINI_BATCH = auto()
    
class InitializationMode(Enum):
    NOR_DIST = auto()
    NOR_DIST_1 = auto()
    NOR_DIST_HIGH = auto()
    XAVIER = auto()
    HE = auto()
    
class OptimizationMode(Enum):
    NORMAL = auto()
    ADAM = auto()