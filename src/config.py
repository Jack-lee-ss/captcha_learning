from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.absolute()

RAW_DATA_DIR = ROOT_DIR / 'data'/'raw'
PROCESSED_DATA_DIR = ROOT_DIR / 'data'/'processed'

LOGS_DIR = ROOT_DIR / 'logs'
MODELS_DIR = ROOT_DIR / 'models'
LOSSES_DIR = LOGS_DIR / 'loss'
ACCURACIES_DIR = LOGS_DIR / 'accuracies'
MERGE_DIR = LOGS_DIR / 'merged'
MERGE_LOSS_DIR = MERGE_DIR / 'merge_loss'
MERGE_ACCURACIES_DIR = MERGE_DIR / 'merge_accuracy'

folder_path_train = RAW_DATA_DIR / "train"

folder_path_valid = RAW_DATA_DIR / "valid"

folder_path_test = RAW_DATA_DIR / "test"

SEQ_LEN = 5

BATCH_SIZE = 128

HIDDEN_SIZE = 256

LEARING_RATE = 1e-3

WEIGHT_DECAY = 1e-2

EPOCHS = 100

MAX_LEN = 6

IMAGE_SHAPE = (64, 224)

PADDING = 0



