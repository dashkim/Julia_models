"""Hyperparameters and paths for COVID-19 chest X-ray classification."""

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
const DATA_ROOT = joinpath(REPO_ROOT, "data", "COVID-19_Radiography_Dataset")
const CHECKPOINT_DIR = joinpath(@__DIR__, "checkpoints")

const CLASS_FOLDERS = (
    "COVID" => "COVID",
    "Normal" => "Normal",
    "Lung_Opacity" => "Lung Opacity",
    "Viral Pneumonia" => "Viral Pneumonia",
)
const NUM_CLASSES = length(CLASS_FOLDERS)

const MODEL_TYPE = :cnn
const IMAGE_SIZE = (224, 224)
const BATCH_SIZE = 32
const EPOCHS = 20
const LEARNING_RATE = 1.0f-4
const HEAD_EPOCHS = 5
const FINETUNE_EPOCHS = 20
const LEARNING_RATE_HEAD = 1.0f-3
const LEARNING_RATE_FINETUNE = 1.0f-4
const TRAIN_FRACTION = 0.6
const SEED = 42
const EARLY_STOP_PATIENCE = 3
const USE_CLASS_WEIGHTS = false
const NORMALIZATION = :scale01
const USE_AUGMENTATION = false

# ImageNet normalization (used only when normalization == :imagenet)
const IMAGENET_MEAN = (0.485f0, 0.456f0, 0.406f0)
const IMAGENET_STD = (0.229f0, 0.224f0, 0.225f0)

struct Config
    data_root::String
    checkpoint_dir::String
    class_folders::Vector{Pair{String, String}}
    model_type::Symbol
    num_classes::Int
    image_size::Tuple{Int, Int}
    batch_size::Int
    epochs::Int
    learning_rate::Float32
    head_epochs::Int
    finetune_epochs::Int
    learning_rate_head::Float32
    learning_rate_finetune::Float32
    train_fraction::Float64
    seed::Int
    early_stop_patience::Int
    use_class_weights::Bool
    normalization::Symbol
    use_augmentation::Bool
    imagenet_mean::NTuple{3, Float32}
    imagenet_std::NTuple{3, Float32}
end

function default_config()
    Config(
        DATA_ROOT,
        CHECKPOINT_DIR,
        collect(CLASS_FOLDERS),
        MODEL_TYPE,
        NUM_CLASSES,
        IMAGE_SIZE,
        BATCH_SIZE,
        EPOCHS,
        LEARNING_RATE,
        HEAD_EPOCHS,
        FINETUNE_EPOCHS,
        LEARNING_RATE_HEAD,
        LEARNING_RATE_FINETUNE,
        TRAIN_FRACTION,
        SEED,
        EARLY_STOP_PATIENCE,
        USE_CLASS_WEIGHTS,
        NORMALIZATION,
        USE_AUGMENTATION,
        IMAGENET_MEAN,
        IMAGENET_STD,
    )
end
