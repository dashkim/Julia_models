"""Hyperparameters for COVID-19 CG vs GD comparison (frozen ResNet-18)."""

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
const IMAGE_SIZE = (224, 224)
const BATCH_SIZE = 32
const TRAIN_FRACTION = 0.6
const SEED = 42

const COMPARISON_EPOCHS = 1
const COMPARISON_LR = 1.0f-3
const RIDGE_LAMBDA_SCALE = 1.0f0
const CG_REL_TOL = 1.0e-6
const CG_MAXITER = 5_000
const COMPARISON_RESULTS_PATH = joinpath(@__DIR__, "comparison_results.csv")
const FEATURE_CACHE_PATH = joinpath(CHECKPOINT_DIR, "feature_cache.bson")

const IMAGENET_MEAN = (0.485f0, 0.456f0, 0.406f0)
const IMAGENET_STD = (0.229f0, 0.224f0, 0.225f0)

struct Config
    data_root::String
    class_folders::Vector{Pair{String, String}}
    num_classes::Int
    image_size::Tuple{Int, Int}
    batch_size::Int
    train_fraction::Float64
    seed::Int
    comparison_epochs::Int
    comparison_lr::Float32
    ridge_lambda_scale::Float32
    cg_rel_tol::Float64
    cg_maxiter::Int
    comparison_results_path::String
    feature_cache_path::String
end

function comparison_config()
    Config(
        DATA_ROOT,
        collect(CLASS_FOLDERS),
        NUM_CLASSES,
        IMAGE_SIZE,
        BATCH_SIZE,
        TRAIN_FRACTION,
        SEED,
        COMPARISON_EPOCHS,
        COMPARISON_LR,
        RIDGE_LAMBDA_SCALE,
        CG_REL_TOL,
        CG_MAXITER,
        COMPARISON_RESULTS_PATH,
        FEATURE_CACHE_PATH,
    )
end
