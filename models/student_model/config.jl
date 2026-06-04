"""Hyperparameters for student placement CG vs GD comparison."""

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
const DATA_PATH = joinpath(REPO_ROOT, "data", "student_dataset_10000_rows.csv")
const CHECKPOINT_DIR = joinpath(@__DIR__, "checkpoints")

const FEATURE_COLUMNS = (
    "study_hours", "attendance", "sleep_hours",
    "internet_usage", "assignments_completed", "previous_score",
)
const CLASS_LABELS = ("Placed", "Not Placed")
const NUM_FEATURES = length(FEATURE_COLUMNS)
const NUM_CLASSES = length(CLASS_LABELS)

const HIDDEN1 = 64
const HIDDEN2 = 32
const BATCH_SIZE = 256
const TRAIN_FRACTION = 0.6
const SEED = 42

const COMPARISON_EPOCHS = 1
const COMPARISON_LR = 1.0f-4
const RIDGE_LAMBDA_SCALE = 1.0f0
const CG_REL_TOL = 1.0e-6
const CG_MAXITER = 5_000
const COMPARISON_RESULTS_PATH = joinpath(@__DIR__, "comparison_results.csv")
const FEATURE_CACHE_PATH = joinpath(CHECKPOINT_DIR, "feature_cache.bson")

struct Config
    data_path::String
    feature_columns::Vector{String}
    class_labels::Vector{String}
    num_features::Int
    num_classes::Int
    hidden1::Int
    hidden2::Int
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

function default_config()
    Config(
        DATA_PATH, collect(FEATURE_COLUMNS), collect(CLASS_LABELS),
        NUM_FEATURES, NUM_CLASSES, HIDDEN1, HIDDEN2,
        BATCH_SIZE, TRAIN_FRACTION, SEED,
        COMPARISON_EPOCHS, COMPARISON_LR, RIDGE_LAMBDA_SCALE,
        CG_REL_TOL, CG_MAXITER,
        COMPARISON_RESULTS_PATH, FEATURE_CACHE_PATH,
    )
end
