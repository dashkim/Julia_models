"""Train a Flux CNN classifier on COVID-19 chest X-rays.

Run from the repo root:

    julia --project=. optimized_models/run_training.jl

Overnight run with log file:

    nohup julia --project=. optimized_models/run_training.jl > training.log 2>&1 &

Monitor progress:

    tail -f training.log
"""

using Printf
using Random

try
    using Metal
catch err
    @debug "Metal.jl not available" exception=err
end

const SCRIPT_DIR = @__DIR__

include(joinpath(SCRIPT_DIR, "config.jl"))
include(joinpath(SCRIPT_DIR, "device.jl"))
include(joinpath(SCRIPT_DIR, "data.jl"))
include(joinpath(SCRIPT_DIR, "cnn_model.jl"))
include(joinpath(SCRIPT_DIR, "model.jl"))
include(joinpath(SCRIPT_DIR, "train.jl"))

function _verify_dataset!(cfg)
    if !isdir(cfg.data_root)
        error("""
        Dataset directory not found: $(cfg.data_root)

        Download the COVID-19 Radiography Database from Kaggle:
          https://www.kaggle.com/tawsifurrahman/covid19-radiography-database

        Extract it so the class folders live under:
          data/COVID-19_Radiography_Dataset/
            COVID/images/*.png
            Normal/images/*.png
            Lung_Opacity/images/*.png
            Viral Pneumonia/images/*.png
        """)
    end

    for (folder, _) in cfg.class_folders
        class_dir = joinpath(cfg.data_root, folder)
        if !isdir(class_dir)
            error("Missing class directory: $class_dir")
        end
        if isempty(_list_png_paths(class_dir))
            error("No PNG images found under: $class_dir")
        end
    end
end

function _run_cnn!(cfg, train_loader, val_loader, test_loader, class_names, class_weights)
    @info "Building CNN"
    model = build_cnn(cfg)
    model = model_to_device!(model)
    @info "Model parameters" count=count_parameters(model)

    @info "Training" epochs=cfg.epochs lr=cfg.learning_rate batch_size=cfg.batch_size
    result = train_cnn!(model, train_loader, val_loader, test_loader, cfg, class_weights)

    print_confusion_matrix(result.confusion, class_names)
    println("\nTest confusion matrix (rows=true, cols=predicted):")
    print_confusion_matrix(result.test_confusion, class_names)

    @printf("\nBest val accuracy: %.3f  macro-F1: %.3f\n", result.best_val_acc, result.best_val_f1)
    @printf("Best test accuracy: %.3f  macro-F1: %.3f\n", result.best_test_acc, result.best_test_f1)
    @printf("Best weights saved to: %s\n", result.checkpoint_path)
    @printf("Training log saved to: %s\n", result.log_path)
    if result.stopped_early
        @printf("Stopped early due to patience on validation accuracy.\n")
    else
        @printf("Finished all training epochs.\n")
    end

    return result
end

function _run_resnet!(cfg, train_loader, val_loader, class_names, class_weights)
    @info "Building ResNet-18"
    model, backbone, head = build_model(cfg)
    model = model_to_device!(model)
    backbone = model.layers[1]
    head = model.layers[2]

    @info "Training" head_epochs=cfg.head_epochs finetune_epochs=cfg.finetune_epochs
    result = train_transfer!(model, backbone, head, train_loader, val_loader, cfg, class_weights)

    print_confusion_matrix(result.confusion, class_names)

    @printf("\nHead phase best val accuracy: %.3f  macro-F1: %.3f\n", result.head_val_acc, result.head_val_f1)
    @printf("Final best val accuracy: %.3f  macro-F1: %.3f\n", result.best_val_acc, result.best_val_f1)
    @printf("Best weights saved to: %s\n", result.checkpoint_path)
    if result.stopped_early
        @printf("Stopped early due to patience on validation macro-F1.\n")
    else
        @printf("Finished all training epochs.\n")
    end

    return result
end

function main()
    cfg = default_config()
    _verify_dataset!(cfg)

    Random.seed!(cfg.seed)
    setup_device!()

    @info "Loading dataset (lazy, on-demand batches)" data_root=cfg.data_root image_size=cfg.image_size
    train_loader, val_loader, test_loader, class_names, class_weights, class_counts, train_samples, val_samples, test_samples = load_covid_dataset(cfg)
    @info "Classes" class_names
    @info "Split sizes" train=length(train_samples) val=length(val_samples) test=length(test_samples)
    @info "Train class counts" class_counts
    @info "Config" model=cfg.model_type normalization=cfg.normalization augmentation=cfg.use_augmentation

    if cfg.use_class_weights
        @info "Class weights" class_weights
    else
        class_weights = Float32[]
    end

    if cfg.model_type == :cnn
        return _run_cnn!(cfg, train_loader, val_loader, test_loader, class_names, class_weights)
    elseif cfg.model_type == :resnet
        return _run_resnet!(cfg, train_loader, val_loader, class_names, class_weights)
    else
        error("Unknown model_type: $(cfg.model_type). Use :cnn or :resnet.")
    end
end

if abspath(@__FILE__) == abspath(PROGRAM_FILE)
    main()
end
