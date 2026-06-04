"""Compare CG vs gradient descent vs direct solve on frozen ResNet-18 features."""

using Flux
using LinearAlgebra
using Optimisers
using Printf
using Random

const SCRIPT_DIR = @__DIR__

include(joinpath(SCRIPT_DIR, "config.jl"))
include(joinpath(SCRIPT_DIR, "data.jl"))
include(joinpath(SCRIPT_DIR, "model.jl"))
include(joinpath(SCRIPT_DIR, "features.jl"))
include(joinpath(SCRIPT_DIR, "comparison_io.jl"))
include(joinpath(SCRIPT_DIR, "cg_model.jl"))
include(joinpath(SCRIPT_DIR, "head_train.jl"))

function main()
    cfg = comparison_config()
    init_results_csv!(cfg.comparison_results_path)

    println("=== CG vs GD comparison (frozen ResNet-18) ===")
    println("Results: ", cfg.comparison_results_path, "\n")

    Random.seed!(cfg.seed)
    train_loader, val_loader, test_loader, class_names = load_covid_dataset(cfg)

    feature_extractor, classifier = build_resnet(cfg)
    Flux.testmode!(feature_extractor)

    t0 = time()
    Phi_raw, Y, = load_or_extract_features!(feature_extractor, train_loader, cfg)
    feat_seconds = time() - t0
    Phi_aug, feat_mean, feat_std, lambda_eff, cond_H = prepare_training_design(Phi_raw, Y, cfg)
    append_result_row!(cfg.comparison_results_path, metrics_row(;
        method="feature_extract", fit_seconds=round(feat_seconds; digits=4),
        cond_H=round(cond_H; digits=4), lambda_eff=round(lambda_eff; digits=4),
    ))
    @printf("Features: %.2fs  Phi_aug %s  cond(H)=%.1f\n\n", feat_seconds, size(Phi_aug), cond_H)

    t0 = time()
    cg_head, cg_iters, cg_residual = build_cg_head(
        Phi_aug, Y, lambda_eff, feat_mean, feat_std;
        rel_tol=cfg.cg_rel_tol, maxiter=cfg.cg_maxiter,
    )
    cg_seconds = time() - t0

    t0 = time()
    direct_head = build_direct_head(Phi_aug, Y, lambda_eff, feat_mean, feat_std)
    direct_seconds = time() - t0

    w_err = weight_relative_error(
        hcat(cg_head.W, reshape(cg_head.b, :, 1)),
        hcat(direct_head.W, reshape(direct_head.b, :, 1)),
    )
    cg_train, cg_val, cg_test = (
        evaluate_cg_head(feature_extractor, cg_head, train_loader, cfg.num_classes, lambda_eff),
        evaluate_cg_head(feature_extractor, cg_head, val_loader, cfg.num_classes, lambda_eff),
        evaluate_cg_head(feature_extractor, cg_head, test_loader, cfg.num_classes, lambda_eff),
    )
    log_split_metrics!(cfg.comparison_results_path, "cg", round(cg_seconds; digits=4), cg_train, cg_val, cg_test;
        cg_iterations=cg_iters, residual=round(cg_residual; digits=6),
        cond_H=round(cond_H; digits=4), lambda_eff=round(lambda_eff; digits=4),
        cg_weight_rel_err=round(w_err; digits=6),
    )
    @printf("CG: %.2fs  iters=%d  w_err=%.1e  test acc=%.3f\n", cg_seconds, cg_iters, w_err, cg_test.accuracy)

    direct_test = evaluate_cg_head(feature_extractor, direct_head, test_loader, cfg.num_classes, lambda_eff)
    log_split_metrics!(cfg.comparison_results_path, "direct", round(direct_seconds; digits=4), cg_train, cg_val, direct_test;
        cond_H=round(cond_H; digits=4), lambda_eff=round(lambda_eff; digits=4),
    )
    @printf("Direct: %.2fs  test acc=%.3f\n", direct_seconds, direct_test.accuracy)

    load_classifier_from_weights!(classifier, direct_head.W, direct_head.b)
    opt_state = Optimisers.setup(Adam(cfg.comparison_lr), classifier)
    t0 = time()
    train_loss, train_acc = train_head_mse_epoch!(
        feature_extractor, classifier, train_loader, opt_state,
        cfg.num_classes, lambda_eff, feat_mean, feat_std,
    )
    gd_seconds = time() - t0
    gd_train, gd_val, gd_test = (
        evaluate_mse_head(feature_extractor, classifier, train_loader, cfg.num_classes, lambda_eff, feat_mean, feat_std),
        evaluate_mse_head(feature_extractor, classifier, val_loader, cfg.num_classes, lambda_eff, feat_mean, feat_std),
        evaluate_mse_head(feature_extractor, classifier, test_loader, cfg.num_classes, lambda_eff, feat_mean, feat_std),
    )
    log_split_metrics!(cfg.comparison_results_path, "gd", round(gd_seconds; digits=4), gd_train, gd_val, gd_test;
        epoch=1, cond_H=round(cond_H; digits=4), lambda_eff=round(lambda_eff; digits=4),
    )
    @printf("GD: %.2fs  train mse=%.1f  test acc=%.3f\n", gd_seconds, train_loss, gd_test.accuracy)

    println("\nResults: ", cfg.comparison_results_path)
    print_confusion_matrix(gd_test.confusion, class_names)
end

main()
