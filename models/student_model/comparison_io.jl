"""CSV output and evaluation metrics."""

using Printf

const RESULT_HEADER = join([
    "method", "fit_seconds", "epoch", "cg_iterations", "residual", "cond_H",
    "lambda_eff", "cg_weight_rel_err", "train_acc", "val_acc", "test_acc",
    "train_mse", "val_mse", "test_mse", "macro_f1_test",
], ",")

function init_results_csv!(path)
    open(path, "w") do io
        println(io, RESULT_HEADER)
    end
end

function append_result_row!(path, row)
    open(path, "a") do io
        println(io, join([
            row.method, row.fit_seconds, row.epoch, row.cg_iterations, row.residual,
            row.cond_H, row.lambda_eff, row.cg_weight_rel_err,
            row.train_acc, row.val_acc, row.test_acc,
            row.train_mse, row.val_mse, row.test_mse, row.macro_f1_test,
        ], ","))
    end
end

function metrics_row(;
    method, fit_seconds,
    epoch="", cg_iterations="", residual="", cond_H="", lambda_eff="", cg_weight_rel_err="",
    train_acc="", val_acc="", test_acc="",
    train_mse="", val_mse="", test_mse="", macro_f1_test="",
)
    return (
        method=method, fit_seconds=fit_seconds, epoch=epoch,
        cg_iterations=cg_iterations, residual=residual, cond_H=cond_H,
        lambda_eff=lambda_eff, cg_weight_rel_err=cg_weight_rel_err,
        train_acc=train_acc, val_acc=val_acc, test_acc=test_acc,
        train_mse=train_mse, val_mse=val_mse, test_mse=test_mse,
        macro_f1_test=macro_f1_test,
    )
end

function log_split_metrics!(path, method, fit_seconds, train_m, val_m, test_m; kwargs...)
    append_result_row!(path, metrics_row(;
        method=method, fit_seconds=fit_seconds,
        train_acc=round(train_m.accuracy; digits=4),
        val_acc=round(val_m.accuracy; digits=4),
        test_acc=round(test_m.accuracy; digits=4),
        train_mse=round(train_m.loss; digits=6),
        val_mse=round(val_m.loss; digits=6),
        test_mse=round(test_m.loss; digits=6),
        macro_f1_test=round(test_m.macro_f1; digits=4),
        kwargs...,
    ))
end

function macro_f1(confusion::Matrix{Int})
    f1s = Float64[]
    for c in 1:size(confusion, 1)
        tp = confusion[c, c]
        fp = sum(confusion[:, c]) - tp
        fn = sum(confusion[c, :]) - tp
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        push!(f1s, 2 * p * r / max(p + r, eps()))
    end
    return sum(f1s) / length(f1s)
end

function print_confusion_matrix(confusion, class_names)
    println("\nConfusion matrix (rows=true, cols=predicted):")
    print("           ")
    for name in class_names
        @printf("%14s", name[1:min(end, 14)])
    end
    println()
    for (i, name) in enumerate(class_names)
        @printf("%10s ", name[1:min(end, 10)])
        for j in 1:size(confusion, 2)
            @printf("%14d", confusion[i, j])
        end
        println()
    end
end

function print_timing_summary(;
    device, using_gpu, feat_seconds, cg_seconds, cg_iters, cg_residual, w_err,
    direct_seconds, gd_seconds, gd_w_err,
)
    println("\n--- Timing ---")
    @printf("device=%s  feature_extract=%.2fs  cg=%.2fs (%d iters)  direct=%.2fs  gd=%.2fs\n",
        device, feat_seconds, cg_seconds, cg_iters, direct_seconds, gd_seconds)
    @printf("CG residual=%.2e  ||W_cg-W_direct||/||W_direct||=%.2e\n", cg_residual, w_err)
    @printf("||W_gd-W_direct||/||W_direct||=%.2e  gd/cg=%.1fx\n", gd_w_err, gd_seconds / max(cg_seconds, 1e-6))
    using_gpu || println("(CPU — Metal unavailable)")
end
