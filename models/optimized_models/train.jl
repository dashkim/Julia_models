"""Training loops for CNN and ResNet classifiers."""

using BSON
using BSON: @save
using Flux
using Flux.Losses: logitcrossentropy, logsoftmax
using Flux: gradient, onehotbatch, onecold
using Optimisers
using Printf

function weighted_batch_loss(logits, y::Vector{Int}, class_weights::Vector{Float32})
    nclasses = length(class_weights)
    y_oh = onehotbatch(y, 1:nclasses)
    log_probs = logsoftmax(logits; dims=1)
    weighted_targets = reshape(class_weights, nclasses, 1) .* y_oh
    return -sum(weighted_targets .* log_probs) / length(y)
end

function batch_loss_from_logits(logits, y::Vector{Int}, class_weights::Vector{Float32})
    nclasses = size(logits, 1)
    if isempty(class_weights)
        return logitcrossentropy(logits, onehotbatch(y, 1:nclasses))
    end
    return weighted_batch_loss(logits, y, class_weights)
end

function _update_confusion!(matrix, preds, targets)
    for (pred, target) in zip(preds, targets)
        matrix[target, pred] += 1
    end
    return matrix
end

function _macro_f1(confusion::Matrix{Int})
    num_classes = size(confusion, 1)
    f1s = Float64[]
    for c in 1:num_classes
        tp = confusion[c, c]
        fp = sum(confusion[:, c]) - tp
        fn = sum(confusion[c, :]) - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, eps())
        push!(f1s, f1)
    end
    return sum(f1s) / num_classes
end

function evaluate_model(model, loader, num_classes::Int, class_weights::Vector{Float32})
    loss_sum = 0.0
    correct = 0
    n_samples = 0
    confusion = zeros(Int, num_classes, num_classes)

    for (x, y) in loader
        x = to_device(x)
        logits = to_cpu(model(x))
        bs = length(y)
        loss_sum += batch_loss_from_logits(logits, y, class_weights) * bs
        preds = vec(onecold(logits))
        correct += count(==(true), preds .== y)
        n_samples += bs
        _update_confusion!(confusion, preds, y)
    end

    return (
        loss=loss_sum / n_samples,
        accuracy=correct / n_samples,
        macro_f1=_macro_f1(confusion),
        confusion=confusion,
    )
end

function evaluate(backbone, head, loader, num_classes::Int, class_weights::Vector{Float32})
    loss_sum = 0.0
    correct = 0
    n_samples = 0
    confusion = zeros(Int, num_classes, num_classes)

    for (x, y) in loader
        x = to_device(x)
        logits = to_cpu(head(backbone(x)))
        bs = length(y)
        loss_sum += batch_loss_from_logits(logits, y, class_weights) * bs
        preds = vec(onecold(logits))
        correct += count(==(true), preds .== y)
        n_samples += bs
        _update_confusion!(confusion, preds, y)
    end

    return (
        loss=loss_sum / n_samples,
        accuracy=correct / n_samples,
        macro_f1=_macro_f1(confusion),
        confusion=confusion,
    )
end

function _train_cnn_epoch!(model, train_loader, opt_state, class_weights::Vector{Float32})
    train_loss_sum = 0.0
    train_correct = 0
    train_count = 0

    for (x, y) in train_loader
        x = to_device(x)
        gs = gradient(model) do m
            batch_loss_from_logits(m(x), y, class_weights)
        end
        Optimisers.update!(opt_state, model, gs[1])

        logits = to_cpu(model(x))
        bs = length(y)
        train_loss_sum += batch_loss_from_logits(logits, y, class_weights) * bs
        preds = vec(onecold(logits))
        train_correct += count(==(true), preds .== y)
        train_count += bs
    end

    return train_loss_sum / train_count, train_correct / train_count
end

function _train_head_epoch!(backbone, head, train_loader, opt_state, class_weights::Vector{Float32})
    train_loss_sum = 0.0
    train_correct = 0
    train_count = 0

    for (x, y) in train_loader
        x = to_device(x)
        features = backbone(x)
        gs = gradient(head) do h
            batch_loss_from_logits(h(features), y, class_weights)
        end
        Optimisers.update!(opt_state, head, gs[1])

        logits = to_cpu(head(features))
        bs = length(y)
        train_loss_sum += batch_loss_from_logits(logits, y, class_weights) * bs
        preds = vec(onecold(logits))
        train_correct += count(==(true), preds .== y)
        train_count += bs
    end

    return train_loss_sum / train_count, train_correct / train_count
end

function _train_full_epoch!(model, train_loader, opt_state, class_weights::Vector{Float32})
    train_loss_sum = 0.0
    train_correct = 0
    train_count = 0

    for (x, y) in train_loader
        x = to_device(x)
        gs = gradient(model) do m
            batch_loss_from_logits(m(x), y, class_weights)
        end
        Optimisers.update!(opt_state, model, gs[1])

        logits = to_cpu(model(x))
        bs = length(y)
        train_loss_sum += batch_loss_from_logits(logits, y, class_weights) * bs
        preds = vec(onecold(logits))
        train_correct += count(==(true), preds .== y)
        train_count += bs
    end

    return train_loss_sum / train_count, train_correct / train_count
end

function _append_training_log!(log_path::String, epoch, train_loss, train_acc, val_loss, val_acc, test_loss, test_acc)
    if !isfile(log_path)
        open(log_path, "w") do io
            println(io, "epoch,train_loss,train_acc,val_loss,val_acc,test_loss,test_acc")
        end
    end
    open(log_path, "a") do io
        println(io, "$epoch,$train_loss,$train_acc,$val_loss,$val_acc,$test_loss,$test_acc")
    end
end

function train_cnn!(model, train_loader, val_loader, test_loader, cfg, class_weights::Vector{Float32})
    mkpath(cfg.checkpoint_dir)
    checkpoint_path = joinpath(cfg.checkpoint_dir, "best_model.bson")
    log_path = joinpath(dirname(cfg.checkpoint_dir), "training_log.csv")

    opt_state = Optimisers.setup(Adam(cfg.learning_rate), model)
    best_val_acc = -Inf
    best_model_state = nothing
    patience_left = cfg.early_stop_patience
    stopped_early = false

    isfile(log_path) && rm(log_path)

    @info "Training CNN" epochs=cfg.epochs lr=cfg.learning_rate device=device_name()

    for epoch in 1:cfg.epochs
        train_loss, train_acc = _train_cnn_epoch!(model, train_loader, opt_state, class_weights)
        val_metrics = evaluate_model(model, val_loader, cfg.num_classes, class_weights)
        test_metrics = evaluate_model(model, test_loader, cfg.num_classes, class_weights)

        _append_training_log!(
            log_path,
            epoch,
            train_loss,
            train_acc,
            val_metrics.loss,
            val_metrics.accuracy,
            test_metrics.loss,
            test_metrics.accuracy,
        )

        @printf(
            "epoch %02d/%02d  train loss %.4f  acc %.3f  val loss %.4f  acc %.3f  test acc %.3f\n",
            epoch,
            cfg.epochs,
            train_loss,
            train_acc,
            val_metrics.loss,
            val_metrics.accuracy,
            test_metrics.accuracy,
        )

        if val_metrics.accuracy > best_val_acc
            best_val_acc = val_metrics.accuracy
            best_model_state = Flux.state(model)
            patience_left = cfg.early_stop_patience
            @printf("  saved best model (val acc %.3f)\n", best_val_acc)
        else
            patience_left -= 1
            if patience_left <= 0
                @printf("  early stop: no val accuracy improvement for %d epochs\n", cfg.early_stop_patience)
                stopped_early = true
                break
            end
        end
    end

    if best_model_state !== nothing
        Flux.loadmodel!(model, best_model_state)
    end

    @save checkpoint_path model=Flux.state(model)

    val_metrics = evaluate_model(model, val_loader, cfg.num_classes, class_weights)
    test_metrics = evaluate_model(model, test_loader, cfg.num_classes, class_weights)

    return (
        best_val_acc=best_val_acc,
        best_val_f1=val_metrics.macro_f1,
        best_test_acc=test_metrics.accuracy,
        best_test_f1=test_metrics.macro_f1,
        checkpoint_path=checkpoint_path,
        log_path=log_path,
        stopped_early=stopped_early,
        confusion=val_metrics.confusion,
        test_confusion=test_metrics.confusion,
    )
end

function _train_head_phase!(
    backbone,
    head,
    train_loader,
    val_loader,
    cfg,
    class_weights::Vector{Float32},
)
    opt_state = Optimisers.setup(Adam(cfg.learning_rate_head), head)
    best_val_f1 = -Inf
    best_val_acc = -Inf
    best_head_state = nothing
    patience_left = cfg.early_stop_patience
    stopped_early = false

    for epoch in 1:cfg.head_epochs
        train_loss, train_acc = _train_head_epoch!(backbone, head, train_loader, opt_state, class_weights)
        val_metrics = evaluate(backbone, head, val_loader, cfg.num_classes, class_weights)

        @printf(
            "head epoch %02d/%02d  train loss %.4f  acc %.3f  val loss %.4f  acc %.3f  macro-F1 %.3f\n",
            epoch,
            cfg.head_epochs,
            train_loss,
            train_acc,
            val_metrics.loss,
            val_metrics.accuracy,
            val_metrics.macro_f1,
        )

        if val_metrics.macro_f1 > best_val_f1
            best_val_f1 = val_metrics.macro_f1
            best_val_acc = val_metrics.accuracy
            best_head_state = Flux.state(head)
            patience_left = cfg.early_stop_patience
            @printf("  saved best head (val acc %.3f, macro-F1 %.3f)\n", best_val_acc, best_val_f1)
        else
            patience_left -= 1
            if patience_left <= 0
                @printf("  early stop: no val macro-F1 improvement for %d epochs\n", cfg.early_stop_patience)
                stopped_early = true
                break
            end
        end
    end

    if best_head_state !== nothing
        Flux.loadmodel!(head, best_head_state)
    end

    return (
        best_val_acc=best_val_acc,
        best_val_f1=best_val_f1,
        stopped_early=stopped_early,
    )
end

function _train_finetune_phase!(
    model,
    backbone,
    head,
    train_loader,
    val_loader,
    cfg,
    class_weights::Vector{Float32},
)
    opt_state = Optimisers.setup(Adam(cfg.learning_rate_finetune), model)
    best_val_f1 = -Inf
    best_val_acc = -Inf
    best_model_state = nothing
    patience_left = cfg.early_stop_patience
    stopped_early = false

    for epoch in 1:cfg.finetune_epochs
        train_loss, train_acc = _train_full_epoch!(model, train_loader, opt_state, class_weights)
        val_metrics = evaluate(backbone, head, val_loader, cfg.num_classes, class_weights)

        @printf(
            "finetune epoch %02d/%02d  train loss %.4f  acc %.3f  val loss %.4f  acc %.3f  macro-F1 %.3f\n",
            epoch,
            cfg.finetune_epochs,
            train_loss,
            train_acc,
            val_metrics.loss,
            val_metrics.accuracy,
            val_metrics.macro_f1,
        )

        if val_metrics.macro_f1 > best_val_f1
            best_val_f1 = val_metrics.macro_f1
            best_val_acc = val_metrics.accuracy
            best_model_state = Flux.state(model)
            patience_left = cfg.early_stop_patience
            @printf("  saved best model (val acc %.3f, macro-F1 %.3f)\n", best_val_acc, best_val_f1)
        else
            patience_left -= 1
            if patience_left <= 0
                @printf("  early stop: no val macro-F1 improvement for %d epochs\n", cfg.early_stop_patience)
                stopped_early = true
                break
            end
        end
    end

    if best_model_state !== nothing
        Flux.loadmodel!(model, best_model_state)
    end

    return (
        best_val_acc=best_val_acc,
        best_val_f1=best_val_f1,
        stopped_early=stopped_early,
    )
end

function train_transfer!(
    model,
    backbone,
    head,
    train_loader,
    val_loader,
    cfg,
    class_weights::Vector{Float32},
)
    mkpath(cfg.checkpoint_dir)
    checkpoint_path = joinpath(cfg.checkpoint_dir, "best_model.bson")

    @info "Phase 1: training classifier head" epochs=cfg.head_epochs lr=cfg.learning_rate_head device=device_name()
    head_result = _train_head_phase!(backbone, head, train_loader, val_loader, cfg, class_weights)

    @info "Phase 2: fine-tuning full model" epochs=cfg.finetune_epochs lr=cfg.learning_rate_finetune device=device_name()
    finetune_result = _train_finetune_phase!(
        model,
        backbone,
        head,
        train_loader,
        val_loader,
        cfg,
        class_weights,
    )

    @save checkpoint_path model=Flux.state(model)

    final_metrics = evaluate(backbone, head, val_loader, cfg.num_classes, class_weights)

    return (
        best_val_acc=finetune_result.best_val_acc,
        best_val_f1=finetune_result.best_val_f1,
        head_val_acc=head_result.best_val_acc,
        head_val_f1=head_result.best_val_f1,
        checkpoint_path=checkpoint_path,
        stopped_early=head_result.stopped_early || finetune_result.stopped_early,
        confusion=final_metrics.confusion,
    )
end

function print_confusion_matrix(confusion::Matrix{Int}, class_names::Vector{String})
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

    println("\nPer-class recall:")
    for (i, name) in enumerate(class_names)
        total = sum(confusion[i, :])
        recall = total > 0 ? confusion[i, i] / total : 0.0
        @printf("  %-20s recall %.3f (%d/%d)\n", name, recall, confusion[i, i], total)
    end
end
