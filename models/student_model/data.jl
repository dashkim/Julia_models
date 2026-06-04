"""Load student placement CSV and build batched loaders."""

using DelimitedFiles
using MLUtils
using Random
using Statistics

function _split_indices(n::Int, train_fraction::Float64, rng)
    perm = randperm(rng, n)
    n_train = floor(Int, train_fraction * n)
    return perm[1:n_train], perm[(n_train + 1):end]
end

function _collate_batch(samples)
    f = size(samples[1][1], 1)
    batch = Matrix{Float32}(undef, f, length(samples))
    labels = Vector{Int}(undef, length(samples))
    for (i, (x, y)) in enumerate(samples)
        batch[:, i] .= x
        labels[i] = y
    end
    return batch, labels
end

function load_student_dataset(cfg)
    rng = MersenneTwister(cfg.seed)
    data, headers_raw = readdlm(cfg.data_path, ',', Any; header=true)
    headers = [strip(string(h)) for h in vec(headers_raw)]
    col_index = Dict(h => i for (i, h) in enumerate(headers))
    feature_idx = [col_index[name] for name in cfg.feature_columns]
    target_idx = col_index["placement_status"]

    n = size(data, 1)
    X = Matrix{Float32}(undef, cfg.num_features, n)
    labels = Vector{Int}(undef, n)
    label_map = Dict(l => i for (i, l) in enumerate(cfg.class_labels))
    for i in 1:n
        for (j, c) in enumerate(feature_idx)
            X[j, i] = Float32(data[i, c])
        end
        labels[i] = label_map[strip(string(data[i, target_idx]))]
    end

    train_cols = Vector{Vector{Float32}}()
    val_cols = Vector{Vector{Float32}}()
    test_cols = Vector{Vector{Float32}}()
    train_labels, val_labels, test_labels = Int[], Int[], Int[]
    for class_idx in 1:cfg.num_classes
        mask = labels .== class_idx
        X_c = X[:, mask]
        train_idx, temp_idx = _split_indices(size(X_c, 2), cfg.train_fraction, rng)
        val_idx, test_idx = _split_indices(length(temp_idx), 0.5, rng)
        for i in train_idx
            push!(train_cols, vec(X_c[:, i])); push!(train_labels, class_idx)
        end
        for i in temp_idx[val_idx]
            push!(val_cols, vec(X_c[:, i])); push!(val_labels, class_idx)
        end
        for i in temp_idx[test_idx]
            push!(test_cols, vec(X_c[:, i])); push!(test_labels, class_idx)
        end
    end

    mu = vec(mean(hcat(train_cols...), dims=2))
    sigma = max.(vec(std(hcat(train_cols...), dims=2)), 1.0f-6)
    normalize(col) = (col .- mu) ./ sigma

    to_samples(cols, labs) = [(reshape(normalize(col), cfg.num_features, 1), lab) for (col, lab) in zip(cols, labs)]
    collate = _collate_batch
    train_loader = DataLoader(to_samples(train_cols, train_labels); batchsize=cfg.batch_size, shuffle=true, collate=collate)
    val_loader = DataLoader(to_samples(val_cols, val_labels); batchsize=cfg.batch_size, shuffle=false, collate=collate)
    test_loader = DataLoader(to_samples(test_cols, test_labels); batchsize=cfg.batch_size, shuffle=false, collate=collate)
    return train_loader, val_loader, test_loader, cfg.class_labels
end
