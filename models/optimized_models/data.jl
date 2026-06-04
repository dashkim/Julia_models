"""Lazy loading and batching for COVID-19 chest X-ray classification."""

using FileIO
using Flux
using ImageTransformations: imresize, imrotate
using Images
using MLUtils
using Random

function _images_subdir(class_dir::String)
    images_dir = joinpath(class_dir, "images")
    return isdir(images_dir) ? images_dir : class_dir
end

function _list_png_paths(class_dir::String)
    root = _images_subdir(class_dir)
    paths = String[]
    for (root_dir, _, files) in walkdir(root)
        occursin(".ipynb_checkpoints", root_dir) && continue
        for file in files
            startswith(file, ".") && continue
            if endswith(lowercase(file), ".png")
                push!(paths, joinpath(root_dir, file))
            end
        end
    end
    sort!(paths)
    return paths
end

function _split_indices(n::Int, train_fraction::Float64, rng::AbstractRNG)
    perm = randperm(rng, n)
    n_train = clamp(floor(Int, train_fraction * n), 1, max(n - 1, 1))
    return perm[1:n_train], perm[(n_train + 1):end]
end

function _normalize_imagenet!(batch::Array{Float32, 4}, mean, std)
    h, w, c, n = size(batch)
    @inbounds for i in 1:n
        for ch in 1:c
            μ = mean[ch]
            σ = std[ch]
            for row in 1:h, col in 1:w
                batch[row, col, ch, i] = (batch[row, col, ch, i] - μ) / σ
            end
        end
    end
    return batch
end

function _apply_normalization!(batch::Array{Float32, 4}, cfg)
    if cfg.normalization == :imagenet
        return _normalize_imagenet!(batch, cfg.imagenet_mean, cfg.imagenet_std)
    end
    return batch
end

function _load_sample(path::String, image_size::Tuple{Int, Int}, cfg; augment::Bool=false, rng::AbstractRNG=Random.default_rng())
    img = load(path)
    gray = Gray.(img)
    resized = imresize(gray, image_size...)

    if augment && rand(rng) < 0.5
        resized = reverse(resized, dims=2)
    end
    if augment && rand(rng) < 0.3
        angle = rand(rng) * 10.0 - 5.0
        rotated = imrotate(resized, angle; fillvalue=Gray(0.0))
        resized = imresize(rotated, image_size...)
    end

    h, w = image_size
    single = reshape(Float32.(resized) ./ 255.0f0, h, w, 1, 1)
    rgb = repeat(single, outer=(1, 1, 3, 1))
    return _apply_normalization!(rgb, cfg)
end

function _collate_batch(samples, cfg; augment::Bool=false, rng::AbstractRNG=Random.default_rng())
    h, w = cfg.image_size
    batch = Array{Float32}(undef, h, w, 3, length(samples))
    labels = Vector{Int}(undef, length(samples))
    for (i, (path, class_idx)) in enumerate(samples)
        batch[:, :, :, i] .= _load_sample(path, cfg.image_size, cfg; augment=augment, rng=rng)
        labels[i] = class_idx
    end
    return batch, labels
end

function _compute_class_weights(train_labels::Vector{Int}, num_classes::Int)
    counts = zeros(Int, num_classes)
    for label in train_labels
        counts[label] += 1
    end
    total = sum(counts)
    weights = Float32[total / (num_classes * max(counts[c], 1)) for c in 1:num_classes]
    return weights, counts
end

"""
    load_covid_dataset(cfg)

Build lazy DataLoaders over (path, class_idx) tuples.

For the CNN path (train_fraction=0.6), splits are 60% train / 20% val / 20% test
per class, stratified by shuffling within each class.
"""
function load_covid_dataset(cfg)
    rng = MersenneTwister(cfg.seed)
    class_names = String[]
    train_samples = Vector{Tuple{String, Int}}()
    val_samples = Vector{Tuple{String, Int}}()
    test_samples = Vector{Tuple{String, Int}}()

    for (class_idx, (folder, display_name)) in enumerate(cfg.class_folders)
        class_dir = joinpath(cfg.data_root, folder)
        if !isdir(class_dir)
            error("Missing class directory: $class_dir")
        end

        paths = _list_png_paths(class_dir)
        if isempty(paths)
            error("No PNG images found under: $class_dir")
        end

        push!(class_names, display_name)
        train_idx, temp_idx = _split_indices(length(paths), cfg.train_fraction, rng)
        val_idx, test_idx = _split_indices(length(temp_idx), 0.5, rng)
        val_idx = temp_idx[val_idx]
        test_idx = temp_idx[test_idx]

        for i in train_idx
            push!(train_samples, (paths[i], class_idx))
        end
        for i in val_idx
            push!(val_samples, (paths[i], class_idx))
        end
        for i in test_idx
            push!(test_samples, (paths[i], class_idx))
        end
    end

    train_labels = [label for (_, label) in train_samples]
    class_weights, class_counts = _compute_class_weights(train_labels, cfg.num_classes)

    augment = cfg.use_augmentation
    train_loader = DataLoader(
        train_samples;
        batchsize=cfg.batch_size,
        shuffle=true,
        partial=false,
        collate=obs -> _collate_batch(obs, cfg; augment=augment, rng=rng),
    )
    val_loader = DataLoader(
        val_samples;
        batchsize=cfg.batch_size,
        shuffle=false,
        partial=false,
        collate=obs -> _collate_batch(obs, cfg; augment=false),
    )
    test_loader = DataLoader(
        test_samples;
        batchsize=cfg.batch_size,
        shuffle=false,
        partial=false,
        collate=obs -> _collate_batch(obs, cfg; augment=false),
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_names,
        class_weights,
        class_counts,
        train_samples,
        val_samples,
        test_samples,
    )
end
