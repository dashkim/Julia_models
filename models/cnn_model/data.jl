"""Image loading and batching for COVID-19 chest X-rays."""

using FileIO
using Flux
using ImageTransformations: imresize
using Images
using MLUtils
using Random

function _list_png_paths(class_dir::String)
    root = isdir(joinpath(class_dir, "images")) ? joinpath(class_dir, "images") : class_dir
    paths = String[]
    for (dir, _, files) in walkdir(root)
        for file in files
            endswith(lowercase(file), ".png") && push!(paths, joinpath(dir, file))
        end
    end
    return sort!(paths)
end

function _split_indices(n::Int, train_fraction::Float64, rng::AbstractRNG)
    perm = randperm(rng, n)
    n_train = floor(Int, train_fraction * n)
    return perm[1:n_train], perm[(n_train + 1):end]
end

function _load_sample(path::String, image_size::Tuple{Int, Int})
    gray = Gray.(load(path))
    resized = imresize(gray, image_size...)
    h, w = image_size
    rgb = repeat(reshape(Float32.(resized) ./ 255.0f0, h, w, 1, 1), outer=(1, 1, 3, 1))
    for ch in 1:3
        μ, σ = IMAGENET_MEAN[ch], IMAGENET_STD[ch]
        @. rgb[:, :, ch, 1] = (rgb[:, :, ch, 1] - μ) / σ
    end
    return rgb
end

function _collate_batch(samples, image_size::Tuple{Int, Int})
    h, w = image_size
    batch = Array{Float32}(undef, h, w, 3, length(samples))
    labels = Vector{Int}(undef, length(samples))
    for (i, (path, class_idx)) in enumerate(samples)
        batch[:, :, :, i] .= _load_sample(path, image_size)
        labels[i] = class_idx
    end
    return batch, labels
end

function load_covid_dataset(cfg)
    rng = MersenneTwister(cfg.seed)
    class_names = String[]
    train_samples = Tuple{String, Int}[]
    val_samples = Tuple{String, Int}[]
    test_samples = Tuple{String, Int}[]

    for (class_idx, (folder, display_name)) in enumerate(cfg.class_folders)
        paths = _list_png_paths(joinpath(cfg.data_root, folder))
        push!(class_names, display_name)
        train_idx, temp_idx = _split_indices(length(paths), cfg.train_fraction, rng)
        val_idx, test_idx = _split_indices(length(temp_idx), 0.5, rng)
        for i in train_idx
            push!(train_samples, (paths[i], class_idx))
        end
        for i in temp_idx[val_idx]
            push!(val_samples, (paths[i], class_idx))
        end
        for i in temp_idx[test_idx]
            push!(test_samples, (paths[i], class_idx))
        end
    end

    collate = obs -> _collate_batch(obs, cfg.image_size)
    train_loader = DataLoader(train_samples; batchsize=cfg.batch_size, shuffle=true, collate=collate)
    val_loader = DataLoader(val_samples; batchsize=cfg.batch_size, shuffle=false, collate=collate)
    test_loader = DataLoader(test_samples; batchsize=cfg.batch_size, shuffle=false, collate=collate)
    return train_loader, val_loader, test_loader, class_names
end
