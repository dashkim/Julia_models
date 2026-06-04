"""Apple Metal GPU helpers with CPU fallback."""

using Flux

mutable struct DeviceContext
    use_gpu::Bool
    name::String
end

const DEVICE = Ref{DeviceContext}(DeviceContext(false, "CPU"))

function _metal_available()
    return isdefined(Main, :Metal) && Metal.functional()
end

function _gpu_conv_works()
    test_model = Chain(
        Conv((3, 3), 3 => 8, pad=SamePad()),
        relu,
    )
    test_model = gpu(test_model)
    test_x = gpu(randn(Float32, 16, 16, 3, 2))
    test_y = test_model(test_x)
    _ = Array(test_y)
    return true
end

function setup_device!()
    if _metal_available()
        try
            if _gpu_conv_works()
                Metal.versioninfo()
                DEVICE[] = DeviceContext(true, "Metal (Apple GPU)")
                @info "Using GPU" device=DEVICE[].name
                return DEVICE[]
            end
            @warn "Metal GPU detected but Flux conv is not functional; using CPU"
        catch err
            @warn "Metal GPU probe failed; using CPU" exception=err
        end
    elseif isdefined(Main, :Metal)
        @warn "Metal.jl loaded but GPU is not functional; using CPU"
    end
    DEVICE[] = DeviceContext(false, "CPU")
    @info "Using CPU"
    return DEVICE[]
end

using_gpu() = DEVICE[].use_gpu
device_name() = DEVICE[].name

function to_device(x)
    if using_gpu()
        return gpu(x)
    end
    return x
end

function to_cpu(x)
    if using_gpu()
        return cpu(x)
    end
    return x
end

function model_to_device!(model)
    return to_device(model)
end
