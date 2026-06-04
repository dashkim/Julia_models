"""Metal GPU helpers for Dense MLP (optional; falls back to CPU)."""

using Flux

mutable struct DeviceContext
    use_gpu::Bool
    name::String
end

const DEVICE = Ref(DeviceContext(false, "CPU"))

function setup_device!()
    use_gpu = false
    if isdefined(Main, :Metal) && Metal.functional()
        try
            _ = gpu(Chain(Dense(4 => 2))(gpu(randn(Float32, 4, 1))))
            use_gpu = true
        catch
        end
    end
    DEVICE[] = DeviceContext(use_gpu, use_gpu ? "Metal" : "CPU")
    @info "Using $(DEVICE[].name)"
    return DEVICE[]
end

using_gpu() = DEVICE[].use_gpu
device_name() = DEVICE[].name
to_device(x) = using_gpu() ? gpu(x) : x
to_cpu(x) = using_gpu() ? cpu(x) : x
model_to_device!(m) = to_device(m)
