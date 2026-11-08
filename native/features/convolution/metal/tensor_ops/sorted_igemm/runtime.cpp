#include "features/convolution/metal/tensor_ops/sorted_igemm/runtime.h"

#include <string>
#include <stdexcept>

#include "foundation/array_utils.h"
#include "platform/metal/capabilities.h"
#include "platform/metal/runtime_utils.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#endif

namespace mlx_lattice::backend::metal::tensor_ops::conv::sorted_igemm {
namespace {} // namespace

bool supports(SparseConvShape shape, const std::vector<mx::array>& inputs) {
    auto supported_channels = [](int channels) {
        return channels == 16 || channels == 32 || channels == 64 ||
               channels == 128;
    };
    auto supported_dtype =
        (inputs[0].dtype() == mx::float16 &&
         inputs[1].dtype() == mx::float16) ||
        (inputs[0].dtype() == mx::float32 &&
         inputs[1].dtype() == mx::float32);
    return supported_dtype && inputs[2].dtype() == mx::int32 &&
           inputs[3].dtype() == mx::int32 && inputs[4].dtype() == mx::int32 &&
           inputs[5].dtype() == mx::int32 && shape.weight_layout == 0 &&
           supported_channels(shape.in_channels) &&
           supported_channels(shape.out_channels) &&
           shape.n_kernels >= 1 && shape.n_kernels <= 32 &&
           inputs[1].ndim() == 3 && stride_i32(inputs[0], 1) == 1 &&
           stride_i32(inputs[1], 2) == 1 &&
           stride_i32(inputs[1], 1) == shape.out_channels &&
           stride_i32(inputs[1], 0) == shape.in_channels * shape.out_channels;
}

std::string kernel_name(
    SparseConvShape shape,
    int tile_rows,
    bool f32_input,
    bool fp32_acc
) {
    return std::string("row_stationary_tensor_coop_") +
           (f32_input ? "f32in_f32acc"
                      : (fp32_acc ? "f16in_f32acc" : "f16in_f16acc")) +
           "_sorted_ci" +
           std::to_string(shape.in_channels) + "_co" +
           std::to_string(shape.out_channels) + "_m" +
           std::to_string(tile_rows);
}

bool is_preferred(
    SparseConvShape shape,
    const std::vector<mx::array>& inputs,
    const mx::Stream& stream
) {
    return supports(shape, inputs) && has_neural_acceleration(stream);
}

void encode(
    SparseConvShape shape,
    const mx::Stream& stream,
    const std::vector<mx::array>& inputs,
    mx::array& out
) {
#ifdef _METAL_
    if (!is_preferred(shape, inputs, stream)) {
        throw std::invalid_argument(
            "sorted implicit GEMM conv requires contiguous fp16/fp32 mapped "
            "weights, K<=32, matching feature/weight dtypes, and channels in "
            "{16, 32, 64, 128} on "
            "neural-accelerator Metal devices."
        );
    }

    auto library = lattice_library(stream);
    auto& encoder = command_encoder(stream);
    auto f32_input = inputs[0].dtype() == mx::float32;
    // FP32 C128 tiles otherwise exhaust threadgroup/register capacity;
    // keep them on the 32-row cooperative tile.
    auto tile_rows = (
        (f32_input && (shape.in_channels == 128 ||
                       shape.out_channels == 128)) ||
        (shape.out_capacity < 4096 && shape.in_channels <= 64 &&
         shape.out_channels <= 64)
    )
                         ? 32
                         : 64;
    auto fp32_acc =
        f32_input || shape.in_channels == 16 || shape.out_channels == 16;
    auto name = kernel_name(shape, tile_rows, f32_input, fp32_acc);
    auto kernel = lattice_kernel(stream, name.c_str(), library);
    encoder.set_compute_pipeline_state(kernel);
    bind_input_arrays(encoder, inputs, {0, 1, 3, 4, 5});
    encoder.set_output_array(out, 5);
    set_bytes_range(encoder, 6, shape.out_capacity, shape.store_sorted);
    auto groups =
        static_cast<size_t>((shape.out_capacity + tile_rows - 1) / tile_rows);
    encoder.dispatch_threadgroups(
        MTL::Size(groups, 1, 1), MTL::Size(128, 1, 1)
    );
#else
    (void)shape;
    (void)stream;
    (void)inputs;
    (void)out;
    throw std::runtime_error("Metal support is not available.");
#endif
}

} // namespace mlx_lattice::backend::metal::tensor_ops::conv::sorted_igemm
