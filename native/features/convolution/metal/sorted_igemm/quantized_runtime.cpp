#include "features/convolution/metal/sorted_igemm/quantized_runtime.h"

#include <cstddef>
#include <string>
#include <stdexcept>

#include "platform/metal/capabilities.h"
#include "platform/metal/runtime_utils.h"

namespace mlx_lattice::backend::metal::conv::quantized::sorted_igemm {
namespace {

constexpr int kTileRows = 64;
constexpr int kTileChannels = 32;

#ifdef _METAL_
std::string kernel_name(QuantizedSparseConvShape shape) {
    return std::string("sparse_quantized_igemm_f16_b") +
           std::to_string(shape.bits) + "_cin" +
           std::to_string(shape.in_channels) + "_cout" +
           std::to_string(shape.out_channels);
}

int tile_channels(QuantizedSparseConvShape shape) {
    return shape.out_channels < kTileChannels ? shape.out_channels
                                              : kTileChannels;
}

#endif

} // namespace

bool is_preferred(
    QuantizedSparseConvShape shape,
    const mx::Stream& stream,
    const std::vector<mx::array>& inputs
) {
    auto supported_channels = [](int channels) {
        return channels == 16 || channels == 32 || channels == 64 ||
               channels == 128;
    };
    return inputs.size() == 12 && shape.n_kernels >= 1 &&
           shape.n_kernels <= 32 &&
           shape.storage_in_channels == shape.in_channels &&
           shape.group_size <= shape.in_channels &&
           supported_channels(shape.in_channels) &&
           supported_channels(shape.out_channels) &&
           inputs[0].dtype() == mx::float16 &&
           tensor_ops::capability_tier(stream) !=
               tensor_ops::CapabilityTier::unavailable;
}

void encode(
    QuantizedSparseConvShape shape,
    const mx::Stream& stream,
    const std::vector<mx::array>& inputs,
    mx::array& out
) {
#ifdef _METAL_
    if (!is_preferred(shape, stream, inputs)) {
        throw std::invalid_argument(
            "quantized implicit GEMM requires a sorted fp16 K<=32 problem "
            "with C_in and C_out in {16, 32, 64, 128}."
        );
    }
    auto sorted = make_temp<mx::float16_t>(
        static_cast<std::size_t>(shape.out_capacity) * shape.out_channels
    );
    auto library = lattice_library(stream);
    auto& encoder = command_encoder(stream);

    encoder.add_temporary(sorted);

    auto name = kernel_name(shape);
    auto contract = lattice_kernel(stream, name.c_str(), library);
    encoder.set_compute_pipeline_state(contract);
    bind_input_arrays(encoder, inputs, {0, 1, 2, 3, 9, 11});
    encoder.set_output_array(sorted, 6);
    set_bytes_range(encoder, 7, shape.out_capacity, shape.group_size);
    encoder.dispatch_threadgroups(
        MTL::Size(
            static_cast<size_t>(
                (shape.out_channels + tile_channels(shape) - 1) /
                tile_channels(shape)
            ),
            static_cast<size_t>(
                (shape.out_capacity + kTileRows - 1) / kTileRows
            ),
            1
        ),
        MTL::Size(128, 1, 1)
    );

    auto reorder =
        lattice_kernel(stream, "sparse_quantized_igemm_reorder_f16", library);
    encoder.set_compute_pipeline_state(reorder);
    encoder.set_input_array(sorted, 0);
    encoder.set_input_array(inputs[10], 1);
    encoder.set_output_array(out, 2);
    set_bytes_range(encoder, 3, shape.out_capacity, shape.out_channels);
    dispatch_1d(
        encoder,
        reorder,
        static_cast<size_t>(shape.out_capacity) * shape.out_channels
    );
#else
    (void)shape;
    (void)stream;
    (void)inputs;
    (void)out;
    throw std::runtime_error("Metal support is not available.");
#endif
}

} // namespace mlx_lattice::backend::metal::conv::quantized::sorted_igemm
