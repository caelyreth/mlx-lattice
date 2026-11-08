#include "features/convolution/metal/tensor_ops/quantized_forward/runtime.h"

#include <cstddef>
#include <string>
#include <stdexcept>

#include "platform/metal/capabilities.h"
#include "platform/metal/runtime_utils.h"

namespace mlx_lattice::backend::metal::conv::quantized::tensor_ops {
namespace {

constexpr int kTileRows = 64;
constexpr int kTileChannels = 32;

#ifdef _METAL_
std::string kernel_name(QuantizedSparseConvShape shape) {
    return std::string("sparse_quantized_tensor_f16_cin") +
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
    return inputs.size() == 12 && inputs[0].dtype() == mx::float16 &&
           shape.n_kernels >= 1 && shape.n_kernels <= 32 &&
           shape.storage_in_channels == shape.in_channels &&
           shape.group_size == shape.in_channels &&
           supported_channels(shape.in_channels) &&
           supported_channels(shape.out_channels) &&
           ::mlx_lattice::backend::metal::tensor_ops::has_neural_acceleration(
               stream
           );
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
            "quantized tensor contraction requires a sorted fp16 K<=32 "
            "problem with C_in and C_out in {16, 32, 64, 128} and "
            "per-channel-group weights."
        );
    }
    auto library = lattice_library(stream);
    auto& encoder = command_encoder(stream);
    auto dequantized_weights = make_temp<mx::float16_t>(
        static_cast<std::size_t>(shape.n_kernels) * shape.in_channels *
        shape.out_channels
    );
    encoder.add_temporary(dequantized_weights);
    auto dequantize = lattice_kernel(
        stream,
        shape.bits == 4 ? "sparse_quantized_dequantize_f16_b4"
                        : "sparse_quantized_dequantize_f16_b8",
        library
    );
    encoder.set_compute_pipeline_state(dequantize);
    bind_input_arrays(encoder, inputs, {1, 2, 3});
    encoder.set_output_array(dequantized_weights, 3);
    set_bytes_range(
        encoder,
        4,
        shape.n_kernels,
        shape.in_channels,
        shape.out_channels,
        shape.group_size
    );
    dispatch_1d(
        encoder,
        dequantize,
        static_cast<size_t>(shape.n_kernels) * shape.in_channels *
            shape.out_channels
    );

    auto name = kernel_name(shape);
    auto tensor_contract = lattice_kernel(stream, name.c_str(), library);
    encoder.set_compute_pipeline_state(tensor_contract);
    encoder.set_input_array(inputs[0], 0);
    encoder.set_input_array(dequantized_weights, 1);
    bind_input_arrays(encoder, inputs, {9, 11, 10}, 2);
    encoder.set_output_array(out, 5);
    set_bytes_range(encoder, 6, shape.out_capacity);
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
#else
    (void)shape;
    (void)stream;
    (void)inputs;
    (void)out;
    throw std::runtime_error("Metal support is not available.");
#endif
}

} // namespace mlx_lattice::backend::metal::conv::quantized::tensor_ops
