#include "features/convolution/metal/runtime.h"

#include <algorithm>
#include <stdexcept>

#include "foundation/array_utils.h"
#include "platform/metal/runtime_utils.h"

namespace mlx_lattice::backend::metal::conv {

void eval_normalization_denominator(
    const mx::Stream& stream,
    const std::vector<mx::array>& inputs,
    std::vector<mx::array>& outputs
) {
#ifdef _METAL_
    auto& out = outputs[0];
    backend::allocate(out);

    const auto rows = static_cast<int>(inputs[1].shape(0));
    const auto kernels = static_cast<int>(inputs[0].shape(0));
    const auto in_channels = static_cast<int>(inputs[0].shape(1));
    const auto out_channels = static_cast<int>(inputs[0].shape(2));
    constexpr int rows_per_shard = 64;
    const auto shards =
        std::max(1, (rows + rows_per_shard - 1) / rows_per_shard);

    auto library = lattice_library(stream);
    auto& encoder = command_encoder(stream);
    auto kernel = lattice_kernel(
        stream, "sparse_conv_normalization_denominator_f16", library
    );
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(inputs[0], 0);
    encoder.set_input_array(inputs[1], 1);
    encoder.set_input_array(inputs[2], 2);
    encoder.set_output_array(out, 3);
    set_bytes_range(
        encoder, 4, rows, kernels, in_channels, out_channels, shards
    );
    dispatch_1d(
        encoder,
        kernel,
        static_cast<size_t>(shards) * static_cast<size_t>(out_channels)
    );
#else
    (void)stream;
    (void)inputs;
    (void)outputs;
    throw std::runtime_error("Metal support is not available.");
#endif
}

} // namespace mlx_lattice::backend::metal::conv
