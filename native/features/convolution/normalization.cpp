#include "features/convolution/api.h"

#include <memory>
#include <stdexcept>
#include <typeinfo>
#include <vector>

#include "features/convolution/metal/runtime.h"
#include "foundation/array_utils.h"
#include "mlx/device.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mlx_lattice {
namespace {

struct NormalizationDenominatorShape {
    int rows;
    int kernels;
    int in_channels;
    int out_channels;
};

mx::array make_sparse_conv_normalization_denominator(
    const mx::array& weights,
    const mx::array& kernel_ids,
    const mx::array& counts,
    const mx::array& row_offsets
);

class SparseConvNormalizationDenominator final : public mx::Primitive {
  public:
    SparseConvNormalizationDenominator(
        mx::Stream stream,
        NormalizationDenominatorShape shape
    )
        : mx::Primitive(stream), shape_(shape) {}

    void eval_cpu(
        const std::vector<mx::array>& inputs,
        std::vector<mx::array>& outputs
    ) override {
        (void)inputs;
        (void)outputs;
        throw std::runtime_error(
            "sparse normalization denominator is Metal-only."
        );
    }

    void eval_gpu(
        const std::vector<mx::array>& inputs,
        std::vector<mx::array>& outputs
    ) override {
        backend::metal::conv::eval_normalization_denominator(
            stream(), inputs, outputs
        );
    }

    const char* name() const override {
        return "lattice::SparseConvNormalizationDenominator";
    }

    std::vector<mx::array>
    jvp(const std::vector<mx::array>& primals,
        const std::vector<mx::array>& tangents,
        const std::vector<int>& argnums) override {
        for (int index = 0; index < static_cast<int>(argnums.size()); ++index) {
            if (argnums[index] == 0) {
                return {make_sparse_conv_normalization_denominator(
                    tangents[index], primals[1], primals[2], primals[3]
                )};
            }
        }
        return {mx::zeros(
            mx::Shape{shape_.rows, shape_.out_channels}, mx::float16, stream()
        )};
    }

    bool is_equivalent(const mx::Primitive& other) const override {
        if (typeid(other) != typeid(SparseConvNormalizationDenominator)) {
            return false;
        }
        const auto& op =
            static_cast<const SparseConvNormalizationDenominator&>(other);
        return shape_.rows == op.shape_.rows &&
               shape_.kernels == op.shape_.kernels &&
               shape_.in_channels == op.shape_.in_channels &&
               shape_.out_channels == op.shape_.out_channels;
    }

  private:
    NormalizationDenominatorShape shape_;
};

mx::array make_sparse_conv_normalization_denominator(
    const mx::array& weights,
    const mx::array& kernel_ids,
    const mx::array& counts,
    const mx::array& row_offsets
) {
    const auto device = mx::Device::gpu;
    const auto shape = NormalizationDenominatorShape{
        row_offsets.shape(0) - 1,
        weights.shape(0),
        weights.shape(1),
        weights.shape(2),
    };
    return mx::array::make_arrays(
        {mx::Shape{shape.rows, shape.out_channels}},
        {mx::float16},
        std::make_shared<SparseConvNormalizationDenominator>(
            mx::default_stream(device), shape
        ),
        {
            mx::contiguous(weights, false, device),
            mx::contiguous(kernel_ids, false, device),
            mx::contiguous(counts, false, device),
            mx::contiguous(row_offsets, false, device),
        }
    )[0];
}

} // namespace

mx::array sparse_conv_normalization_denominator(
    const mx::array& weights,
    const mx::array& kernel_ids,
    const mx::array& counts,
    const mx::array& row_offsets
) {
    if (weights.ndim() != 3 || weights.dtype() != mx::float16) {
        throw std::invalid_argument(
            "normalization weights must be FP16 with shape (K, C_in, C_out)."
        );
    }
    if (weights.shape(0) != 27 || weights.shape(1) % 4 != 0) {
        throw std::invalid_argument(
            "normalization weights require K=27 and C_in divisible by four."
        );
    }
    if (kernel_ids.ndim() != 1 || kernel_ids.dtype() != mx::int32) {
        throw std::invalid_argument("kernel_ids must be an int32 vector.");
    }
    if (counts.ndim() != 1 || counts.dtype() != mx::int32 ||
        counts.shape(0) != 2) {
        throw std::invalid_argument("counts must be an int32 pair.");
    }
    if (row_offsets.ndim() != 1 || row_offsets.dtype() != mx::int32 ||
        row_offsets.shape(0) < 1) {
        throw std::invalid_argument(
            "row_offsets must be a non-empty int32 vector."
        );
    }
    return make_sparse_conv_normalization_denominator(
        weights, kernel_ids, counts, row_offsets
    );
}

} // namespace mlx_lattice
