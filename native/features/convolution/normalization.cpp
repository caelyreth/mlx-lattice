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
    const mx::array& row_masks,
    const mx::array& reorder_rows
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
                    tangents[index], primals[1], primals[2]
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
    const mx::array& row_masks,
    const mx::array& reorder_rows
) {
    const auto device = mx::Device::gpu;
    const auto shape = NormalizationDenominatorShape{
        row_masks.shape(0),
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
            mx::contiguous(row_masks, false, device),
            mx::contiguous(reorder_rows, false, device),
        }
    )[0];
}

} // namespace

mx::array sparse_conv_normalization_denominator(
    const mx::array& weights,
    const mx::array& row_masks,
    const mx::array& reorder_rows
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
    if (row_masks.ndim() != 1 || row_masks.dtype() != mx::int32 ||
        reorder_rows.ndim() != 1 || reorder_rows.dtype() != mx::int32 ||
        row_masks.shape(0) != reorder_rows.shape(0)) {
        throw std::invalid_argument(
            "row_masks and reorder_rows must be equal-length int32 vectors."
        );
    }
    return make_sparse_conv_normalization_denominator(
        weights, row_masks, reorder_rows
    );
}

} // namespace mlx_lattice
