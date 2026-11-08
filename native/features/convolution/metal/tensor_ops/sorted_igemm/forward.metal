#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>

using namespace metal;
using namespace mpp::tensor_ops;

#include "native/features/convolution/metal/common.metal"

// Specialized kernels share the generic convolution binding ABI, so some
// bound buffers are intentionally unused by a given specialization.
#pragma clang diagnostic ignored "-Wunused-parameter"

template <
    typename Element,
    typename Accum,
    bool relaxed_precision,
    int in_channels,
    int out_channels,
    int tile_rows>
inline void sorted_implicit_gemm_body(
    device const Element* feats,
    device Element* weights_kci_co,
    device const int* sorted_kv_out_in_map,
    device const int* reorder_rows,
    device const int* tile_masks,
    threadgroup Element* lhs_tile,
    device Element* out,
    int rows,
    int store_sorted,
    uint group_id,
    uint tid
) {
    static_assert(in_channels >= 16 && in_channels <= 128);
    static_assert(out_channels >= 16 && out_channels <= 128);
    static_assert(tile_rows == 32 || tile_rows == 64);
    static_assert(in_channels % 8 == 0);

    constexpr int half_channels = in_channels / 2;
    constexpr int half_chunks = half_channels / 4;

    const int row_start = int(group_id) * tile_rows;
    uint active_mask;
    if constexpr (tile_rows == 32) {
        const int mask_base = int(group_id >> 1) * 4 +
                              int(group_id & 1) * 2;
        active_mask =
            uint(tile_masks[mask_base + 0] | tile_masks[mask_base + 1]);
    } else {
        const int mask_base = int(group_id) * 4;
        active_mask = uint(
            tile_masks[mask_base + 0] | tile_masks[mask_base + 1] |
            tile_masks[mask_base + 2] | tile_masks[mask_base + 3]
        );
    }
    const uint original_mask = active_mask;

    constexpr auto desc = matmul2d_descriptor(
        tile_rows,
        out_channels,
        in_channels,
        false,
        false,
        relaxed_precision,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto lhs_tensor = tensor<
        threadgroup Element,
        extents<int32_t, in_channels, tile_rows>,
        tensor_inline>(lhs_tile, extents<int32_t, in_channels, tile_rows>());
    auto out_tensor = op.template get_destination_cooperative_tensor<
        decltype(lhs_tensor),
        decltype(tensor(
            weights_kci_co,
            extents<int32_t, out_channels, in_channels>(),
            array<int32_t, 2>{1, out_channels}
        )),
        Accum>();

#pragma unroll
    for (uint16_t i = 0; i < out_tensor.get_capacity(); ++i) {
        if (out_tensor.is_valid_element(i)) {
            out_tensor[i] = Accum(0.0F);
        }
    }

    while (active_mask != 0) {
        const int kv = ctz(active_mask);
        active_mask &= active_mask - 1;
        const int kv_base = kv * rows;

        if (tid < uint(tile_rows * 2)) {
            const int row_slot = int(tid >> 1);
            const int half_slot = int(tid & 1);
            const int sorted_row = row_start + row_slot;
            const int in_row = sorted_row < rows
                                   ? sorted_kv_out_in_map[kv_base + sorted_row]
                                   : -1;
            const int tile_base =
                row_slot * in_channels + half_slot * half_channels;
            if (in_row >= 0) {
                const int feat_base =
                    in_row * in_channels + half_slot * half_channels;
#pragma unroll
                for (int chunk = 0; chunk < half_chunks; ++chunk) {
                    const int ci = chunk * 4;
                    *reinterpret_cast<threadgroup vec<Element, 4>*>(
                        lhs_tile + tile_base + ci
                    ) =
                        *reinterpret_cast<device const vec<Element, 4>*>(
                            feats + feat_base + ci
                        );
                }
            } else {
#pragma unroll
                for (int chunk = 0; chunk < half_chunks; ++chunk) {
                    const int ci = chunk * 4;
                    *reinterpret_cast<threadgroup vec<Element, 4>*>(
                        lhs_tile + tile_base + ci
                    ) = vec<Element, 4>(Element(0.0F));
                }
            }
        }

        auto rhs_tensor = tensor(
            weights_kci_co + kv * in_channels * out_channels,
            extents<int32_t, out_channels, in_channels>(),
            array<int32_t, 2>{1, out_channels}
        );

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(lhs_tensor, rhs_tensor, out_tensor);
        threadgroup_barrier(mem_flags::mem_none);
    }

#pragma unroll
    for (uint16_t i = 0; i < out_tensor.get_capacity(); ++i) {
        if (!out_tensor.is_valid_element(i)) {
            continue;
        }
        const auto idx = out_tensor.get_multidimensional_index(i);
        const int co = int(idx[0]);
        const int row_slot = int(idx[1]);
        const int sorted_row = row_start + row_slot;
        if (sorted_row < rows) {
            const int out_row =
                store_sorted != 0 ? sorted_row : reorder_rows[sorted_row];
            out[out_row * out_channels + co] =
                original_mask == 0 ? Element(0.0F)
                                   : Element(out_tensor[i]);
        }
    }
}

template <
    typename Element,
    typename Accum,
    bool relaxed_precision,
    int in_channels,
    int out_channels,
    int tile_rows>
[[kernel, max_total_threads_per_threadgroup(128)]]
void row_stationary_tensor_coop_sorted(
    device const Element* feats [[buffer(0)]],
    device Element* weights_kci_co [[buffer(1)]],
    device const int* sorted_kv_out_in_map [[buffer(2)]],
    device const int* reorder_rows [[buffer(3)]],
    device const int* tile_masks [[buffer(4)]],
    device Element* out [[buffer(5)]],
    constant const int& rows [[buffer(6)]],
    constant const int& store_sorted [[buffer(7)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup Element lhs_tile[tile_rows * in_channels];
    sorted_implicit_gemm_body<
        Element,
        Accum,
        relaxed_precision,
        in_channels,
        out_channels,
        tile_rows>(
        feats,
        weights_kci_co,
        sorted_kv_out_in_map,
        reorder_rows,
        tile_masks,
        lhs_tile,
        out,
        rows,
        store_sorted,
        group_id,
        tid
    );
}

#define SORTED_KERNEL_NAME(LABEL, IN, OUT, ROWS)                \
    "row_stationary_tensor_coop_" #LABEL "_sorted_ci" #IN        \
    "_co" #OUT "_m" #ROWS

#define INSTANTIATE_SORTED_KERNEL(                                          \
    ELEMENT, ACCUM, RELAXED, LABEL, IN, OUT, ROWS)                         \
    template [[host_name(SORTED_KERNEL_NAME(LABEL, IN, OUT, ROWS))]]        \
    [[kernel]]                                                               \
    void row_stationary_tensor_coop_sorted<                                  \
        ELEMENT, ACCUM, RELAXED, IN, OUT, ROWS>(                             \
        device const ELEMENT* feats [[buffer(0)]],                           \
        device ELEMENT* weights_kci_co [[buffer(1)]],                        \
        device const int* sorted_kv_out_in_map [[buffer(2)]],                \
        device const int* reorder_rows [[buffer(3)]],                        \
        device const int* tile_masks [[buffer(4)]],                          \
        device ELEMENT* out [[buffer(5)]],                                   \
        constant const int& rows [[buffer(6)]],                              \
        constant const int& store_sorted [[buffer(7)]],                      \
        uint group_id [[threadgroup_position_in_grid]],                      \
        uint tid [[thread_index_in_threadgroup]]                             \
    )

#define INSTANTIATE_SORTED_CHANNEL_PAIRS(                                \
    ELEMENT, ACCUM, RELAXED, LABEL, ROWS)                                \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 16, 16, ROWS);                   \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 16, 32, ROWS);                   \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 16, 64, ROWS);                   \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 16, 128, ROWS);                  \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 32, 16, ROWS);                   \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 32, 32, ROWS);                   \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 32, 64, ROWS);                   \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 32, 128, ROWS);                  \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 64, 16, ROWS);                   \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 64, 32, ROWS);                   \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 64, 64, ROWS);                   \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 64, 128, ROWS);                  \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 128, 16, ROWS);                  \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 128, 32, ROWS);                  \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 128, 64, ROWS);                  \
    INSTANTIATE_SORTED_KERNEL(                                           \
        ELEMENT, ACCUM, RELAXED, LABEL, 128, 128, ROWS)

INSTANTIATE_SORTED_CHANNEL_PAIRS(
    half, float, false, f16in_f32acc, 32);
INSTANTIATE_SORTED_CHANNEL_PAIRS(
    half, float, false, f16in_f32acc, 64);
INSTANTIATE_SORTED_CHANNEL_PAIRS(
    half, half, true, f16in_f16acc, 32);
INSTANTIATE_SORTED_CHANNEL_PAIRS(
    half, half, true, f16in_f16acc, 64);
INSTANTIATE_SORTED_CHANNEL_PAIRS(
    float, float, false, f32in_f32acc, 32);
INSTANTIATE_SORTED_CHANNEL_PAIRS(
    float, float, false, f32in_f32acc, 64);

#undef INSTANTIATE_SORTED_CHANNEL_PAIRS

#undef INSTANTIATE_SORTED_KERNEL
#undef SORTED_KERNEL_NAME
