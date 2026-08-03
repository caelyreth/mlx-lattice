#include <metal_stdlib>

using namespace metal;

[[kernel]] void sparse_conv_normalization_denominator_f16(
    device const half* weights [[buffer(0)]],
    device const int* kernel_ids [[buffer(1)]],
    device const int* counts [[buffer(2)]],
    device const int* row_offsets [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant const int& edge_capacity [[buffer(5)]],
    constant const int& rows [[buffer(6)]],
    constant const int& kernels [[buffer(7)]],
    constant const int& in_channels [[buffer(8)]],
    constant const int& out_channels [[buffer(9)]],
    uint elem [[thread_position_in_grid]]
) {
    const int total = rows * out_channels;
    if (elem >= uint(total)) {
        return;
    }

    const int out_row = int(elem) / out_channels;
    const int co = int(elem) - out_row * out_channels;
    const int out_count = min(counts[1], rows);
    if (out_row >= out_count) {
        out[elem] = half(0.0h);
        return;
    }

    const int edge_count = min(counts[0], edge_capacity);
    const int begin = max(row_offsets[out_row], 0);
    const int end = min(row_offsets[out_row + 1], edge_count);
    float accumulator = 0.0f;
    for (int edge = begin; edge < end; ++edge) {
        const int kernel_id = kernel_ids[edge];
        if (kernel_id < 0 || kernel_id >= kernels) {
            continue;
        }
        const int base = (kernel_id * in_channels) * out_channels + co;
        for (int ci = 0; ci < in_channels; ci += 4) {
            const int offset = base + ci * out_channels;
            const float4 weight4 = float4(
                float(weights[offset]),
                float(weights[offset + out_channels]),
                float(weights[offset + 2 * out_channels]),
                float(weights[offset + 3 * out_channels])
            );
            accumulator += dot(float4(1.0f), weight4);
        }
    }
    out[elem] = half(accumulator);
}
