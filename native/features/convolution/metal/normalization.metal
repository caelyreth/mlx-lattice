#include <metal_stdlib>

using namespace metal;

[[kernel]] void sparse_conv_normalization_denominator_f16(
    device const half* weights [[buffer(0)]],
    device const int* row_masks [[buffer(1)]],
    device const int* reorder_rows [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant const int& rows [[buffer(4)]],
    constant const int& kernels [[buffer(5)]],
    constant const int& in_channels [[buffer(6)]],
    constant const int& out_channels [[buffer(7)]],
    constant const int& shards [[buffer(8)]],
    uint elem [[thread_position_in_grid]]
) {
    const int co = int(elem) % out_channels;
    const int shard = int(elem) / out_channels;
    if (shard >= shards) {
        return;
    }

    const int begin = (rows * shard) / shards;
    const int end = (rows * (shard + 1)) / shards;
    uint previous_mask = 0xffffffffu;
    half denominator = half(0.0h);

    for (int sorted_row = begin; sorted_row < end; ++sorted_row) {
        const int out_row = reorder_rows[sorted_row];
        const uint mask = uint(row_masks[out_row]);
        if (mask != previous_mask) {
            float accumulator = 0.0f;
            for (int kv = 0; kv < kernels; ++kv) {
                if ((mask & (1u << uint(kv))) == 0) {
                    continue;
                }
                const int base = (kv * in_channels) * out_channels + co;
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
            denominator = half(accumulator);
            previous_mask = mask;
        }
        out[out_row * out_channels + co] = denominator;
    }
}
