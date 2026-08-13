#include <metal_stdlib>

using namespace metal;

#include "native/features/coordinates/metal/common.metal"

// MARK: - generative relations

inline void generated_coord_i32(
    device const int* coords,
    device const int* offsets,
    int in_row,
    int kernel_id,
    thread int* out
) {
    int in_base = in_row * 4;
    int offset_base = kernel_id * 3;
    out[0] = coords[in_base];
    out[1] = coords[in_base + 1] + offsets[offset_base];
    out[2] = coords[in_base + 2] + offsets[offset_base + 1];
    out[3] = coords[in_base + 3] + offsets[offset_base + 2];
}

[[kernel]] void plan_overlapping_generative_relation_i32(
    device const int* coords [[buffer(0)]],
    device const int* offsets [[buffer(1)]],
    device const int* active_rows [[buffer(2)]],
    device const int* table_rows [[buffer(3)]],
    device int* selected [[buffer(4)]],
    device int* row_degrees [[buffer(5)]],
    constant const int& rows [[buffer(6)]],
    constant const int& kernel_count [[buffer(7)]],
    constant const int& table_capacity [[buffer(8)]],
    uint pair [[thread_position_in_grid]]
) {
    int logical_rows = min(active_rows[0], rows);
    int pair_count = logical_rows * kernel_count;
    if (pair >= uint(rows * kernel_count)) {
        return;
    }
    if (pair >= uint(pair_count)) {
        selected[pair] = 0;
        row_degrees[pair] = 0;
        return;
    }

    int in_row = int(pair) / kernel_count;
    int kernel_id = int(pair) - in_row * kernel_count;
    int candidate[4];
    generated_coord_i32(coords, offsets, in_row, kernel_id, candidate);

    int representative = int(pair);
    int degree = 0;
    for (int contributor_kernel = 0; contributor_kernel < kernel_count;
         ++contributor_kernel) {
        int offset_base = contributor_kernel * 3;
        int source[4] = {
            candidate[0],
            candidate[1] - offsets[offset_base],
            candidate[2] - offsets[offset_base + 1],
            candidate[3] - offsets[offset_base + 2],
        };
        int contributor =
            lookup_coord_row_hash(coords, table_rows, table_capacity, source);
        if (contributor < 0 || contributor >= logical_rows) {
            continue;
        }
        int emission = contributor * kernel_count + contributor_kernel;
        representative = min(representative, emission);
        ++degree;
    }

    bool is_representative = int(pair) == representative;
    selected[pair] = is_representative ? 1 : 0;
    row_degrees[pair] = is_representative ? degree : 0;
}

[[kernel]] void fill_overlapping_generative_relation_i32(
    device const int* coords [[buffer(0)]],
    device const int* offsets [[buffer(1)]],
    device const int* selected [[buffer(2)]],
    device const int* out_local_offsets [[buffer(3)]],
    device const int* out_block_offsets [[buffer(4)]],
    device const int* edge_local_offsets [[buffer(5)]],
    device const int* edge_block_offsets [[buffer(6)]],
    device const int* table_rows [[buffer(7)]],
    device const int* counts [[buffer(8)]],
    device int* in_rows [[buffer(9)]],
    device int* out_rows [[buffer(10)]],
    device int* kernel_ids [[buffer(11)]],
    device int* row_offsets [[buffer(12)]],
    device int* out_coords [[buffer(13)]],
    constant const int& rows [[buffer(14)]],
    constant const int& kernel_count [[buffer(15)]],
    constant const int& table_capacity [[buffer(16)]],
    uint pair [[thread_position_in_grid]]
) {
    int pair_capacity = rows * kernel_count;
    if (pair == 0) {
        row_offsets[counts[1]] = counts[0];
    }
    if (pair >= uint(pair_capacity) || selected[pair] == 0) {
        return;
    }

    int in_row = int(pair) / kernel_count;
    int kernel_id = int(pair) - in_row * kernel_count;
    int candidate[4];
    generated_coord_i32(coords, offsets, in_row, kernel_id, candidate);

    int out_row = out_block_offsets[int(pair) / 256] + out_local_offsets[pair];
    int edge_start =
        edge_block_offsets[int(pair) / 256] + edge_local_offsets[pair];
    write_coord(out_coords, out_row, candidate);
    row_offsets[out_row] = edge_start;

    // The specialized shape has at most eight contributors. Sorting their
    // canonical emission indices reproduces the CPU builder's stable grouping
    // and therefore its accumulation order.
    int emissions[8];
    int degree = 0;
    for (int contributor_kernel = 0; contributor_kernel < kernel_count;
         ++contributor_kernel) {
        int offset_base = contributor_kernel * 3;
        int source[4] = {
            candidate[0],
            candidate[1] - offsets[offset_base],
            candidate[2] - offsets[offset_base + 1],
            candidate[3] - offsets[offset_base + 2],
        };
        int contributor =
            lookup_coord_row_hash(coords, table_rows, table_capacity, source);
        if (contributor < 0) {
            continue;
        }
        int emission = contributor * kernel_count + contributor_kernel;
        int insert_at = degree;
        while (insert_at > 0 && emissions[insert_at - 1] > emission) {
            emissions[insert_at] = emissions[insert_at - 1];
            --insert_at;
        }
        emissions[insert_at] = emission;
        ++degree;
    }

    for (int index = 0; index < degree; ++index) {
        int emission = emissions[index];
        int contributor = emission / kernel_count;
        int contributor_kernel = emission - contributor * kernel_count;
        int edge = edge_start + index;
        in_rows[edge] = contributor;
        out_rows[edge] = out_row;
        kernel_ids[edge] = contributor_kernel;
    }
}

// MARK: - generic relations

[[kernel]] void count_identity_forward_relation_degrees_i32(
    device const int* coords [[buffer(0)]],
    device const int* kernel_offsets [[buffer(1)]],
    device const int* active_rows [[buffer(2)]],
    device const int* table_rows [[buffer(3)]],
    device int* row_degrees [[buffer(4)]],
    device int* out_coords [[buffer(5)]],
    device int* counts [[buffer(6)]],
    constant const int& rows [[buffer(7)]],
    constant const int& kernel_count [[buffer(8)]],
    constant const int& table_capacity [[buffer(9)]],
    uint row_id [[thread_position_in_grid]]
) {
    int out_count = min(active_rows[0], rows);
    if (row_id == 0) {
        counts[1] = out_count;
    }
    if (row_id >= uint(rows)) {
        return;
    }

    int row = int(row_id);
    int out_base = row * 4;
    if (row < out_count) {
        out_coords[out_base] = coords[out_base];
        out_coords[out_base + 1] = coords[out_base + 1];
        out_coords[out_base + 2] = coords[out_base + 2];
        out_coords[out_base + 3] = coords[out_base + 3];
    } else {
        out_coords[out_base] = 0;
        out_coords[out_base + 1] = 0;
        out_coords[out_base + 2] = 0;
        out_coords[out_base + 3] = 0;
        row_degrees[row] = 0;
        return;
    }

    int degree = 0;
    for (int kernel_id = 0; kernel_id < kernel_count; ++kernel_id) {
        int offset_base = kernel_id * 3;
        int candidate[4] = {
            coords[out_base],
            coords[out_base + 1] + kernel_offsets[offset_base],
            coords[out_base + 2] + kernel_offsets[offset_base + 1],
            coords[out_base + 3] + kernel_offsets[offset_base + 2],
        };
        int in_row = lookup_coord_row_hash(
            coords, table_rows, table_capacity, candidate
        );
        if (in_row >= 0) {
            ++degree;
        }
    }
    row_degrees[row] = degree;
}

[[kernel]] void fill_identity_forward_relation_compact_i32(
    device const int* coords [[buffer(0)]],
    device const int* kernel_offsets [[buffer(1)]],
    device const int* table_rows [[buffer(2)]],
    device const int* row_offsets [[buffer(3)]],
    device const int* counts [[buffer(4)]],
    device int* in_rows [[buffer(5)]],
    device int* out_rows [[buffer(6)]],
    device int* kernel_ids [[buffer(7)]],
    constant const int& rows [[buffer(8)]],
    constant const int& kernel_count [[buffer(9)]],
    constant const int& table_capacity [[buffer(10)]],
    uint row_id [[thread_position_in_grid]]
) {
    int out_count = min(counts[1], rows);
    if (row_id >= uint(out_count)) {
        return;
    }

    int out_row = int(row_id);
    int out_base = out_row * 4;
    int dst = row_offsets[out_row];
    for (int kernel_id = 0; kernel_id < kernel_count; ++kernel_id) {
        int offset_base = kernel_id * 3;
        int candidate[4] = {
            coords[out_base],
            coords[out_base + 1] + kernel_offsets[offset_base],
            coords[out_base + 2] + kernel_offsets[offset_base + 1],
            coords[out_base + 3] + kernel_offsets[offset_base + 2],
        };
        int in_row = lookup_coord_row_hash(
            coords, table_rows, table_capacity, candidate
        );
        if (in_row < 0) {
            continue;
        }
        in_rows[dst] = in_row;
        out_rows[dst] = out_row;
        kernel_ids[dst] = kernel_id;
        ++dst;
    }
}

[[kernel]] void init_identity_forward_relation_i32(
    device const int* active_rows [[buffer(0)]],
    device int* counts [[buffer(1)]],
    constant const int& rows [[buffer(2)]],
    uint elem [[thread_position_in_grid]]
) {
    if (elem != 0) {
        return;
    }
    counts[0] = 0;
    counts[1] = min(active_rows[0], rows);
}

[[kernel]] void build_identity_forward_relation_i32(
    device const int* coords [[buffer(0)]],
    device const int* kernel_offsets [[buffer(1)]],
    device const int* table_rows [[buffer(2)]],
    device int* out_coords [[buffer(3)]],
    device atomic_int* counts [[buffer(4)]],
    device int* row_offsets [[buffer(5)]],
    device int* in_rows [[buffer(6)]],
    device int* out_rows [[buffer(7)]],
    device int* kernel_ids [[buffer(8)]],
    constant const int& rows [[buffer(9)]],
    constant const int& kernel_count [[buffer(10)]],
    constant const int& table_capacity [[buffer(11)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup int flags[32];
    threadgroup int scan[32];
    threadgroup int in_row_values[32];
    threadgroup int degree;
    threadgroup int edge_start;

    (void)rows;
    int out_count = atomic_load_explicit(&counts[1], memory_order_relaxed);
    int out_base = int(row) * 4;
    if (row >= uint(out_count)) {
        if (tid == 0) {
            out_coords[out_base] = 0;
            out_coords[out_base + 1] = 0;
            out_coords[out_base + 2] = 0;
            out_coords[out_base + 3] = 0;
        }
        return;
    }

    int out_row = int(row);
    if (tid == 0) {
        out_coords[out_base] = coords[out_base];
        out_coords[out_base + 1] = coords[out_base + 1];
        out_coords[out_base + 2] = coords[out_base + 2];
        out_coords[out_base + 3] = coords[out_base + 3];
    }

    int valid = 0;
    int in_row = -1;
    if (tid < uint(kernel_count)) {
        int kernel_id = int(tid);
        int offset_base = kernel_id * 3;
        int candidate[4] = {
            coords[out_base],
            coords[out_base + 1] + kernel_offsets[offset_base],
            coords[out_base + 2] + kernel_offsets[offset_base + 1],
            coords[out_base + 3] + kernel_offsets[offset_base + 2],
        };
        in_row = lookup_coord_row_hash(
            coords, table_rows, table_capacity, candidate
        );
        valid = in_row >= 0 ? 1 : 0;
    }
    flags[tid] = valid;
    in_row_values[tid] = in_row;
    scan[tid] = valid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 1; offset < 32; offset <<= 1) {
        int value = tid >= offset ? scan[tid - offset] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan[tid] += value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        degree = kernel_count > 0 ? scan[kernel_count - 1] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        edge_start =
            atomic_fetch_add_explicit(&counts[0], degree, memory_order_relaxed);
        row_offsets[out_row] = edge_start;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (flags[tid] != 0) {
        int edge = edge_start + scan[tid] - 1;
        in_rows[edge] = in_row_values[tid];
        out_rows[edge] = out_row;
        kernel_ids[edge] = int(tid);
    }
}

[[kernel]] void finalize_identity_forward_relation_row_offsets_i32(
    device int* row_offsets [[buffer(0)]],
    device const int* counts [[buffer(1)]],
    constant const int& rows [[buffer(2)]],
    uint row [[thread_position_in_grid]]
) {
    int out_count = min(counts[1], rows);
    if (row >= uint(out_count) && row <= uint(rows)) {
        row_offsets[row] = counts[0];
    }
}

[[kernel]] void build_strided_forward_relation_slots_i32(
    device const int* coords [[buffer(0)]],
    device const int* kernel_offsets [[buffer(1)]],
    device const int* out_coords [[buffer(2)]],
    device int* counts [[buffer(3)]],
    device const int* table_rows [[buffer(4)]],
    device int* in_rows [[buffer(5)]],
    device int* out_rows [[buffer(6)]],
    device int* kernel_ids [[buffer(7)]],
    device int* row_offsets [[buffer(8)]],
    constant const int& rows [[buffer(9)]],
    constant const int& kernel_count [[buffer(10)]],
    constant const int& table_capacity [[buffer(11)]],
    constant const int& stride_x [[buffer(12)]],
    constant const int& stride_y [[buffer(13)]],
    constant const int& stride_z [[buffer(14)]],
    constant const int& pad_x [[buffer(15)]],
    constant const int& pad_y [[buffer(16)]],
    constant const int& pad_z [[buffer(17)]],
    uint elem [[thread_position_in_grid]]
) {
    int out_count = min(counts[1], rows);
    int edge_count = out_count * kernel_count;

    if (elem == 0) {
        counts[0] = edge_count;
    }

    if (elem <= uint(rows)) {
        int row = int(elem);
        row_offsets[row] = min(row, out_count) * kernel_count;
    }

    if (elem >= uint(edge_count)) {
        return;
    }

    int out_row = int(elem) / kernel_count;
    int kernel_id = int(elem) - out_row * kernel_count;
    int out_base = out_row * 4;
    int offset_base = kernel_id * 3;
    int candidate[4] = {
        out_coords[out_base],
        out_coords[out_base + 1] * stride_x + kernel_offsets[offset_base] -
            pad_x,
        out_coords[out_base + 2] * stride_y + kernel_offsets[offset_base + 1] -
            pad_y,
        out_coords[out_base + 3] * stride_z + kernel_offsets[offset_base + 2] -
            pad_z,
    };
    int in_row =
        lookup_coord_row_hash(coords, table_rows, table_capacity, candidate);
    in_rows[elem] = in_row;
    out_rows[elem] = out_row;
    kernel_ids[elem] = in_row >= 0 ? kernel_id : -1;
}

[[kernel]] void build_target_forward_relation_slots_i32(
    device const int* coords [[buffer(0)]],
    device const int* kernel_offsets [[buffer(1)]],
    device const int* target_coords [[buffer(2)]],
    device const int* target_active_rows [[buffer(3)]],
    device const int* table_rows [[buffer(4)]],
    device int* in_rows [[buffer(5)]],
    device int* out_rows [[buffer(6)]],
    device int* kernel_ids [[buffer(7)]],
    device int* row_offsets [[buffer(8)]],
    device int* counts [[buffer(9)]],
    constant const int& target_rows [[buffer(10)]],
    constant const int& kernel_count [[buffer(11)]],
    constant const int& table_capacity [[buffer(12)]],
    constant const int& stride_x [[buffer(13)]],
    constant const int& stride_y [[buffer(14)]],
    constant const int& stride_z [[buffer(15)]],
    constant const int& pad_x [[buffer(16)]],
    constant const int& pad_y [[buffer(17)]],
    constant const int& pad_z [[buffer(18)]],
    uint elem [[thread_position_in_grid]]
) {
    int out_count = min(target_active_rows[0], target_rows);
    int edge_count = out_count * kernel_count;

    if (elem == 0) {
        counts[0] = edge_count;
        counts[1] = out_count;
    }

    if (elem <= uint(target_rows)) {
        int row = int(elem);
        row_offsets[row] = min(row, out_count) * kernel_count;
    }

    if (elem >= uint(edge_count)) {
        return;
    }

    int out_row = int(elem) / kernel_count;
    int kernel_id = int(elem) - out_row * kernel_count;
    int out_base = out_row * 4;
    int offset_base = kernel_id * 3;
    int candidate[4] = {
        target_coords[out_base],
        target_coords[out_base + 1] * stride_x + kernel_offsets[offset_base] -
            pad_x,
        target_coords[out_base + 2] * stride_y +
            kernel_offsets[offset_base + 1] - pad_y,
        target_coords[out_base + 3] * stride_z +
            kernel_offsets[offset_base + 2] - pad_z,
    };
    int in_row =
        lookup_coord_row_hash(coords, table_rows, table_capacity, candidate);
    in_rows[elem] = in_row;
    out_rows[elem] = out_row;
    kernel_ids[elem] = in_row >= 0 ? kernel_id : -1;
}

[[kernel]] void count_forward_relation_slot_rows_i32(
    device const int* slot_in_rows [[buffer(0)]],
    device const int* slot_kernel_ids [[buffer(1)]],
    device int* row_offsets [[buffer(2)]],
    device const int* counts [[buffer(3)]],
    constant const int& rows [[buffer(4)]],
    constant const int& kernel_count [[buffer(5)]],
    uint row [[thread_position_in_grid]]
) {
    if (row == 0) {
        row_offsets[0] = 0;
    }
    int out_count = min(counts[1], rows);
    if (row >= uint(rows)) {
        return;
    }
    if (row >= uint(out_count)) {
        row_offsets[int(row) + 1] = 0;
        return;
    }

    int start = int(row) * kernel_count;
    int degree = 0;
    for (int kernel_id = 0; kernel_id < kernel_count; ++kernel_id) {
        int edge = start + kernel_id;
        if (slot_in_rows[edge] >= 0 && slot_kernel_ids[edge] >= 0) {
            ++degree;
        }
    }
    row_offsets[int(row) + 1] = degree;
}

[[kernel]] void prefix_forward_relation_slot_rows_i32(
    device int* row_offsets [[buffer(0)]],
    device int* counts [[buffer(1)]],
    constant const int& rows [[buffer(2)]],
    uint elem [[thread_position_in_grid]]
) {
    if (elem != 0) {
        return;
    }
    int out_count = min(counts[1], rows);
    int total = 0;
    for (int row = 0; row < out_count; ++row) {
        int degree = row_offsets[row + 1];
        row_offsets[row] = total;
        total += degree;
    }
    for (int row = out_count; row <= rows; ++row) {
        row_offsets[row] = total;
    }
    counts[0] = total;
}

[[kernel]] void count_forward_relation_slot_degrees_i32(
    device const int* slot_in_rows [[buffer(0)]],
    device const int* slot_kernel_ids [[buffer(1)]],
    device const int* counts [[buffer(2)]],
    device int* row_degrees [[buffer(3)]],
    constant const int& rows [[buffer(4)]],
    constant const int& kernel_count [[buffer(5)]],
    uint row [[thread_position_in_grid]]
) {
    int out_count = min(counts[1], rows);
    if (row >= uint(rows)) {
        return;
    }
    if (row >= uint(out_count)) {
        row_degrees[row] = 0;
        return;
    }

    int start = int(row) * kernel_count;
    int degree = 0;
    for (int kernel_id = 0; kernel_id < kernel_count; ++kernel_id) {
        int edge = start + kernel_id;
        if (slot_in_rows[edge] >= 0 && slot_kernel_ids[edge] >= 0) {
            ++degree;
        }
    }
    row_degrees[row] = degree;
}

[[kernel]] void scan_relation_row_degrees_blocks_i32(
    device const int* row_degrees [[buffer(0)]],
    device int* local_offsets [[buffer(1)]],
    device int* block_offsets [[buffer(2)]],
    constant const int& rows [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup int scan[256];
    uint row = block * 256 + tid;
    scan[tid] = row < uint(rows) ? row_degrees[row] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 1; offset < 256; offset <<= 1) {
        uint index = (tid + 1) * offset * 2 - 1;
        if (index < 256) {
            scan[index] += scan[index - offset];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        block_offsets[block] = scan[255];
        scan[255] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 128; offset > 0; offset >>= 1) {
        uint index = (tid + 1) * offset * 2 - 1;
        if (index < 256) {
            int value = scan[index - offset];
            scan[index - offset] = scan[index];
            scan[index] += value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < uint(rows)) {
        local_offsets[row] = scan[tid];
    }
}

[[kernel]] void finalize_forward_relation_row_offsets_i32(
    device const int* local_offsets [[buffer(0)]],
    device const int* block_offsets [[buffer(1)]],
    device int* row_offsets [[buffer(2)]],
    device const int* counts [[buffer(3)]],
    constant const int& rows [[buffer(4)]],
    uint row [[thread_position_in_grid]]
) {
    if (row < uint(rows)) {
        row_offsets[row] = block_offsets[row / 256] + local_offsets[row];
    } else if (row == uint(rows)) {
        row_offsets[row] = counts[0];
    }
}

[[kernel]] void compact_forward_relation_slots_i32(
    device const int* slot_in_rows [[buffer(0)]],
    device const int* slot_out_rows [[buffer(1)]],
    device const int* slot_kernel_ids [[buffer(2)]],
    device const int* row_offsets [[buffer(3)]],
    device const int* counts [[buffer(4)]],
    device int* in_rows [[buffer(5)]],
    device int* out_rows [[buffer(6)]],
    device int* kernel_ids [[buffer(7)]],
    constant const int& rows [[buffer(8)]],
    constant const int& kernel_count [[buffer(9)]],
    uint row [[thread_position_in_grid]]
) {
    int out_count = min(counts[1], rows);
    if (row >= uint(out_count)) {
        return;
    }

    int slot_start = int(row) * kernel_count;
    int dst = row_offsets[int(row)];
    for (int kernel_id = 0; kernel_id < kernel_count; ++kernel_id) {
        int slot = slot_start + kernel_id;
        int in_row = slot_in_rows[slot];
        int slot_kernel_id = slot_kernel_ids[slot];
        if (in_row < 0 || slot_kernel_id < 0) {
            continue;
        }
        in_rows[dst] = in_row;
        out_rows[dst] = slot_out_rows[slot];
        kernel_ids[dst] = slot_kernel_id;
        ++dst;
    }
}

[[kernel]] void build_transposed_direct_relation_i32(
    device const int* coords [[buffer(0)]],
    device const int* kernel_offsets [[buffer(1)]],
    device const int* active_rows [[buffer(2)]],
    device int* in_rows [[buffer(3)]],
    device int* out_rows [[buffer(4)]],
    device int* kernel_ids [[buffer(5)]],
    device int* row_offsets [[buffer(6)]],
    device int* out_coords [[buffer(7)]],
    device int* counts [[buffer(8)]],
    constant const int& rows [[buffer(9)]],
    constant const int& kernel_count [[buffer(10)]],
    constant const int& stride_x [[buffer(11)]],
    constant const int& stride_y [[buffer(12)]],
    constant const int& stride_z [[buffer(13)]],
    constant const int& pad_x [[buffer(14)]],
    constant const int& pad_y [[buffer(15)]],
    constant const int& pad_z [[buffer(16)]],
    uint elem [[thread_position_in_grid]]
) {
    int logical_rows = min(active_rows[0], rows);
    int total = logical_rows * kernel_count;
    if (elem == 0) {
        counts[0] = total;
        counts[1] = total;
        row_offsets[total] = total;
    }
    if (elem >= uint(total)) {
        return;
    }

    int out_row = int(elem);
    int in_row = int(elem) / kernel_count;
    int kernel_id = int(elem) - in_row * kernel_count;
    int in_base = in_row * 4;
    int out_base = out_row * 4;
    int offset_base = kernel_id * 3;

    in_rows[out_row] = in_row;
    out_rows[out_row] = out_row;
    kernel_ids[out_row] = kernel_id;
    row_offsets[out_row] = out_row;
    out_coords[out_base] = coords[in_base];
    out_coords[out_base + 1] =
        coords[in_base + 1] * stride_x + kernel_offsets[offset_base] - pad_x;
    out_coords[out_base + 2] = coords[in_base + 2] * stride_y +
                               kernel_offsets[offset_base + 1] - pad_y;
    out_coords[out_base + 3] = coords[in_base + 3] * stride_z +
                               kernel_offsets[offset_base + 2] - pad_z;
}

[[kernel]] void build_transposed_kernel_relation_i32(
    device const int* coords [[buffer(0)]],
    device const int* kernel_offsets [[buffer(1)]],
    device const int* active_rows [[buffer(2)]],
    device int* in_rows [[buffer(3)]],
    device int* out_rows [[buffer(4)]],
    device int* kernel_ids [[buffer(5)]],
    device int* row_offsets [[buffer(6)]],
    device int* out_coords [[buffer(7)]],
    device int* counts [[buffer(8)]],
    constant const int& rows [[buffer(9)]],
    constant const int& kernel_count [[buffer(10)]],
    constant const int& stride_x [[buffer(11)]],
    constant const int& stride_y [[buffer(12)]],
    constant const int& stride_z [[buffer(13)]],
    constant const int& pad_x [[buffer(14)]],
    constant const int& pad_y [[buffer(15)]],
    constant const int& pad_z [[buffer(16)]],
    uint elem [[thread_position_in_grid]]
) {
    if (elem != 0) {
        return;
    }

    int out_count = 0;
    int logical_rows = min(active_rows[0], rows);
    for (int in_row = 0; in_row < logical_rows; ++in_row) {
        int in_base = in_row * 4;
        for (int kernel_id = 0; kernel_id < kernel_count; ++kernel_id) {
            int offset_base = kernel_id * 3;
            int candidate[4] = {
                coords[in_base],
                coords[in_base + 1] * stride_x + kernel_offsets[offset_base] -
                    pad_x,
                coords[in_base + 2] * stride_y +
                    kernel_offsets[offset_base + 1] - pad_y,
                coords[in_base + 3] * stride_z +
                    kernel_offsets[offset_base + 2] - pad_z,
            };

            int out_row = -1;
            for (int prev = 0; prev < out_count; ++prev) {
                if (coord4_equal(candidate, out_coords, prev)) {
                    out_row = prev;
                    break;
                }
            }
            if (out_row < 0) {
                out_row = out_count;
                write_coord(out_coords, out_row, candidate);
                out_count += 1;
            }
        }
    }

    int edge_count = 0;
    for (int out_row = 0; out_row < out_count; ++out_row) {
        row_offsets[out_row] = edge_count;
        for (int in_row = 0; in_row < logical_rows; ++in_row) {
            int in_base = in_row * 4;
            for (int kernel_id = 0; kernel_id < kernel_count; ++kernel_id) {
                int offset_base = kernel_id * 3;
                int candidate[4] = {
                    coords[in_base],
                    coords[in_base + 1] * stride_x +
                        kernel_offsets[offset_base] - pad_x,
                    coords[in_base + 2] * stride_y +
                        kernel_offsets[offset_base + 1] - pad_y,
                    coords[in_base + 3] * stride_z +
                        kernel_offsets[offset_base + 2] - pad_z,
                };
                if (!coord4_equal(candidate, out_coords, out_row)) {
                    continue;
                }
                write_edge(
                    in_rows,
                    out_rows,
                    kernel_ids,
                    edge_count,
                    in_row,
                    out_row,
                    kernel_id
                );
                edge_count += 1;
            }
        }
    }
    for (int out_row = out_count; out_row <= rows * kernel_count; ++out_row) {
        row_offsets[out_row] = edge_count;
    }
    counts[0] = edge_count;
    counts[1] = out_count;
}

// MARK: - relation execution views

[[kernel]] void clear_relation_grouped_view_i32(
    device int* row_offsets [[buffer(0)]],
    constant const int& group_count [[buffer(1)]],
    uint elem [[thread_position_in_grid]]
) {
    if (elem <= uint(group_count)) {
        row_offsets[elem] = 0;
    }
}

[[kernel]] void count_relation_grouped_view_i32(
    device const int* group_ids [[buffer(0)]],
    device const int* counts [[buffer(1)]],
    device atomic_int* row_offsets [[buffer(2)]],
    constant const int& edge_capacity [[buffer(3)]],
    constant const int& group_count [[buffer(4)]],
    uint edge [[thread_position_in_grid]]
) {
    int edge_count = min(counts[0], edge_capacity);
    if (edge >= uint(edge_count)) {
        return;
    }

    int group = group_ids[edge];
    if (group >= 0 && group < group_count) {
        atomic_fetch_add_explicit(
            &row_offsets[group + 1], 1, memory_order_relaxed
        );
    }
}

[[kernel]] void prefix_relation_grouped_view_i32(
    device int* row_offsets [[buffer(0)]],
    device int* cursors [[buffer(1)]],
    constant const int& group_count [[buffer(2)]],
    uint elem [[thread_position_in_grid]]
) {
    if (elem != 0) {
        return;
    }

    int total = 0;
    row_offsets[0] = 0;
    cursors[0] = 0;
    for (int row = 1; row <= group_count; ++row) {
        int count = row_offsets[row];
        total += count;
        row_offsets[row] = total;
        cursors[row] = total;
    }
}

[[kernel]] void scan_relation_grouped_view_blocks_i32(
    device const int* counts_by_group [[buffer(0)]],
    device int* local_offsets [[buffer(1)]],
    device int* block_offsets [[buffer(2)]],
    constant const int& group_count [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup int scan[256];
    uint group = block * 256 + tid;
    scan[tid] = group < uint(group_count) ? counts_by_group[group + 1] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 1; offset < 256; offset <<= 1) {
        uint index = (tid + 1) * offset * 2 - 1;
        if (index < 256) {
            scan[index] += scan[index - offset];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        block_offsets[block] = scan[255];
        scan[255] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 128; offset > 0; offset >>= 1) {
        uint index = (tid + 1) * offset * 2 - 1;
        if (index < 256) {
            int value = scan[index - offset];
            scan[index - offset] = scan[index];
            scan[index] += value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (group < uint(group_count)) {
        local_offsets[group] = scan[tid];
    }
}

[[kernel]] void finalize_relation_grouped_view_i32(
    device const int* local_offsets [[buffer(0)]],
    device const int* block_offsets [[buffer(1)]],
    device const int* total_count [[buffer(2)]],
    device int* row_offsets [[buffer(3)]],
    device int* cursors [[buffer(4)]],
    constant const int& group_count [[buffer(5)]],
    uint group [[thread_position_in_grid]]
) {
    if (group < uint(group_count)) {
        int offset = block_offsets[group / 256] + local_offsets[group];
        row_offsets[group] = offset;
        cursors[group] = offset;
    } else if (group == uint(group_count)) {
        row_offsets[group_count] = total_count[0];
        cursors[group_count] = total_count[0];
    }
}

[[kernel]] void fill_relation_grouped_view_i32(
    device const int* group_ids [[buffer(0)]],
    device const int* counts [[buffer(1)]],
    device atomic_int* cursors [[buffer(2)]],
    device int* edge_ids [[buffer(3)]],
    constant const int& edge_capacity [[buffer(4)]],
    constant const int& group_count [[buffer(5)]],
    uint edge [[thread_position_in_grid]]
) {
    int edge_count = min(counts[0], edge_capacity);
    if (edge >= uint(edge_count)) {
        return;
    }

    int group = group_ids[edge];
    if (group >= 0 && group < group_count) {
        int slot =
            atomic_fetch_add_explicit(&cursors[group], 1, memory_order_relaxed);
        edge_ids[slot] = int(edge);
    }
}

[[kernel]] void clear_relation_direct_view_i32(
    device int* edge_ids [[buffer(0)]],
    constant const int& group_count [[buffer(1)]],
    uint group [[thread_position_in_grid]]
) {
    if (group < uint(group_count)) {
        edge_ids[group] = -1;
    }
}

[[kernel]] void fill_relation_direct_view_i32(
    device const int* group_ids [[buffer(0)]],
    device const int* counts [[buffer(1)]],
    device int* edge_ids [[buffer(2)]],
    constant const int& edge_capacity [[buffer(3)]],
    constant const int& group_count [[buffer(4)]],
    uint edge [[thread_position_in_grid]]
) {
    int edge_count = min(counts[0], edge_capacity);
    if (edge >= uint(edge_count)) {
        return;
    }
    int group = group_ids[edge];
    if (group >= 0 && group < group_count) {
        edge_ids[group] = int(edge);
    }
}

[[kernel]] void clear_relation_implicit_gemm_view_i32(
    device int* out_in_map [[buffer(0)]],
    device int* row_masks [[buffer(1)]],
    constant const int& total_slots [[buffer(2)]],
    constant const int& total_mask_words [[buffer(3)]],
    uint elem [[thread_position_in_grid]]
) {
    if (elem < uint(total_slots)) {
        out_in_map[elem] = -1;
    }
    if (elem < uint(total_mask_words)) {
        row_masks[elem] = 0;
    }
}

[[kernel]] void build_relation_implicit_gemm_view_i32(
    device const int* source_coords [[buffer(0)]],
    device const int* source_active_rows [[buffer(1)]],
    device const int* output_coords [[buffer(2)]],
    device const int* output_active_rows [[buffer(3)]],
    device const int* kernel_offsets [[buffer(4)]],
    device const int* table_rows [[buffer(5)]],
    device int* out_in_map [[buffer(6)]],
    device atomic_int* row_masks [[buffer(7)]],
    constant const int& source_rows [[buffer(8)]],
    constant const int& output_rows [[buffer(9)]],
    constant const int& kernel_count [[buffer(10)]],
    constant const int& table_capacity [[buffer(11)]],
    constant const int& mask_words [[buffer(12)]],
    constant const int& stride_x [[buffer(13)]],
    constant const int& stride_y [[buffer(14)]],
    constant const int& stride_z [[buffer(15)]],
    constant const int& pad_x [[buffer(16)]],
    constant const int& pad_y [[buffer(17)]],
    constant const int& pad_z [[buffer(18)]],
    constant const int& transposed [[buffer(19)]],
    uint elem [[thread_position_in_grid]]
) {
    int total = output_rows * kernel_count;
    if (elem >= uint(total)) {
        return;
    }

    int out_row = int(elem) / kernel_count;
    int kernel_id = int(elem) - out_row * kernel_count;
    int output_active = min(output_active_rows[0], output_rows);
    if (out_row >= output_active) {
        return;
    }

    int out_base = out_row * 4;
    int offset_base = kernel_id * 3;
    int candidate[4];
    candidate[0] = output_coords[out_base];
    if (transposed != 0) {
        int x =
            output_coords[out_base + 1] + pad_x - kernel_offsets[offset_base];
        int y = output_coords[out_base + 2] + pad_y -
                kernel_offsets[offset_base + 1];
        int z = output_coords[out_base + 3] + pad_z -
                kernel_offsets[offset_base + 2];
        if (x % stride_x != 0 || y % stride_y != 0 || z % stride_z != 0) {
            return;
        }
        candidate[1] = x / stride_x;
        candidate[2] = y / stride_y;
        candidate[3] = z / stride_z;
    } else {
        candidate[1] = output_coords[out_base + 1] * stride_x +
                       kernel_offsets[offset_base] - pad_x;
        candidate[2] = output_coords[out_base + 2] * stride_y +
                       kernel_offsets[offset_base + 1] - pad_y;
        candidate[3] = output_coords[out_base + 3] * stride_z +
                       kernel_offsets[offset_base + 2] - pad_z;
    }
    int in_row = lookup_coord_row_hash(
        source_coords, table_rows, table_capacity, candidate
    );
    int source_active = min(source_active_rows[0], source_rows);
    if (in_row < 0 || in_row >= source_active) {
        return;
    }
    out_in_map[elem] = in_row;
    int word = kernel_id / 32;
    int bit = kernel_id - word * 32;
    atomic_fetch_or_explicit(
        &row_masks[out_row * mask_words + word],
        int(1u << uint(bit)),
        memory_order_relaxed
    );
}

// The relation edges already enumerate the exact (out_row, kernel_id) ->
// in_row mapping that the coords-hash implicit-GEMM builder recomputes with a
// second N*K hash pass. Scattering the existing edges directly into the dense
// out_in_map and bitwise-ORing the masks reproduces the same view in O(E) with
// no hash table and no random probe traffic.
[[kernel]] void build_relation_implicit_gemm_view_from_edges_i32(
    device const int* in_rows [[buffer(0)]],
    device const int* out_rows [[buffer(1)]],
    device const int* kernel_ids [[buffer(2)]],
    device const int* counts [[buffer(3)]],
    device int* out_in_map [[buffer(4)]],
    device atomic_int* row_masks [[buffer(5)]],
    constant const int& edge_capacity [[buffer(6)]],
    constant const int& output_rows [[buffer(7)]],
    constant const int& kernel_count [[buffer(8)]],
    constant const int& mask_words [[buffer(9)]],
    uint edge [[thread_position_in_grid]]
) {
    int edge_count = min(counts[0], edge_capacity);
    if (edge >= uint(edge_count)) {
        return;
    }

    int in_row = in_rows[edge];
    int out_row = out_rows[edge];
    int kernel_id = kernel_ids[edge];
    if (out_row < 0 || out_row >= output_rows || kernel_id < 0 ||
        kernel_id >= kernel_count) {
        return;
    }

    out_in_map[out_row * kernel_count + kernel_id] = in_row;
    int word = kernel_id / 32;
    int bit = kernel_id - word * 32;
    atomic_fetch_or_explicit(
        &row_masks[out_row * mask_words + word],
        int(1u << uint(bit)),
        memory_order_relaxed
    );
}

// MARK: - neighbor relations
