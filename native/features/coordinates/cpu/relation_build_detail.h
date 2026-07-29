// MARK: - relations

void write_kernel_relation(
    std::vector<mx::array>& outputs,
    const mx::array& coords,
    int active_rows,
    const std::vector<Triple>& offsets,
    Triple stride,
    Triple padding
) {
    auto values = read_coords(coords);
    values.resize(std::min(active_rows, int(values.size())));
    auto rows = first_row_map(values);
    bool identity_out = stride == Triple{1, 1, 1} && padding == Triple{0, 0, 0};
    auto out_values = identity_out ? values : downsample_values(values, stride);

    std::vector<Edge> edges;
    edges.reserve(out_values.size() * offsets.size());
    for (int out_row = 0; out_row < int(out_values.size()); ++out_row) {
        for (int kernel = 0; kernel < int(offsets.size()); ++kernel) {
            auto offset = offsets[kernel];
            auto candidate = kernel_input_coord(
                out_values[out_row], offset, stride, padding
            );
            auto match = rows.find(candidate);
            if (match != rows.end()) {
                edges.push_back({
                    match->second,
                    static_cast<int32_t>(out_row),
                    static_cast<int32_t>(kernel),
                });
            }
        }
    }

    write_map_rows(outputs, edges, int(out_values.size()));
    write_coords(outputs[RelationOutCoords], out_values, coords.dtype());
    write_count(
        outputs[RelationCounts], int(edges.size()), int(out_values.size())
    );
}

void write_target_kernel_relation(
    std::vector<mx::array>& outputs,
    const mx::array& coords,
    int active_rows,
    const mx::array& target_coords,
    int target_active_rows,
    const std::vector<Triple>& offsets,
    Triple stride,
    Triple padding
) {
    auto values = read_coords(coords);
    values.resize(std::min(active_rows, int(values.size())));
    auto target_values = read_coords(target_coords);
    auto target_active =
        std::min(target_active_rows, int(target_values.size()));
    auto rows = first_row_map(values);

    std::vector<Edge> edges;
    edges.reserve(static_cast<std::size_t>(target_active) * offsets.size());
    for (int out_row = 0; out_row < target_active; ++out_row) {
        for (int kernel = 0; kernel < int(offsets.size()); ++kernel) {
            auto candidate = kernel_input_coord(
                target_values[out_row], offsets[kernel], stride, padding
            );
            auto match = rows.find(candidate);
            if (match != rows.end()) {
                edges.push_back({
                    match->second,
                    static_cast<int32_t>(out_row),
                    static_cast<int32_t>(kernel),
                });
            }
        }
    }

    write_map_rows(outputs, edges, int(target_values.size()));
    write_count(outputs[RelationCounts], int(edges.size()), target_active);
}

void write_generative_relation(
    std::vector<mx::array>& outputs,
    const mx::array& coords,
    int active_rows,
    const std::vector<Triple>& offsets,
    Triple stride
) {
    auto values = read_coords(coords);
    values.resize(std::min(active_rows, int(values.size())));
    std::vector<Edge> edges;
    std::vector<Coord> out_values;
    edges.reserve(values.size() * offsets.size());
    out_values.reserve(values.size() * offsets.size());

    // Coincident generated coordinates (common when stride < kernel size, e.g.
    // the Level-8 generator's 2x2x2 / stride-1 transpose) must collapse to a
    // single output row so downstream submanifold layers see the merged
    // support. Reuse the first output row emitted for each unique coordinate
    // and route every contributing (input, kernel) edge to it; the native CSR
    // accumulation then sums their features exactly.
    // Flat open-addressed coordinate -> output-row table. A node-based
    // unordered_map allocates once per unique coordinate and chases a pointer
    // on every probe; the generated support here is up to rows * kernel_count
    // entries, so the allocator dominated the build. Probe a power-of-two
    // table and compare through out_values instead, which is the same trick
    // the Metal builders use (see insert_coord_row_hash in
    // native/features/coordinates/metal/common.metal).
    const std::size_t pair_count = values.size() * offsets.size();
    std::size_t table_capacity = 1;
    while (table_capacity < std::max<std::size_t>(pair_count * 2, 1)) {
        table_capacity <<= 1;
    }
    const std::size_t table_mask = table_capacity - 1;
    std::vector<int32_t> table(table_capacity, -1);
    const CoordHash hasher;

    for (int in_row = 0; in_row < int(values.size()); ++in_row) {
        auto coord = values[in_row];
        for (int kernel = 0; kernel < int(offsets.size()); ++kernel) {
            auto offset = offsets[kernel];
            Coord candidate{
                coord[0],
                coord[1] * stride[0] + offset[0],
                coord[2] * stride[1] + offset[1],
                coord[3] * stride[2] + offset[2],
            };
            std::size_t slot = hasher(candidate) & table_mask;
            int32_t out_row = -1;
            while (true) {
                const int32_t stored = table[slot];
                if (stored < 0) {
                    out_row = static_cast<int32_t>(out_values.size());
                    table[slot] = out_row;
                    out_values.push_back(candidate);
                    break;
                }
                if (out_values[static_cast<std::size_t>(stored)] == candidate) {
                    out_row = stored;
                    break;
                }
                slot = (slot + 1) & table_mask;
            }
            edges.push_back({
                static_cast<int32_t>(in_row),
                out_row,
                static_cast<int32_t>(kernel),
            });
        }
    }

    // write_map_rows builds the output CSR row_offsets assuming edges are in
    // non-decreasing out_row order. Deduping reuses earlier output rows, so the
    // edges are emitted in input order and must be re-grouped by out_row
    // (stable, to keep a deterministic per-row contributor order for
    // reproducible fp16 accumulation) before the CSR is written.
    //
    // Counting sort rather than std::stable_sort: out_row is already a dense
    // index into out_values, so bucketing is O(E + out_count) instead of
    // O(E log E), and appending in emission order preserves stability exactly.
    {
        std::vector<int32_t> bucket(out_values.size() + 1, 0);
        for (const auto& edge : edges) {
            ++bucket[static_cast<std::size_t>(edge[1]) + 1];
        }
        for (std::size_t index = 1; index < bucket.size(); ++index) {
            bucket[index] += bucket[index - 1];
        }
        std::vector<Edge> grouped(edges.size());
        for (const auto& edge : edges) {
            auto& cursor = bucket[static_cast<std::size_t>(edge[1])];
            grouped[static_cast<std::size_t>(cursor)] = edge;
            ++cursor;
        }
        edges.swap(grouped);
    }

    write_map_rows(outputs, edges, int(out_values.size()));
    write_coords(outputs[RelationOutCoords], out_values, coords.dtype());
    write_count(
        outputs[RelationCounts], int(edges.size()), int(out_values.size())
    );
}

void write_transposed_kernel_relation(
    std::vector<mx::array>& outputs,
    const mx::array& coords,
    int active_rows,
    const std::vector<Triple>& offsets,
    Triple stride,
    Triple padding,
    bool direct
) {
    auto values = read_coords(coords);
    values.resize(std::min(active_rows, int(values.size())));

    if (direct) {
        std::vector<Edge> edges;
        std::vector<Coord> out_values;
        edges.reserve(values.size() * offsets.size());
        out_values.reserve(values.size() * offsets.size());
        for (int in_row = 0; in_row < int(values.size()); ++in_row) {
            auto coord = values[in_row];
            for (int kernel = 0; kernel < int(offsets.size()); ++kernel) {
                auto out_row = in_row * int(offsets.size()) + kernel;
                out_values.push_back({
                    coord[0],
                    coord[1] * stride[0] + offsets[kernel][0] - padding[0],
                    coord[2] * stride[1] + offsets[kernel][1] - padding[1],
                    coord[3] * stride[2] + offsets[kernel][2] - padding[2],
                });
                edges.push_back({
                    static_cast<int32_t>(in_row),
                    static_cast<int32_t>(out_row),
                    static_cast<int32_t>(kernel),
                });
            }
        }
        write_map_rows(outputs, edges, int(out_values.size()));
        write_coords(outputs[RelationOutCoords], out_values, coords.dtype());
        write_count(
            outputs[RelationCounts], int(edges.size()), int(out_values.size())
        );
        return;
    }

    std::vector<Edge> edges;
    std::vector<Coord> out_values;
    std::unordered_map<Coord, int32_t, CoordHash> out_rows;
    edges.reserve(values.size() * offsets.size());
    out_values.reserve(values.size() * offsets.size());
    out_rows.reserve(values.size() * offsets.size());

    for (int in_row = 0; in_row < int(values.size()); ++in_row) {
        auto coord = values[in_row];
        for (int kernel = 0; kernel < int(offsets.size()); ++kernel) {
            auto offset = offsets[kernel];
            Coord candidate = {
                coord[0],
                coord[1] * stride[0] + offset[0] - padding[0],
                coord[2] * stride[1] + offset[1] - padding[1],
                coord[3] * stride[2] + offset[2] - padding[2],
            };
            auto [match, inserted] = out_rows.emplace(
                candidate, static_cast<int32_t>(out_values.size())
            );
            if (inserted) {
                out_values.push_back(candidate);
            }
            edges.push_back({
                static_cast<int32_t>(in_row),
                match->second,
                static_cast<int32_t>(kernel),
            });
        }
    }

    write_map(outputs, edges, out_values, coords.dtype(), true);
}
