#include "bolt/vulkan/gaze_native_gpu.hpp"

#include <bit>
#include <cmath>
#include <stdexcept>

#include "bolt/backend/gaze/row.hpp"
#include "gaze_native_projection.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/core/numerics.hpp"

namespace bolt::vk {
    namespace {
        using Words = std::vector<uint32_t>;

        // Positive half precision, rounded towards zero. The representation
        // cannot increase any coefficient of the measured passive operator.
        uint32_t half(Real x) {
            if (!(x >= 0 && x <= 65504)) {
                throw std::runtime_error("native operator weight outside nonnegative half range");
            }
            uint32_t bits = std::bit_cast<uint32_t>(x);
            if (bits < 0x38800000u) {
                return static_cast<uint32_t>(std::ldexp(x, 24));
            }
            return (bits - 0x38000000u) >> 13;
        }

        Real decoded(uint32_t h) {
            if (h < 1024) {
                return std::ldexp(Real(h), -24);
            }
            return std::bit_cast<Real>((h << 13) + 0x38000000u);
        }

        struct Term {
            uint32_t col;
            Colour w;
        };
        using Rows = std::vector<std::vector<Term>>;

        // The cell's local surface quadrature uses the same indexing for
        // arriving and leaving states. Directional patches sum all arrivals.
        void surface_rows(const gaze::Asset& a, const Placement& placement, NativeOperator& op, Rows& rows) {
            auto products = a.bound.callbacks.product_names();
            auto it = std::find(products.begin(), products.end(), "arrival_field");
            if (it == products.end() || a.broad.sets.empty()) {
                return;
            }
            int product = static_cast<int>(it - products.begin());
            auto store = [](Real* to, Vec3 p) {
                to[0] = p.x;
                to[1] = p.y;
                to[2] = p.z;
            };
            for (const auto& place : a.broad.sets.front().places) {
                if (place.surface < 0 || !(place.area > 0)) {
                    continue;
                }
                GpuPatchField patch{};
                store(patch.centroid, placement.to_world(place.at));
                store(patch.normal, placement.to_world_direction(place.normal));
                store(patch.u_axis, placement.to_world_direction(place.u));
                store(patch.v_axis, placement.to_world_direction(place.v));
                patch.pad0 = place.first;
                patch.pad1 = place.count;
                patch.area = place.area;
                patch.radius = std::sqrt(place.area / PI);
                op.patches.push_back(patch);
                auto& row = rows.emplace_back();
                Colour own{};
                for (int i = 0; i < place.count; ++i) {
                    Unknown query{{SetKind::PRODUCT, product}, place.first + i};
                    for (const auto& [u, w] : gaze::row_on_unknowns(a.bound, a, {{query, {1, 1, 1}}}).on) {
                        uint32_t col = u.index;
                        if (u.set.kind == SetKind::PRIVATE) {
                            own = own + w * a.emitted_again.at(u.set.index).at(u.index);
                            col += 3 * op.entries;
                        }
                        row.push_back({col, w});
                    }
                }
                if (own.x > 0 || own.y > 0 || own.z > 0) {
                    row.push_back({UINT32_MAX, own});
                }
            }
        }

        // Store cell-local CSR. The low half of word 0 holds the column,
        // the remaining three halves the RGB response. Projection rows use
        // full precision because irradiance involves an inverse patch area.
        void pack(const Rows& rows, NativeOperator& op, Words& data) {
            const uint32_t n = op.entries;
            const size_t projection = 2 * n + op.unknowns;
            if (3 * n + op.unknowns > 65536) {
                throw std::runtime_error("native provider needs 16-bit local indices");
            }
            // The transfer column of an incident bin includes free passage.
            // Only this share may be spent again at a later line crossing.
            std::vector<std::array<StoredWide, 3>> columns(3 * n + op.unknowns);
            std::vector<Real> onward(n);
            op.rows = data.size();
            data.resize(data.size() + rows.size() + 1);
            op.terms = data.size();
            for (size_t r = 0; r < rows.size(); ++r) {
                data[op.rows + r] = data.size() - op.terms;
                for (const auto& [col, w] : rows[r]) {
                    if (r >= projection) {
                        data.insert(data.end(), {col, std::bit_cast<uint32_t>(w.x), std::bit_cast<uint32_t>(w.y),
                                                 std::bit_cast<uint32_t>(w.z)});
                    } else {
                        for (int k = 0; k < 3; ++k) {
                            columns.at(col)[k] += decoded(half(w[k]));
                        }
                        if (r >= n && r < 2 * n) {
                            onward.at(col) += decoded(half(w.x));
                        }
                        data.push_back(col | (half(w.x) << 16));
                        data.push_back(half(w.y) | (half(w.z) << 16));
                    }
                }
            }
            data[op.rows + rows.size()] = data.size() - op.terms;
            for (auto& col : columns) {
                op.largest_column = std::max(op.largest_column, Real(*std::max_element(col.begin(), col.end())));
            }
            if (op.largest_column > 1 + numerics().check_table_sum) {
                throw std::runtime_error("non-passive native transfer column");
            }
            for (Real share : onward) {
                data.push_back(std::bit_cast<uint32_t>(share));
            }
        }

        void encode(const gaze::Asset& a, const Placement& placement, NativeOperator& op, Words& data) {
            uint32_t n = op.entries;
            if (a.broad.sets.size() > 1 || a.entries.in_count() != a.entries.out_count()) {
                throw std::runtime_error("native provider needs one private set and paired entries");
            }
            Rows rows(2 * n + op.unknowns);
            auto add = [&](const SparseBlock& block, uint32_t dst, uint32_t src) {
                for (size_t i = 0; i < block.vals.size(); ++i) {
                    rows.at(dst + block.rows[i]).push_back({src + block.cols[i], block.vals[i]});
                }
            };
            // A closed-form ring stores many revisits in one coefficient.
            // Recover the one-event blocks so every GPU step is passive.
            auto append = [&](const std::vector<Block>& blocks) {
                for (const auto& b : blocks) {
                    if (b.arrival == Arrival::KEPT || b.from.kind == SetKind::PRODUCT ||
                        b.to.kind == SetKind::PRODUCT) {
                        continue;
                    }
                    add(std::get<SparseBlock>(b.payload), b.to.kind == SetKind::OUT ? 0 : 2 * n,
                        b.from.kind == SetKind::IN ? 0 : 3 * n);
                }
            };
            if (a.rings.empty()) {
                append(a.broad.blocks);
            } else {
                append(a.bound.field.blocks);
                append(a.turned);
            }
            add(a.through, n, 0);
            surface_rows(a, placement, op, rows);
            pack(rows, op, data);
        }

        // Each entry points to its source piece. Each face grid bucket
        // indexes just the contact polygons intersecting that bucket.
        void geometry(const CellGeometry& g, const CellEntries& e, NativeOperator& op, Words& data,
                      const std::vector<gaze::OtherSide>& across) {
            op.entry_faces.resize(op.entries);
            op.pieces = data.size();
            data.resize(data.size() + op.entries);
            op.faces = data.size();
            data.resize(data.size() + 3 * g.faces.size());
            Words planes;
            for (size_t f = 0; f < g.faces.size(); ++f) {
                const auto& grid = g.faces[f].grid;
                data[op.faces + 3 * f] = grid.nu;
                data[op.faces + 3 * f + 1] = grid.nv;
                data[op.faces + 3 * f + 2] = data.size();
                std::vector<Words> buckets(grid.nu * grid.nv);
                for (size_t i = 0; i < e.pieces.size(); ++i) {
                    const EntryPiece& p = e.pieces[i];
                    if (p.face != static_cast<int>(f)) {
                        continue;
                    }
                    const EntryGroup& group = e.out_group[i];
                    if (group.first != e.in_group[i].first || group.count != int(op.squares * op.squares)) {
                        throw std::runtime_error("native provider requires paired directional bins");
                    }
                    // Coincident faces have an exact neighbour from the contact cut.
                    // Store it before the polygon header so all other offsets stay local.
                    planes.push_back(uint32_t(across.at(i).cell));
                    planes.push_back(uint32_t(across.at(i).face));
                    uint32_t offset = planes.size();
                    for (int j = 0; j < group.count; ++j) {
                        data[op.pieces + group.first + j] = offset;
                        op.entry_faces[group.first + j] = f;
                    }
                    buckets.at(p.iu + p.iv * grid.nu).push_back(offset);
                    planes.insert(planes.end(), {uint32_t(f), uint32_t(group.first), uint32_t(p.polygons.size())});
                    Real sum = 0;
                    for (const auto& polygon : p.polygons) {
                        sum += area(polygon);
                    }
                    for (const auto& polygon : p.polygons) {
                        planes.push_back(polygon.size());
                        planes.push_back(std::bit_cast<uint32_t>(area(polygon) / sum));
                        for (auto v : polygon) {
                            planes.insert(planes.end(), {std::bit_cast<uint32_t>(v.x), std::bit_cast<uint32_t>(v.y)});
                        }
                    }
                }
                size_t base = data.size();
                data.resize(base + buckets.size() + 1);
                for (size_t j = 0; j < buckets.size(); ++j) {
                    data[base + j] = data.size();
                    data.insert(data.end(), buckets[j].begin(), buckets[j].end());
                }
                data[base + buckets.size()] = data.size();
            }
            op.planes = data.size();
            data.insert(data.end(), planes.begin(), planes.end());
        }

        // Link each triangle to its clipped P9 chart fragments. A face triangle
        // can span many entry pieces, with a different support on each.
        void landing_index(const full::Layout& layout, size_t j, NativeOperator& op, Words& data) {
            const auto& info = layout.cells[j];
            const uint32_t end = j + 1 < layout.cells.size() ? layout.cells[j + 1].pieces : layout.pieces.size();
            uint32_t lo = UINT32_MAX, hi = 0;
            for (uint32_t i = info.pieces; i < end; ++i) {
                auto tri = layout.pieces[i].tri;
                lo = std::min(tri, lo);
                hi = std::max(tri + 1, hi);
            }
            if (!hi || op.patches.empty()) {
                return;
            }
            const uint32_t offset = op.landing = data.size();
            data.insert(data.end(), {lo, hi, std::bit_cast<uint32_t>(info.origin.x),
                                     std::bit_cast<uint32_t>(info.origin.y), std::bit_cast<uint32_t>(info.origin.z)});
            data.resize(data.size() + hi - lo);
            for (uint32_t i = info.pieces; i < end; ++i) {
                const auto& piece = layout.pieces[i];
                uint32_t head = offset + 5 + piece.tri - lo;
                for (uint32_t k = piece.first; k < piece.end; ++k) {
                    auto& f = layout.fragments[k];
                    auto local = [&](int patch) {
                        if (patch < 0) {
                            return UINT32_MAX;
                        }
                        int state = layout.patches[patch].first - info.entry_end;
                        return uint32_t(layout.bindings[j].patches->patch_of_leaving(state));
                    };
                    uint32_t next = data[head];
                    data[head] = data.size();
                    data.insert(data.end(), {next, local(f.front), local(f.back), f.end - f.first});
                    for (uint32_t l = f.first; l < f.end; ++l) {
                        for (auto value : layout.planes[l]) {
                            data.push_back(std::bit_cast<uint32_t>(value));
                        }
                    }
                }
            }
        }

        class Accelerated final : public CellOperatorProvider {
        public:
            Accelerated(const VkContext& context, const Scene& s, const GpuScene& g, const Carrier& c,
                        KindChoice choice, int squares, FieldBuildCounts counts)
                : ctx(context), scene(s), gpu(g), carrier(c), space(c), kind(choice), k(squares), builder(counts) {}

            void prepare(std::span<const int> ids) override {
                auto owner = std::make_shared<native::FullBatch>(ctx, scene, gpu, carrier, space, ids, kind, k, builder,
                                                                 profile);
                auto& batch = *owner;
                for (int id : ids) {
                    batches[id] = owner;
                }
                packed.clear();
                packed.resize(ids.size());
                index.clear();
                for (size_t j = 0; j < ids.size(); ++j) {
                    index.emplace(ids[j], j);
                }
                native::Stopwatch timer;
                native::for_cells(ids.size(), [&](size_t j) {
                    auto& [op, data] = packed[j];
                    const auto& cell = batch.cells[j];
                    const auto& e = batch.assembly.cell_entries[j];
                    const auto& set = *batch.layout->bindings[j].patches;
                    uint32_t n = op.entries = e.in_count(), m = op.unknowns = set.leaving_count();
                    op.squares = cell.geometry.K;
                    Rows rows(2 * n + m + set.count());
                    batch.rows(j, [&](uint32_t row, uint32_t col, Colour weight) {
                        rows.at(row).push_back({col, weight});
                        if (row < n && col >= 3 * n) {
                            // Reverse E_z to recover S_x before material response,
                            // including incidence at a perfectly absorbing patch.
                            const int l = col - 3 * n, p = set.patch_of_leaving(l);
                            uint32_t in =
                                batch.layout
                                    ->nodes[batch.layout->cells[j].first + e.out_group[e.out_ref[row].piece].first +
                                            reversed_square(e.out_ref[row].square, op.squares)]
                                    .col -
                                batch.assembly.numbering.in_global[j].front();
                            Real area = set.patch(p).measure;
                            if (area > 0) {
                                rows.at(2 * n + m + p)
                                    .push_back({in, (set.state_measure(l) / e.in_measure[in] / area) * weight});
                            }
                        }
                    });
                    for (int p = 0; p < set.count(); ++p) {
                        const auto& patch = set.patch(p);
                        auto& field = op.patches.emplace_back();
                        auto at = cell.placement.to_world(patch.centroid);
                        auto normal = cell.placement.to_world_direction(patch.frame.m);
                        auto u = cell.placement.to_world_direction(patch.frame.t1);
                        auto v = cell.placement.to_world_direction(patch.frame.t2);
                        field.pad0 = set.leaving_first(p);
                        field.pad1 = patch.uniform ? 1 : set.square_count();
                        for (int d = 0; d < 3; ++d) {
                            field.centroid[d] = at[d];
                            field.normal[d] = normal[d];
                            field.u_axis[d] = u[d];
                            field.v_axis[d] = v[d];
                        }
                        field.area = patch.area;
                        field.radius = std::sqrt(patch.area / PI);
                    }
                    CellVectors support;
                    std::vector<char> dark(m);
                    support.dark_private.push_back(dark);
                    cell.callbacks.items.at("support").run(support);
                    pack(rows, op, data);
                    geometry(cell.geometry, e, op, data, batch.across[j]);
                    landing_index(*batch.layout, j, op, data);
                });
                profile.pack = timer.ms();
                batch.ptr = {};
                batch.value = {};
                batch.col = {};
                batch.ops = {};
            }
            void evict(int id) override { batches.erase(id); }
            GpuFlightField project(const VkContext&, const GpuScene&, std::span<const NativeField> fields) override {
                std::map<native::FullBatch*, std::map<int, NativeField>> active;
                for (auto f : fields) {
                    active[batches.at(f.id).get()].emplace(f.id, f);
                }
                front::Complement light;
                light.cells.resize(carrier.count());
                native::Stopwatch timer;
                for (auto& [batch, slots] : active) {
                    native::gpu_arrivals(*batch, slots, light);
                }
                profile.arrivals = timer.ms();
                timer = {};
                auto result = upload_flight_field(ctx, scene, carrier, {}, {}, &light, gpu);
                profile.flight = timer.ms();
                return result;
            }
            NativeOperator supply(const VkContext& context, int id) override {
                auto& [op, data] = packed.at(index.at(id));
                native::Stopwatch timer;
                op.storage = context.create_device_buffer(data, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
                profile.upload += timer.ms();
                Words{}.swap(data);
                return std::move(op);
            }

        private:
            const VkContext& ctx;
            const Scene& scene;
            const GpuScene& gpu;
            const Carrier& carrier;
            gaze::SpaceIndex space;
            KindChoice kind;
            int k;
            FieldBuildCounts builder;
            std::map<int, std::shared_ptr<native::FullBatch>> batches;
            std::map<int, size_t> index;
            std::vector<std::pair<NativeOperator, Words>> packed;
        };
        class Measured final : public CellOperatorProvider {
        public:
            Measured(gaze::World& w, const Scene* s) : world(w), scene(s), space(w.carrier()) {}
            GpuFlightField project(const VkContext& ctx, const GpuScene& gpu,
                                   std::span<const NativeField> fields) override {
                return scene ? native::host_projection(ctx, *scene, gpu, world, fields) : GpuFlightField{};
            }
            void prepare(std::span<const int> ids) override { world.make_assets({ids.begin(), ids.end()}); }
            NativeOperator supply(const VkContext& ctx, int id) override {
                const auto& a = world.asset(id);
                const auto& c = world.cell(id);
                NativeOperator op{};
                op.entries = a.entries.in_count();
                op.unknowns = a.broad.sets.empty() ? 0 : a.broad.sets.front().count;
                op.squares = c.geometry.K;
                op.largest_row = a.largest_row;
                op.excess_rows = a.rows_above_one;
                Words data;
                encode(a, c.placement, op, data);
                geometry(c.geometry, a.entries, op, data, native::cut(world.carrier(), space, id).across);
                // Direct light leaves via the photon queue. Only light with
                // an event inside the emitting cell enters diffuse transport.
                const auto& again = a.emitted_apart[gaze::SCATTERED];
                if (!again.empty()) {
                    op.emission = data.size();
                    for (Colour w : again) {
                        data.insert(data.end(), {std::bit_cast<uint32_t>(w.x), std::bit_cast<uint32_t>(w.y),
                                                 std::bit_cast<uint32_t>(w.z)});
                    }
                }
                op.storage = ctx.create_device_buffer(data, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
                return op;
            }

        private:
            gaze::World& world;
            const Scene* scene;
            gaze::SpaceIndex space;
        };
    }  // namespace
    std::shared_ptr<bolt::detail::FormulaBatch> native_batch(const VkContext& ctx, const Scene& scene,
                                                             const GpuScene& gpu, KindChoice& kind, int k) {
        OperatorFullGpu probe(ctx, scene, gpu);
        if (!probe.attach(kind, k)) {
            return {};
        }
        auto binding = std::make_shared<native::BatchBinding>();
        kind.lattice.batch = binding;
        return binding;
    }
    std::unique_ptr<CellOperatorProvider> operator_full_provider(const VkContext& ctx, const Scene& scene,
                                                                 const GpuScene& gpu, const Carrier& carrier,
                                                                 KindChoice kind, int k, FieldBuildCounts counts) {
        return std::make_unique<Accelerated>(ctx, scene, gpu, carrier, kind, k, counts);
    }
    std::unique_ptr<CellOperatorProvider> native_provider(gaze::World& world, const Scene* scene) {
        return std::make_unique<Measured>(world, scene);
    }
}  // namespace bolt::vk
