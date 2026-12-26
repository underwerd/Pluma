#include "bolt/vulkan/snapshot_gpu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

namespace bolt::vk {
    namespace {
        static_assert(std::endian::native == std::endian::little && sizeof(Real) == 4 && sizeof(int) == 4);
        static_assert(sizeof(Colour) == 12 && sizeof(SpotLamp) == 44 && sizeof(RegionFace) == 48);
        constexpr size_t file_limit = 8ull << 30, table_limit = 2ull << 30;
        constexpr uint32_t cell_limit = 1024, item_limit = 1u << 22;
        struct Header {
            char magic[8] = {'P', 'L', 'U', 'M', 'A', 'G', 'P', 'U'};
            uint32_t version = 2, endian = 0x01020304;
            uint64_t bytes = 0;
            uint32_t crc = 0, header_crc = 0;
        };
        static_assert(sizeof(Header) == 32 && offsetof(Header, header_crc) == 28);

        void require(bool ok, const char* why) {
            if (!ok)
                throw std::runtime_error(std::string("GPU snapshot: ") + why);
        }

        // Keep a standard IEEE CRC32 while splitting large tables into independent chunks.
        uint32_t checksum(const void* data, size_t bytes) {
            const auto* p = static_cast<const Bytef*>(data);
            constexpr size_t chunk = 2u << 20;
            if (bytes <= chunk)
                return crc32(0, p, bytes);
            std::vector<uint32_t> sums((bytes + chunk - 1) / chunk);
#pragma omp parallel for schedule(static) num_threads(8)
            for (size_t i = 0; i < sums.size(); ++i)
                sums[i] = crc32(0, p + i * chunk, std::min(chunk, bytes - i * chunk));
            uint32_t sum = sums.front();
            for (size_t i = 1; i < sums.size(); ++i)
                sum = crc32_combine(sum, sums[i], std::min(chunk, bytes - i * chunk));
            return sum;
        }

        struct Writer {
            FILE* file;
            Header header{};

            void transfer(const void* p, size_t n) {
                require(n <= file_limit - sizeof(Header) - header.bytes, "file too large");
                require(std::fwrite(p, 1, n, file) == n, "write failed");
                if (n > (2u << 20))
                    header.crc = crc32_combine(header.crc, checksum(p, n), n);
                else
                    header.crc = crc32(header.crc, static_cast<const Bytef*>(p), n);
                header.bytes += n;
            }

            template <class V> void count(const V& v, size_t max, size_t) {
                require(v.size() <= max, "too many elements");
                const uint32_t size = v.size();
                transfer(&size, sizeof(size));
            }
        };

        struct Decoder {
            std::span<const std::byte> data;
            size_t budget = file_limit;
            std::vector<std::future<void>> pending;

            void transfer(void* p, size_t n) {
                require(n <= data.size(), "truncated data");
                std::memcpy(p, data.data(), n);
                data = data.subspan(n);
            }

            template <class T> uint32_t length(size_t max, size_t stride) {
                uint32_t size;
                transfer(&size, sizeof(size));
                require(size <= max && size <= data.size() / stride && size <= budget / sizeof(T),
                        "invalid table size");
                budget -= size * sizeof(T);
                return size;
            }

            template <class V> void count(V& v, size_t max, size_t stride) {
                v.resize(length<typename V::value_type>(max, stride));
            }

            // Only flat arrays may be deferred. All enclosing containers reach their
            // final size before we take references to their elements.
            template <class T> void array(std::vector<T>& v) {
                const size_t n = length<T>(table_limit / sizeof(T), sizeof(T));
                if (!n)
                    return;
                const auto src = data.first(n * sizeof(T));
                data = data.subspan(src.size());
                auto copy = [&v, n, src] {
                    v.resize(n);
                    std::memcpy(v.data(), src.data(), src.size());
                };
                if (src.size() < (1u << 20))
                    copy();
                else
                    pending.push_back(std::async(std::launch::deferred, copy));
            }

            void finish() {
                // Run within a bounded team. Rethrow allocation failures on the calling thread.
#pragma omp parallel for schedule(dynamic) num_threads(8) if (pending.size() > 1)
                for (size_t i = 0; i < pending.size(); ++i)
                    pending[i].wait();
                for (auto& job : pending)
                    job.get();
            }
        };

        template <class IO, class... T> void fields(IO& io, T&... x) {
            static_assert((std::is_trivially_copyable_v<T> && ...));
            (io.transfer(&x, sizeof(x)), ...);
        }

        template <class IO, class V> void table(IO& io, V& v) {
            using T = typename V::value_type;
            static_assert(std::is_trivially_copyable_v<T>);
            if constexpr (std::is_same_v<IO, Decoder>) {
                io.array(v);
            } else {
                io.count(v, table_limit / sizeof(T), sizeof(T));
                if (!v.empty())
                    io.transfer(v.data(), v.size() * sizeof(T));
            }
        }

        template <class IO, class... V> void tables(IO& io, V&... v) {
            (table(io, v), ...);
        }

        // This is the on-disk field order. Encode variable-sized objects and bools explicitly.
        // Rectangles and both tangent axes suffice for Region::face(), frame() and Interface::plane().
        template <class IO, class S> void archive(IO& io, S& s) {
            io.count(s.name, 255, 1);
            if (!s.name.empty())
                io.transfer(s.name.data(), s.name.size());
            fields(io, s.camera, s.n, s.K, s.g, s.reps, s.check_interval, s.max_rounds, s.stream, s.fp16,
                   s.with_caustics, s.subgroup_size, s.mean, s.cpu_u_rel_l2, s.cpu_setup_ms, s.image_crc, s.info);
            tables(io, s.reference_u, s.vertices, s.triangles, s.materials, s.textures, s.texels, s.srgb, s.rough,
                   s.area, s.points, s.spots, s.suns, s.sky, s.region_vertices, s.face_of_tri, s.region_faces,
                   s.offsets, s.region_offsets, s.bounds, s.shadow_lamps, s.opaque_triangles);

            auto& a = s.transport;
            auto& f = a.faces;
            auto& num = a.numbering;
            fields(io, num.entry_count, num.unknown_count);
            tables(io, a.face_cell_of, a.handover.rows, a.handover.cols, a.handover.vals, f.cell_K, f.face_start,
                   f.face_nu, f.face_nv, f.piece_entry_start);
            io.count(f.regions, cell_limit, 8);
            for (auto& region : f.regions) {
                table(io, region.rectangles);
                io.count(region.planes, 65536, 48);
                for (auto& plane : region.planes) {
                    fields(io, plane.normal, plane.point, plane.u, plane.v);
                    if constexpr (std::is_same_v<IO, Decoder>)
                        plane.own_v = true;
                }
            }
            io.count(f.parts, item_limit, 1);
            for (auto& part : f.parts) {
                uint8_t shared = part.shared;
                fields(io, shared);
                require(shared <= 1, "invalid part flag");
                if constexpr (std::is_same_v<IO, Decoder>)
                    part.shared = shared;
            }
            io.count(f.pieces, item_limit, 16);
            for (auto& piece : f.pieces) {
                fields(io, piece.cell, piece.face, piece.part);
                io.count(piece.polygons, item_limit, 4);
                for (auto& poly : piece.polygons)
                    table(io, poly);
            }
            io.count(f.grid, item_limit, 4);
            for (auto& face : f.grid) {
                io.count(face, item_limit, 4);
                for (auto& bin : face)
                    table(io, bin);
            }

            auto buckets = [&](auto& b) {
                fields(io, b.total_rows, b.non_empty_rows, b.empty_rows, b.b1_offset, b.b1_count, b.b8_offset,
                       b.b8_count, b.b32_offset, b.b32_count, b.b1_nnz, b.b8_nnz, b.b32_nnz, b.total_nnz);
            };
            fields(io, s.has_relation);
            table(io, s.is_in);
            for (auto* link : {&s.relation, &s.h}) {
                tables(io, link->rows, link->columns, link->weights, link->records);
                buckets(link->buckets);
            }
            tables(io, s.source, s.laid_in, s.cells, s.targets, s.rows, s.columns, s.weights, s.records);
            buckets(s.buckets);
            tables(io, s.ranges, s.patches, s.irradiance, s.grids, s.voxels, s.refs, s.sides, s.samples, s.places);
            fields(io, s.projected, s.place_draws, s.beams, s.sheets);
        }

        template <class T> void offsets(const std::vector<T>& v, size_t n, size_t end) {
            require(v.size() == n + 1 && v.front() == 0 && size_t(v.back()) == end &&
                        std::is_sorted(v.begin(), v.end()),
                    "invalid offset table");
        }
        template <class T> void indices(const std::vector<T>& v, size_t n) {
            require(std::all_of(v.begin(), v.end(), [n](T x) { return size_t(x) < n; }), "index out of range");
        }

        void validate_transport(const FrameSnapshot& s) {
            const auto& a = s.transport;
            const auto& f = a.faces;
            const auto& num = a.numbering;
            const auto& ho = a.handover;
            require(num.entry_count > 0 && num.unknown_count >= num.entry_count && num.unknown_count <= (1 << 22),
                    "invalid numbering");
            const size_t e = num.entry_count, n = num.unknown_count;
            require(a.face_cell_of.size() == s.cells.size() && s.is_in.size() == n && s.has_relation <= 1,
                    "inconsistent cell numbering or IN mask");
            indices(s.is_in, 2);
            require(ho.rows.size() == ho.vals.size() && ho.cols.size() == ho.vals.size(), "invalid handover");
            indices(ho.rows, e);
            indices(ho.cols, e);
            const size_t regions = f.regions.size(), faces = f.grid.size();
            require(regions && f.cell_K.size() == regions && f.face_nu.size() == faces && f.face_nv.size() == faces,
                    "invalid transport region sizes");
            offsets(f.face_start, regions, faces);
            offsets(f.piece_entry_start, f.pieces.size(), e);
            for (int c : a.face_cell_of)
                require(c == -1 || size_t(c) < regions, "bad face cell");
            for (size_t c = 0; c < regions; ++c) {
                const auto& r = f.regions[c];
                require(!r.planes.empty() && r.planes.size() == r.rectangles.size() &&
                            r.planes.size() == size_t(f.face_count(c)) && f.cell_K[c] > 0 && f.cell_K[c] <= 1000,
                        "invalid region faces");
            }
            for (size_t i = 0; i < f.pieces.size(); ++i) {
                const auto& p = f.pieces[i];
                require(size_t(p.cell) < regions && p.face >= 0 && p.face < f.face_count(p.cell) &&
                            size_t(p.part) < f.parts.size() &&
                            f.piece_entry_start[i + 1] - f.piece_entry_start[i] == 2 * f.squares_of(p.cell),
                        "invalid piece or entry range");
            }
            for (size_t i = 0; i < faces; ++i) {
                require(f.face_nu[i] > 0 && f.face_nv[i] > 0 && size_t(f.face_nu[i]) * f.face_nv[i] == f.grid[i].size(),
                        "invalid face grid");
                for (const auto& bin : f.grid[i]) {
                    indices(bin, f.pieces.size());
                    for (int id : bin) {
                        const auto& p = f.pieces[id];
                        require(size_t(f.face_index(p.cell, p.face)) == i, "piece on wrong face");
                    }
                }
            }

            auto check_buckets = [](const RowBuckets& b, size_t rows, size_t nnz, size_t records) {
                require(b.total_nnz == nnz && b.total_rows == rows && b.non_empty_rows == records &&
                            b.non_empty_rows + size_t(b.empty_rows) == rows && !b.b1_offset &&
                            b.b8_offset == b.b1_count && b.b32_offset == size_t(b.b8_offset) + b.b8_count &&
                            size_t(b.b32_offset) + b.b32_count == b.non_empty_rows,
                        "invalid row buckets");
            };
            require(s.has_relation || s.relation.columns.empty(), "unexpected G columns");
            for (const auto* link : {&s.relation, &s.h}) {
                const bool scalar = link == &s.h;
                const size_t count = scalar ? e : n, nnz = link->columns.size();
                offsets(link->rows, count, nnz);
                indices(link->columns, count);
                const size_t words = scalar ? (s.fp16 ? (nnz + 1) / 2 : nnz) : nnz * (s.fp16 ? 2 : 4);
                require(link->weights.size() == words, "bad packed link size");
                check_buckets(link->buckets, count, nnz, link->records.size());
                for (const auto& r : link->records)
                    require(r.target < count && r.cell == r.target && r.begin < r.end &&
                                r.begin == link->rows[r.target] && r.end == link->rows[r.target + 1],
                            "bad link bucket");
            }

            require(s.source.size() == n && (s.laid_in.empty() || s.laid_in.size() == n) && s.reference_u.size() == n &&
                        !s.cells.empty(),
                    "invalid solver vectors");
            const size_t rows = s.targets.size(), nnz = s.columns.size();
            offsets(s.rows, rows, nnz);
            indices(s.targets, n);
            indices(s.columns, n);
            require(s.weights.size() == nnz * (s.fp16 ? 2 : 4), "invalid F weights");
            check_buckets(s.buckets, rows, nnz, s.records.size());
            for (const auto& c : s.cells)
                require(size_t(c.row_begin) + c.row_count <= rows && size_t(c.nnz_begin) + c.nnz_count <= nnz,
                        "invalid cell slice");
            for (const auto& row : s.records)
                require(row.begin < row.end && row.end <= nnz && row.target < n && row.cell < s.cells.size(),
                        "invalid F bucket");
        }

        void validate(const FrameSnapshot& s) {
            const auto& m = s.info;
            const size_t t = m.triangle_count, c = m.cell_count;
            require(!s.name.empty() && s.name != "." && s.name != ".." &&
                        s.name.find_first_of("/\\") == std::string::npos && s.name.find('\0') == std::string::npos,
                    "invalid scene name");
            require(s.camera.width && s.camera.height && s.camera.width <= 16384 && s.camera.height <= 16384 &&
                        size_t(s.camera.width) * s.camera.height <= (1u << 25) && s.n > 0 && s.n <= 1000 && s.K > 0 &&
                        s.K <= 1000 && s.g > 0 && s.g <= 64 && s.reps > 0 && s.reps <= 1024 && s.max_rounds > 0 &&
                        s.max_rounds <= 1000000 && s.check_interval > 0 && s.fp16 <= 1 && s.with_caustics <= 1 &&
                        s.subgroup_size && std::isfinite(s.mean) && std::isfinite(s.cpu_u_rel_l2) &&
                        std::isfinite(s.cpu_setup_ms),
                    "invalid camera or settings");
            require(c && c <= cell_limit && t && t == s.triangles.size() && s.vertices.size() == t * 3 &&
                        s.materials.size() == m.material_count && s.textures.size() == m.texture_count &&
                        s.area.size() == m.area_light_count && s.points.size() == m.point_lamp_count &&
                        s.spots.size() == m.spot_lamp_count && s.spots.size() == s.shadow_lamps.size() &&
                        s.spots.size() <= 256 && s.suns.size() == m.directional_lamp_count && s.srgb.size() == 256 &&
                        s.rough.size() == 3 * 48 * 49 && m.sky_width <= 65536 && m.sky_height <= 65536 &&
                        s.sky.size() == size_t(m.sky_width) * m.sky_height * 3 && s.bounds.size() == c,
                    "inconsistent scene counts");
            for (const auto& tex : s.textures)
                require(!tex.texel_offset_hi && tex.width > 0 && tex.height > 0 &&
                            tex.texel_offset_lo + size_t(tex.width) * tex.height <= s.texels.size(),
                        "bad texture range");
            for (const auto& mat : s.materials)
                for (int id : {mat.base_texture, mat.normal_texture, mat.opacity_texture, mat.coat_factor_texture,
                               mat.coat_roughness_texture})
                    require(id == -1 || size_t(id) < s.textures.size(), "bad texture index");
            for (const auto& tri : s.triangles)
                require(size_t(tri.cell) < c && size_t(tri.material) < s.materials.size() &&
                            (tri.light_idx == -1 || size_t(tri.light_idx) < s.area.size()),
                        "bad triangle metadata");
            for (const auto& light : s.area)
                require(size_t(light.tri_idx) < t, "bad emitter index");
            indices(s.opaque_triangles, t);
            require(!s.face_of_tri.empty() && s.region_faces.size() == m.region_face_count &&
                        s.region_vertices.size() == 3 * s.face_of_tri.size(),
                    "invalid region hull");
            offsets(s.offsets, c, t);
            offsets(s.region_offsets, c, s.face_of_tri.size());
            indices(s.face_of_tri, s.region_faces.size());
            for (const auto& face : s.region_faces)
                require(size_t(face.cell) < c && face.face >= 0, "bad region mapping");
            validate_transport(s);

            require(s.grids.size() == s.ranges.size() && s.ranges.size() >= c && s.irradiance.size() == t &&
                        !s.voxels.empty(),
                    "invalid Flight field");
            offsets(s.voxels, s.voxels.size() - 1, s.refs.size());
            indices(s.refs, s.patches.size());
            for (size_t i = 0; i < s.grids.size(); ++i) {
                const auto& range = s.ranges[i];
                const auto* d = s.grids[i].dims_cell_offset;
                require(size_t(range.patch_begin) + range.patch_count <= s.patches.size() && d[0] <= 16 && d[1] <= 16 &&
                            d[2] <= 16 && size_t(d[3]) + d[0] * d[1] * d[2] < s.voxels.size(),
                        "bad patch or voxel range");
            }
            require(s.sides.size() == (s.samples.empty() ? 0 : t) && s.projected <= s.samples.size() &&
                        (s.with_caustics || (s.samples.empty() && s.places.empty())),
                    "bad caustic table");
            for (const auto& pair : s.sides)
                for (size_t side : {0u, 2u}) {
                    const size_t k = pair[side + 1];
                    require(k <= 65535 && pair[side] + k * (k + 1) / 2 <= s.samples.size(), "bad caustic lattice");
                }
        }

        // VkContext allocates one non-dedicated device-local memory object per SSBO at offset zero.
        // Flight and F lack TRANSFER_SRC usage. Bind a temporary read-only transfer view to the same
        // storage after checking both the allocation size and memory type. Never copy buffer padding.
        template <class T> void capture(const VkContext& ctx, const GpuBuffer& src, std::vector<T>& dst, size_t count) {
            if (!count)
                return;
            require(count <= table_limit / sizeof(T) && count * sizeof(T) <= src.size, "capture size mismatch");
            dst.resize(count);
            VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            ci.size = src.size;
            ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            GpuBuffer view;
            BOLT_VK_CHECK(vkCreateBuffer(ctx.device(), &ci, nullptr, &view.handle));
            try {
                VkMemoryRequirements original{}, alias{};
                vkGetBufferMemoryRequirements(ctx.device(), src.handle, &original);
                vkGetBufferMemoryRequirements(ctx.device(), view.handle, &alias);
                const auto type = ctx.find_memory_type(original.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                require(alias.size <= original.size && (alias.memoryTypeBits & (1u << type)),
                        "incompatible transfer view");
                BOLT_VK_CHECK(vkBindBufferMemory(ctx.device(), view.handle, src.memory, 0));
                ctx.download_buffer(view, dst.data(), count * sizeof(T));
            } catch (...) {
                ctx.destroy_buffer(view);
                throw;
            }
            ctx.destroy_buffer(view);
        }
    }  // namespace

    void capture_tables(FrameSnapshot& s, const VkContext& ctx, const Scene& scene, const GpuScene& gpu,
                        const AssembledScene& assembled, const GpuCellAssetTable& assets, const GpuFlightField& field,
                        const GpuUnfoundCaustics& caustics) {
        const auto& m = gpu.info;
        s.info = m;
        s.camera = make_gpu_camera(scene.camera, m.scene_radius);
        s.subgroup_size = ctx.features().subgroup_size;
        s.fp16 = assets.fp16_weights;
        s.triangles = gpu.host_tri_meta;
        s.region_faces = gpu.host_region_faces;
        s.offsets = gpu.host_cell_tri_offset;
        s.shadow_lamps = scene.spots;
        auto read = [&](const GpuBuffer& src, auto& dst, size_t count) { capture(ctx, src, dst, count); };
        read(gpu.tri_vertices, s.vertices, 3ull * m.triangle_count);
        read(gpu.materials, s.materials, m.material_count);
        read(gpu.textures, s.textures, m.texture_count);
        size_t pixels = 0;
        for (const auto& tex : s.textures)
            pixels += size_t(tex.width) * tex.height;
        read(gpu.texels, s.texels, pixels);
        read(gpu.srgb_lut, s.srgb, 256);
        read(gpu.rough_tables, s.rough, gpu.rough_tables.size / sizeof(float));
        read(gpu.area_lights, s.area, m.area_light_count);
        read(gpu.point_lamps, s.points, m.point_lamp_count);
        read(gpu.spot_lamps, s.spots, m.spot_lamp_count);
        read(gpu.directional_lamps, s.suns, m.directional_lamp_count);
        read(gpu.sky_rgb, s.sky, scene.sky.rgb.size());
        read(gpu.cell_region_tri_offset, s.region_offsets, m.cell_count + 1);
        read(gpu.region_vertices, s.region_vertices, 3ull * s.region_offsets.back());
        read(gpu.region_face_of_tri, s.face_of_tri, s.region_offsets.back());
        s.bounds.resize(m.cell_count);
        for (size_t i = 0; i < s.triangles.size(); ++i) {
            const auto& tri = s.triangles[i];
            auto& b = s.bounds.at(tri.cell);
            for (const auto* p : {tri.p0, tri.p1, tri.p2}) {
                for (int j = 0; j < 3; ++j) {
                    b.aabb_min[j] = b.aabb_min[3] ? std::min(b.aabb_min[j], p[j]) : p[j];
                    b.aabb_max[j] = b.aabb_min[3] ? std::max(b.aabb_max[j], p[j]) : p[j];
                }
                b.aabb_min[3] = 1;
            }
            if (scene.materials.at(tri.material).opacity.mode == AlphaMode::OPAQUE)
                s.opaque_triangles.push_back(i);
        }

        auto& a = s.transport;
        a.numbering.entry_count = assembled.numbering.entry_count;
        a.numbering.unknown_count = assembled.numbering.unknown_count;
        a.face_cell_of = assembled.face_cell_of;
        a.handover = assembled.handover;
        const auto& src = assembled.faces;
        auto& f = a.faces;
        f.cell_K = src.cell_K;
        f.face_start = src.face_start;
        f.face_nu = src.face_nu;
        f.face_nv = src.face_nv;
        f.piece_entry_start = src.piece_entry_start;
        f.grid = src.grid;
        f.pieces = src.pieces;
        f.parts.resize(src.parts.size());
        for (size_t i = 0; i < f.parts.size(); ++i)
            f.parts[i].shared = src.parts[i].shared;
        for (const auto& region : src.regions) {
            auto& dst = f.regions.emplace_back();
            for (int i = 0; i < region.face_count(); ++i) {
                const auto rect = region.face(i);
                const auto frame = region.frame(i);
                dst.rectangles.push_back(rect);
                dst.planes.push_back({frame.m, rect.origin, frame.t1, true, frame.t2});
            }
        }
        s.targets = assets.host_row_target;
        s.rows = assets.host_row_ptr;
        s.records = assets.host_bucket_info;
        s.buckets = assets.buckets;
        read(assets.cell_descs, s.cells, assets.cell_count);
        read(assets.col_idx, s.columns, assets.total_nnz);
        read(s.fp16 ? assets.val_rgb_f16 : assets.val_rgb, s.weights, size_t(assets.total_nnz) * (s.fp16 ? 2 : 4));

        read(field.cell_ranges, s.ranges, field.cell_ranges.size / sizeof(GpuCellFieldRange));
        read(field.patches, s.patches, field.total_patches);
        read(field.tri_field_irradiance, s.irradiance, m.triangle_count);
        read(field.grid_descs, s.grids, s.ranges.size());
        read(field.grid_voxel_ptr, s.voxels, field.total_grid_voxels + 1);
        read(field.grid_patch_idx, s.refs, field.total_grid_refs);
        require(!caustics.per_hit && !field.calibrated_count, "unsupported Flight variant");
        read(caustics.triangles, s.sides, caustics.triangle_count);
        read(caustics.samples, s.samples, caustics.sample_count);
        read(caustics.places, s.places, caustics.place_count);
        s.projected = caustics.projected;
        s.place_draws = caustics.place_draws;
        s.beams = caustics.beams;
        s.sheets = caustics.sheets;
    }

    void capture_links(FrameSnapshot& s, const VkContext& ctx, const GpuTransportLinks& links) {
        require(s.fp16 == links.fp16_weights, "inconsistent transport precision");
        s.has_relation = links.has_relation;
        capture(ctx, links.is_in_entry, s.is_in, links.unknown_count);
        auto& g = s.relation;
        g.buckets = links.g_buckets;
        capture(ctx, links.g_row_ptr, g.rows, links.unknown_count + 1);
        capture(ctx, links.g_col_idx, g.columns, links.g_nnz);
        capture(ctx, s.fp16 ? links.g_val_rgb_f16 : links.g_val_rgb, g.weights, size_t(links.g_nnz) * (s.fp16 ? 2 : 4));
        capture(ctx, links.g_bucket_info, g.records, g.buckets.non_empty_rows);
        auto& h = s.h;
        h.buckets = links.h_buckets;
        capture(ctx, links.h_row_ptr, h.rows, links.entry_count + 1);
        capture(ctx, links.h_col_idx, h.columns, links.h_nnz);
        capture(ctx, links.h_vals, h.weights, s.fp16 ? (links.h_nnz + 1) / 2 : links.h_nnz);
        capture(ctx, links.h_bucket_info, h.records, h.buckets.non_empty_rows);
    }

    uint32_t snapshot_crc(const std::vector<float>& rgb) {
        return checksum(rgb.data(), rgb.size() * sizeof(float));
    }

    void save_snapshot(const std::filesystem::path& path, const FrameSnapshot& s) {
        validate(s);
        if (path.has_parent_path())
            std::filesystem::create_directories(path.parent_path());
        std::string temp = path.string() + ".part.XXXXXX";
        int fd = mkstemp(temp.data());
        require(fd >= 0, "cannot create temporary file");
        try {
            std::unique_ptr<FILE, decltype(&std::fclose)> file(fdopen(fd, "wb"), std::fclose);
            require(file != nullptr, "cannot open temporary file");
            fd = -1;
            Writer out{file.get()};
            auto& h = out.header;
            require(std::fseek(file.get(), sizeof(h), SEEK_SET) == 0, "cannot reserve header");
            archive(out, s);
            h.header_crc = checksum(&h, offsetof(Header, header_crc));
            require(std::fseek(file.get(), 0, SEEK_SET) == 0 && std::fwrite(&h, sizeof(h), 1, file.get()) == 1,
                    "cannot write header");
            require(std::fclose(file.release()) == 0, "flush failed");
            std::filesystem::rename(temp, path);
        } catch (...) {
            if (fd >= 0)
                close(fd);
            unlink(temp.c_str());
            throw;
        }
    }

    FrameSnapshot load_snapshot(const std::filesystem::path& path) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        require(fd >= 0, "cannot open file");
        struct stat st {};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < off_t(sizeof(Header)) ||
            st.st_size > off_t(file_limit)) {
            close(fd);
            throw std::runtime_error("GPU snapshot: invalid file size or type");
        }
        const size_t size = st.st_size;
        void* ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        require(ptr != MAP_FAILED, "cannot map file");
        const auto unmap = [size](void* p) { munmap(p, size); };
        const std::unique_ptr<void, decltype(unmap)> mapping(ptr, unmap);
        Decoder in{{static_cast<const std::byte*>(ptr), size}};
        Header h, expected;
        fields(in, h);
        require(!std::memcmp(h.magic, expected.magic, sizeof(h.magic)) && h.version == expected.version &&
                    h.endian == expected.endian,
                "unsupported magic, version or byte order");
        require(h.header_crc == checksum(&h, offsetof(Header, header_crc)) && h.bytes == in.data.size(),
                "header CRC32 or payload length mismatch");
        require(h.crc == checksum(in.data.data(), in.data.size()), "payload CRC32 mismatch");
        FrameSnapshot s;
        archive(in, s);
        require(in.data.empty(), "trailing data");
        in.finish();
        validate(s);
        return s;
    }

    namespace {
        constexpr auto as_input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        constexpr auto as_build = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        constexpr auto as_read = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        constexpr auto as_write = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

        struct TempBuffer {
            const VkContext& ctx;
            GpuBuffer buf;
            ~TempBuffer() { ctx.destroy_buffer(buf); }
        };

        void barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags writes, VkPipelineStageFlags to,
                     VkAccessFlags reads) {
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = writes;
            b.dstAccessMask = reads;
            vkCmdPipelineBarrier(cmd, from, to, 0, 1, &b, 0, nullptr, 0, nullptr);
        }

        // Share a bounded staging allocation across all static scene, field and solver tables.
        class Upload {
            struct Copy {
                VkBuffer dst;
                const void* data;
                VkDeviceSize size, offset;
            };
            const VkContext& ctx;
            VkDeviceSize bytes = 0;
            std::vector<Copy> copies;
            VkPhysicalDeviceLimits limits{};

        public:
            explicit Upload(const VkContext& c) : ctx(c) {
                VkPhysicalDeviceProperties p;
                vkGetPhysicalDeviceProperties(ctx.physical_device(), &p);
                limits = p.limits;
            }

            template <class T>
            void add(GpuBuffer& dst, const std::vector<T>& v, uint64_t& total, VkBufferUsageFlags extra = 0) {
                add(dst, v.data(), v.size() * sizeof(T), total, extra);
            }
            void add(GpuBuffer& dst, const void* data, VkDeviceSize size, uint64_t& total, VkBufferUsageFlags extra) {
                require(size <= limits.maxStorageBufferRange && size % 4 == 0, "unsupported SSBO size");
                auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra;
                dst = ctx.create_buffer(size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, extra & as_input);
                total += dst.size;
                if (size) {
                    copies.push_back({dst.handle, data, size, bytes});
                    bytes += (size + 15) & ~VkDeviceSize(15);
                }
            }
            void submit() const {
                // Pinning the size of a large frame can cost more than the transfers themselves.
                // Each immediate submit waits for the GPU before reusing this window.
                const auto window = std::min<VkDeviceSize>(bytes, 16u << 20);
                TempBuffer staging{
                    ctx, ctx.create_buffer(window, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                for (VkDeviceSize base = 0; base < bytes; base += window) {
                    ctx.immediate_submit([&](VkCommandBuffer cmd) {
                        for (const auto& c : copies) {
                            const auto begin = std::max(base, c.offset);
                            const auto end = std::min(base + window, c.offset + c.size);
                            if (begin >= end)
                                continue;
                            VkBufferCopy region{begin - base, begin - c.offset, end - begin};
                            std::memcpy(static_cast<char*>(staging.buf.mapped) + region.srcOffset,
                                        static_cast<const char*>(c.data) + region.dstOffset, region.size);
                            vkCmdCopyBuffer(cmd, staging.buf.handle, c.dst, 1, &region);
                        }
                        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT);
                    });
                }
            }
        };

        // Create device-specific AS objects from the ordered, unindexed float4 vertex streams.
        // Both trees use one instance per nonempty cell and the original cell ID as the custom index.
        void build_trees(const VkContext& ctx, GpuScene& g, const std::vector<int>& region_offsets) {
            VkPhysicalDeviceAccelerationStructurePropertiesKHR props{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 dev{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            dev.pNext = &props;
            vkGetPhysicalDeviceProperties2(ctx.physical_device(), &dev);
            const VkDeviceSize mask = props.minAccelerationStructureScratchOffsetAlignment - 1u;
            VkDeviceSize bytes = 0;
            struct Request {
                VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                VkAccelerationStructureBuildGeometryInfoKHR build{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
                VkAccelerationStructureBuildRangeInfoKHR range{};
            };
            std::vector<Request> bottom, top;
            auto prepare = [&](Request& r, AccelerationStructure& as, uint32_t count,
                               VkAccelerationStructureTypeKHR type) {
                r.range.primitiveCount = count;
                auto& b = r.build;
                b.type = type;
                b.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
                b.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
                b.geometryCount = 1;
                b.pGeometries = &r.geom;
                VkAccelerationStructureBuildSizesInfoKHR sizes{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                ctx.pfn_get_as_build_sizes(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &b, &count,
                                           &sizes);
                as.buffer = ctx.create_buffer(sizes.accelerationStructureSize,
                                              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
                g.total_vram_bytes += as.buffer.size;
                VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                ci.buffer = as.buffer.handle;
                ci.size = sizes.accelerationStructureSize;
                ci.type = type;
                BOLT_VK_CHECK(ctx.pfn_create_as(ctx.device(), &ci, nullptr, &as.handle));
                VkAccelerationStructureDeviceAddressInfoKHR ai{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
                ai.accelerationStructure = as.handle;
                as.address = ctx.pfn_get_as_device_address(ctx.device(), &ai);
                b.dstAccelerationStructure = as.handle;
                b.scratchData.deviceAddress = bytes;
                bytes += (sizes.buildScratchSize + mask) & ~mask;
            };
            auto tree = [&](const GpuBuffer& vertices, const std::vector<int>& starts, bool opaque,
                            std::vector<AccelerationStructure>& blases, GpuBuffer& instances,
                            AccelerationStructure& tlas) {
                blases.resize(g.info.cell_count);
                std::vector<VkAccelerationStructureInstanceKHR> host;
                for (uint32_t i = 0; i < g.info.cell_count; ++i) {
                    const uint32_t n = starts[i + 1] - starts[i];
                    if (!n)
                        continue;
                    auto& r = bottom.emplace_back();
                    r.geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                    if (opaque)
                        r.geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
                    auto& tri = r.geom.geometry.triangles;
                    tri = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
                    tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                    tri.vertexData.deviceAddress = vertices.address + 48ull * starts[i];
                    tri.vertexStride = 16;
                    tri.maxVertex = 3u * n - 1u;
                    tri.indexType = VK_INDEX_TYPE_NONE_KHR;
                    prepare(r, blases[i], n, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
                    VkAccelerationStructureInstanceKHR instance{};
                    auto& transform = instance.transform.matrix;
                    transform[0][0] = transform[1][1] = transform[2][2] = 1;
                    instance.instanceCustomIndex = i;
                    instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
                    instance.mask = 0xffu;
                    instance.accelerationStructureReference = blases[i].address;
                    host.push_back(instance);
                }
                require(!host.empty(), "empty acceleration structure");
                instances = ctx.create_device_buffer(host, as_input, true);
                g.total_vram_bytes += instances.size;
                auto& r = top.emplace_back();
                r.geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
                r.geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
                r.geom.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
                r.geom.geometry.instances.data.deviceAddress = instances.address;
                prepare(r, tlas, host.size(), VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
            };
            tree(g.tri_vertices, g.host_cell_tri_offset, false, g.scene_blases, g.scene_instances, g.scene_tlas);
            tree(g.region_vertices, region_offsets, true, g.region_blases, g.region_instances, g.region_tlas);
            TempBuffer scratch{ctx, ctx.create_buffer(bytes + mask, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true)};
            auto timer = ctx.create_profiler(2);
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                timer.reset(cmd);
                auto build = [&](std::vector<Request>& requests, const char* label) {
                    const auto id = timer.begin(cmd, label);
                    for (auto& r : requests) {
                        // The vectors can relocate while collecting requests.
                        r.build.pGeometries = &r.geom;
                        r.build.scratchData.deviceAddress += (scratch.buf.address + mask) & ~mask;
                        const auto* range = &r.range;
                        ctx.pfn_cmd_build_as(cmd, 1, &r.build, &range);
                    }
                    timer.end(cmd, id);
                };
                barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, as_build,
                        VK_ACCESS_SHADER_READ_BIT | as_read);
                build(bottom, "blas");
                barrier(cmd, as_build, as_write, as_build, as_read | as_write);
                build(top, "tlas");
                barrier(cmd, as_build, as_write, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        as_read | VK_ACCESS_SHADER_READ_BIT);
            });
            const auto times = timer.resolve();
            g.blas_build_ms = times.at(0).milliseconds;
            g.tlas_build_ms = times.at(1).milliseconds;
        }

        // Optional precision override on an fp32 file. Match the solver's clamped ties-to-even conversion.
        uint32_t half(uint32_t x) {
            const uint32_t sign = (x >> 16) & 0x8000u;
            x &= 0x7fffffffu;
            if (x > 0x7f800000u)
                return 0;
            if (x >= 0x477fe000u)
                return sign | 0x7bffu;
            if (x <= 0x33000000u)
                return sign;
            const uint32_t shift = x < 0x38800000u ? 126u - (x >> 23) : 13u;
            const uint32_t value = x < 0x38800000u ? ((x & 0x7fffffu) | 0x800000u) : (x - 0x38000000u);
            return sign | ((value + ((1u << (shift - 1)) - 1u) + ((value >> shift) & 1u)) >> shift);
        }
    }  // namespace

    SnapshotGpu::~SnapshotGpu() {
        destroy_unfound_caustics(ctx, caustics);
        destroy_flight_field(ctx, field);
        destroy_transport_links(ctx, links);
        destroy_cell_assets(ctx, assets);
        destroy_scene(ctx, scene);
    }

    void upload_snapshot(SnapshotGpu& gpu, const FrameSnapshot& s, SnapshotStage stage, bool fp16) {
        const auto& ctx = gpu.ctx;
        require(ctx.features().ray_query && ctx.features().acceleration_structure, "ray query unavailable");
        require(ctx.features().subgroup_size == s.subgroup_size, "subgroup differs from stored bucket layout");
        require(!s.fp16 || fp16, "cannot recover fp32 weights from an fp16 dump");
        auto& g = gpu.scene;
        require(!g.tri_meta && !gpu.assets.cell_descs, "destination already in use");
        Upload upload(ctx);
        std::vector<uint32_t> packed_f, packed_g, packed_h;
        auto weights = [&](GpuBuffer& dst, const std::vector<uint32_t>& src, std::vector<uint32_t>& packed,
                           uint64_t& bytes) {
            if (fp16 && !s.fp16) {
                packed.resize((src.size() + 1) / 2);
                for (size_t i = 0; i < src.size(); ++i)
                    packed[i / 2] |= half(src[i]) << ((i % 2) * 16);
            }
            upload.add(dst, packed.empty() ? src : packed, bytes);
        };
        if (stage != SnapshotStage::Solve) {
            g.info = s.info;
            g.host_cell_tri_offset = s.offsets;
            // Only the cell-light mask needs a host mirror. Spots use the saved opaque list.
            if (s.info.area_light_count && stage != SnapshotStage::Transport)
                g.host_tri_meta = s.triangles;
            g.host_region_faces = s.region_faces;
            auto& bytes = g.total_vram_bytes;
            upload.add(g.tri_vertices, s.vertices, bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | as_input);
            upload.add(g.tri_meta, s.triangles, bytes);
            upload.add(g.materials, s.materials, bytes);
            upload.add(g.textures, s.textures, bytes);
            upload.add(g.texels, s.texels, bytes);
            upload.add(g.srgb_lut, s.srgb, bytes);
            upload.add(g.rough_tables, s.rough, bytes);
            upload.add(g.area_lights, s.area, bytes);
            upload.add(g.point_lamps, s.points, bytes);
            upload.add(g.spot_lamps, s.spots, bytes);
            upload.add(g.directional_lamps, s.suns, bytes);
            upload.add(g.sky_rgb, s.sky, bytes);
            upload.add(g.region_vertices, s.region_vertices, bytes, as_input);
            upload.add(g.region_face_of_tri, s.face_of_tri, bytes);
            upload.add(g.region_faces, s.region_faces, bytes);
            upload.add(g.cell_tri_offset, s.offsets, bytes);
            upload.add(g.cell_region_tri_offset, s.region_offsets, bytes);
            upload.add(g.info_buf, &g.info, sizeof(g.info), bytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        }
        if (stage == SnapshotStage::All || stage == SnapshotStage::Solve) {
            auto& a = gpu.assets;
            a.cell_count = s.cells.size();
            a.entry_count = s.transport.numbering.entry_count;
            a.unknown_count = s.transport.numbering.unknown_count;
            a.total_rows = s.targets.size();
            a.total_nnz = s.columns.size();
            a.buckets = s.buckets;
            a.fp16_weights = fp16;
            upload.add(a.cell_descs, s.cells, a.vram_bytes);
            upload.add(a.row_target, s.targets, a.vram_bytes);
            upload.add(a.row_ptr, s.rows, a.vram_bytes);
            upload.add(a.col_idx, s.columns, a.vram_bytes);
            upload.add(a.bucket_info, s.records, a.vram_bytes);
            weights(fp16 ? a.val_rgb_f16 : a.val_rgb, s.weights, packed_f, a.vram_bytes);
            auto& links = gpu.links;
            links.fp16_weights = fp16;
            links.unknown_count = a.unknown_count;
            links.entry_count = a.entry_count;
            links.has_relation = s.has_relation;
            links.g_buckets = s.relation.buckets;
            links.g_nnz = s.relation.columns.size();
            auto& bytes = links.vram_bytes;
            upload.add(links.is_in_entry, s.is_in, bytes);
            upload.add(links.g_row_ptr, s.relation.rows, bytes);
            upload.add(links.g_col_idx, s.relation.columns, bytes);
            upload.add(links.g_bucket_info, s.relation.records, bytes);
            weights(fp16 ? links.g_val_rgb_f16 : links.g_val_rgb, s.relation.weights, packed_g, bytes);
            if (stage == SnapshotStage::Solve) {
                links.h_buckets = s.h.buckets;
                links.h_nnz = s.h.columns.size();
                upload.add(links.h_row_ptr, s.h.rows, bytes);
                upload.add(links.h_col_idx, s.h.columns, bytes);
                upload.add(links.h_bucket_info, s.h.records, bytes);
                weights(links.h_vals, s.h.weights, packed_h, bytes);
            }
        }
        if (stage == SnapshotStage::All || stage == SnapshotStage::Read) {
            auto& f = gpu.field;
            f.total_patches = s.patches.size();
            f.total_grid_voxels = s.voxels.size() - 1;
            f.total_grid_refs = s.refs.size();
            upload.add(f.cell_ranges, s.ranges, f.vram_bytes);
            upload.add(f.patches, s.patches, f.vram_bytes);
            upload.add(f.tri_field_irradiance, s.irradiance, f.vram_bytes);
            upload.add(f.grid_descs, s.grids, f.grid_vram_bytes);
            upload.add(f.grid_voxel_ptr, s.voxels, f.grid_vram_bytes);
            upload.add(f.grid_patch_idx, s.refs, f.grid_vram_bytes);
            f.vram_bytes += f.grid_vram_bytes;
            auto& light = gpu.caustics;
            if (!s.samples.empty()) {
                light.triangle_count = s.sides.size();
                light.sample_count = s.samples.size();
                light.place_count = s.places.size();
                light.place_draws = s.place_draws;
                light.projected = s.projected;
                light.beams = s.beams;
                light.sheets = s.sheets;
                upload.add(light.triangles, s.sides, light.vram_bytes);
                upload.add(light.samples, s.samples, light.vram_bytes);
                if (!s.places.empty())
                    upload.add(light.places, s.places, light.vram_bytes);
            }
        }
        upload.submit();
        if (stage != SnapshotStage::Solve)
            build_trees(ctx, g, s.region_offsets);
    }
}  // namespace bolt::vk
