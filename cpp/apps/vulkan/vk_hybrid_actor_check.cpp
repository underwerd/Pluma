// Live Flight solve, animated hybrid readout and independent visibility/motion checks.
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numbers>

#include "bolt/scene/image.hpp"
#include "bolt/vulkan/hybrid_dynamic_actor.hpp"
#include "bolt/vulkan/read_gpu.hpp"
#include "../common/entry.hpp"
#include "../common/read_frame.hpp"

using namespace bolt;
using namespace bolt::vk;

namespace {
    using F4 = std::array<float, 4>;
    namespace fs = std::filesystem;
    constexpr int width = 1920, height = 1080, pixels = width * height;

    struct Options {
        int device = -1, n = 8, k = 4, frames = 60;
        bool validation = false;
        std::string scene;
        fs::path out;
    };

    Options parse(int argc, char** argv) {
        Options o;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (++i == argc)
                    throw std::invalid_argument("missing value for " + a);
                return argv[i];
            };
            auto number = [&](int minimum) {
                const auto value = next();
                int x;
                auto end = value.data() + value.size();
                auto r = std::from_chars(value.data(), end, x);
                if (r.ec != std::errc{} || r.ptr != end || x < minimum)
                    throw std::invalid_argument("invalid value for " + a);
                return x;
            };
            if (a == "--device")
                o.device = number(0);
            else if (a == "--n")
                o.n = number(1);
            else if (a == "--K")
                o.k = number(1);
            else if (a == "--frames")
                o.frames = number(1);
            else if (a == "--out")
                o.out = next();
            else if (a == "--validation")
                o.validation = true;
            else if (o.scene.empty() && (a == "enclosure" || a == "workshop"))
                o.scene = a;
            else
                throw std::invalid_argument("unexpected argument " + a);
        }
        if (o.scene.empty())
            throw std::invalid_argument("expected workshop or enclosure");
        return o;
    }

    struct Room {
        const VkContext& ctx;
        RasterizerGpu raster;
        GpuScene scene{};
        GpuFlightField field{};
        GpuVisibilityBuffer vis{};
        GpuBuffer rgb{};
        explicit Room(const VkContext& c) : ctx(c), raster(c) {}
        ~Room() {
            ctx.destroy_buffer(rgb);
            raster.destroy_visibility_buffer(vis);
            destroy_flight_field(ctx, field);
            destroy_scene(ctx, scene);
        }

        void solve_once(const Options& o) {
            setup::ReadFrame rf;
            const auto keys = setup::make_read_keys({{"reader", "flight"},
                                                     {"read", "lookup"},
                                                     {"g", "2"},
                                                     {"n", std::to_string(o.n)},
                                                     {"K", std::to_string(o.k)}});
            setup::build_read_frame(rf, o.scene, width, height, keys, false, true);
            if (!rf.scene || !rf.frame || !rf.complement)
                throw std::runtime_error("missing live Flight frame");
            scene = upload_scene(ctx, *rf.scene, &rf.frame->scene(), &rf.carrier());
            field = upload_flight_field(ctx, *rf.scene, rf.carrier(), rf.frame->scene(), rf.frame->solution(),
                                        rf.complement.get(), scene);
            vis = raster.create_visibility_buffer(width, height);
            rgb = ctx.create_buffer(pixels * 3 * sizeof(float),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            std::printf("scene=%s n=%d K=%d tris=%u cells=%u patches=%u lights=%u/%u/%u\n", o.scene.c_str(), o.n, o.k,
                        scene.info.triangle_count, scene.info.cell_count, field.total_patches,
                        scene.info.area_light_count, scene.info.spot_lamp_count, scene.info.point_lamp_count);
        }

        double rasterize(const GpuCamera& cam) const { return raster.render_camera_visibility(scene, cam, vis); }

        GpuReadResult read(const GpuCamera& cam, FlightReaderGpu& reader) const {
            rasterize(cam);
            const auto flight = reader.read(scene, cam, vis, field);
            ctx.upload_buffer(rgb, flight.rgb.data(), flight.rgb.size() * sizeof(float));
            return flight;
        }
    };

    GpuCamera camera(const Room& r, bool shop, float dx = 0) {
        Camera c = shop ? look_at({-.32f + dx, 1.34f, 1.91f}, {-.22f, .76f, -.77f}, 80, width, height)
                        : look_at({dx, 1.15f, 2.13f}, {0, .56f, .26f}, 94, width, height);
        return make_gpu_camera(c, r.scene.info.scene_radius);
    }

    ActorPose walk(bool shop, float t) {
        const float x = shop ? -1.68f + 3.04f * t : -1.09f + 2.18f * t;
        const float phase = t * (shop ? 13.f : 9.f) * std::numbers::pi_v<float>;
        if (!shop)
            return {x, 0, .39f, .71f, .055f, phase};
        // Cross the light cone between the stools and the bench, then turn toward the skylight.
        // Leave the entire cape clear of the end of the bench before making the turn.
        const float u = std::clamp((x - .91f) / .45f, 0.f, 1.f);
        return {x, 0, -1.035f + .46f * u * u * (3 - 2 * u), .64f, std::atan(6.13f * u * (1 - u)), phase, .68f};
    }

    struct Visibility {
        std::vector<uint32_t> data;
        std::vector<float> z;
        explicit Visibility(const Room& r) { r.raster.download_visibility(r.vis, data, z); }
        bool actor(int i) const {
            return data[4 * i] != UINT32_MAX && (data[4 * i] & HybridDynamicActorGpu::visibility_bit);
        }
        uint32_t tri(int i) const { return data[4 * i + 1]; }
        Vec3 weights(int i) const {
            float u = std::bit_cast<float>(data[4 * i + 2]), v = std::bit_cast<float>(data[4 * i + 3]);
            return {1 - u - v, u, v};
        }
    };

    // Compare with two independent depth attachments for the same pose. A zero-vertex camera
    // pass uses the regular clear values and preserves exactly the production viewport convention.
    bool depth_gate(Room& r, HybridDynamicActorGpu& layer, const GpuCamera& cam, bool shop) {
        GpuScene empty{};
        empty.tri_vertices = r.scene.tri_vertices;
        empty.tri_meta = r.scene.tri_meta;
        r.rasterize(cam);
        const Visibility background(r);
        int mismatch = 0, front = 0, behind = 0;
        for (bool near : {false, true}) {
            ActorPose pose = shop ? ActorPose{-.9f, 0, near ? -.17f : -1.035f, .64f, 0, 0, .68f}
                                  : ActorPose{0, 0, near ? .45f : -1.08f, .71f};
            r.raster.render_camera_visibility(empty, cam, r.vis);
            layer.render(cam, pose, true);
            const Visibility solo(r);
            r.rasterize(cam);
            layer.render(cam, pose, true);
            const Visibility merged(r);
            for (int i = 0; i < pixels; ++i) {
                bool wins = solo.z[i] < background.z[i];
                const auto& expected = wins ? solo : background;
                if (merged.z[i] != expected.z[i] ||
                    !std::equal(expected.data.data() + 4 * i, expected.data.data() + 4 * i + 4,
                                merged.data.data() + 4 * i))
                    ++mismatch;
                if (!solo.actor(i) || background.tri(i) == UINT32_MAX)
                    continue;
                const auto& tri = r.scene.host_tri_meta.at(background.tri(i));
                // Count the individual foreground prop, excluding the floor and walls.
                float x = (tri.p0[0] + tri.p1[0] + tri.p2[0]) / 3;
                float y = (tri.p0[1] + tri.p1[1] + tri.p2[1]) / 3;
                float z = (tri.p0[2] + tri.p1[2] + tri.p2[2]) / 3;
                bool prop = shop ? std::abs(x + .9f) < .23f && std::abs(z + .7f) < .23f && y > 0 && y < .67f
                                 : std::abs(x) < .56f && z >= -.76f && z < .06f && y > 0 && y < .81f;
                if (prop && near && wins)
                    ++front;
                if (prop && !near && !wins)
                    ++behind;
            }
        }
        std::printf("depth pixels=%d mismatch=%d behind_prop=%d in_front_of_prop=%d\n", 2 * pixels, mismatch, behind,
                    front);
        return mismatch == 0 && front > 0 && behind > 0;
    }

    Vec3 xyz(const float* p) {
        return {p[0], p[1], p[2]};
    }

    Vec3 position(const GpuTriangleMeta& tri, Vec3 b) {
        return b.x * xyz(tri.p0) + b.y * xyz(tri.p1) + b.z * xyz(tri.p2);
    }

    Vec3 world(const VkTransformMatrixKHR& m, Vec3 p) {
        auto row = [&](int i) { return dot(xyz(m.matrix[i]), p) + m.matrix[i][3]; };
        return {row(0), row(1), row(2)};
    }

    Vec2 project(const GpuCamera& camera, Vec3 p) {
        Vec3 d = p - xyz(camera.eye);
        float z = dot(d, xyz(camera.forward));
        return {.5f * width * (1 + dot(d, xyz(camera.right)) / (z * camera.tan_half_x)),
                .5f * height * (1 - dot(d, xyz(camera.up)) / (z * camera.tan_half_y))};
    }

    float half(uint16_t bits) {
        int exponent = (bits >> 10) & 31;
        if (exponent == 31)
            return INFINITY;
        float significand = float(bits & 1023) + (exponent ? 1024.f : 0.f);
        return std::ldexp(bits & 32768 ? -significand : significand, std::max(1, exponent) - 25);
    }

    template <class T> std::vector<T> readback(const VkContext& ctx, const GpuBuffer& b) {
        std::vector<T> values(b.size / sizeof(T));
        ctx.download_buffer(b, values.data(), b.size);
        return values;
    }

    bool motion_gate(Room& r, HybridDynamicActorGpu& actor, const GpuCamera& cam, bool shop, FlightReaderGpu& reader) {
        auto old_camera = camera(r, shop, -.056f);
        auto pose = walk(shop, .125f);
        r.read(old_camera, reader);
        actor.render(old_camera, pose, true);
        const auto old = readback<ActorVertex>(r.ctx, actor.curr_verts());
        r.read(cam, reader);
        actor.render(cam, walk(shop, .14f));
        const auto prev = readback<F4>(r.ctx, actor.prev_verts());
        const auto curr = readback<ActorVertex>(r.ctx, actor.curr_verts());
        const auto packed = readback<uint32_t>(r.ctx, actor.motion());
        int stale = 0, deformed = 0;
        for (size_t i = 0; i < prev.size(); ++i) {
            if (!std::equal(prev[i].begin(), prev[i].begin() + 3, old[i].position_part.begin()))
                ++stale;
            if (old[i].position_part[3] == 11 && old[i].position_part != curr[i].position_part)
                ++deformed;
        }
        Visibility vis(r);
        float error[2]{}, max_motion[2]{};
        int invalid = 0;
        auto matrix = pose.transform();
        for (int i = 0; i < pixels; ++i) {
            uint32_t tri = vis.tri(i);
            if (tri == UINT32_MAX)
                continue;
            Vec3 b = vis.weights(i);
            bool moving = vis.actor(i);
            Vec3 p;
            if (moving) {
                const auto* v = &prev.at(3 * tri);
                p = world(matrix, b.x * xyz(v[0].data()) + b.y * xyz(v[1].data()) + b.z * xyz(v[2].data()));
            } else {
                p = position(r.scene.host_tri_meta.at(tri), b);
            }
            Vec2 expected = project(old_camera, p) - Vec2{float(i % width) + .5f, float(i / width) + .5f};
            Vec2 m{half(packed[i] & 65535), half(packed[i] >> 16)};
            float diff = std::max(std::abs(m.x - expected.x), std::abs(m.y - expected.y));
            float speed = std::max(std::abs(m.x), std::abs(m.y));
            if (!std::isfinite(diff) || diff > .004f + speed * .0005f)
                ++invalid;
            error[moving] = std::max(error[moving], diff);
            max_motion[moving] = std::max(max_motion[moving], speed);
        }
        std::printf("motion room_max_px=%.5f actor_max_px=%.5f room_error_px=%.6f actor_error_px=%.6f "
                    "invalid=%d history_mismatch=%d changed_cape_vertices=%d\n",
                    max_motion[0], max_motion[1], error[0], error[1], invalid, stale, deformed);
        return !invalid && !stale && deformed && max_motion[0] > 0 && max_motion[1] > 0;
    }

    void png(const fs::path& path, const std::vector<F4>& image, int left, int top, int w, int h, int zoom) {
        Image out{w * zoom, h * zoom, 3, {}};
        out.bytes.reserve(size_t(out.width) * out.height * 3);
        for (int y = 0; y < out.height; ++y)
            for (int x = 0; x < out.width; ++x) {
                const auto& rgb = image[(top + y / zoom) * width + left + x / zoom];
                for (int k = 0; k < 3; ++k) {
                    float v = std::max(0.f, rgb[k]);
                    out.bytes.push_back(uint8_t(255 * std::pow(v / (1 + v), 1.f / 2.2f) + .5f));
                }
            }
        std::ofstream file(path, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file << encode_png(out);
        file.close();
    }

    double luminance(const float* v) {
        return .2126 * v[0] + .715 * v[1] + .0724 * v[2];
    }

    struct Stats {
        int invalid = 0, black = 0, actor_pixels = 0, floor_pixels = 0, ao = 0, shadow = 0;
        double before = 0, after = 0, field = 0;
        double paired_contrast = 0;
        int paired_poses = 0;
        struct Side {
            int count = 0;
            double red = 0, blue = 0;
            double ratio() const { return red / std::max<double>(blue, 1e-12); }
        } warm, away;

        float clearance = INFINITY, stance_error = 0;

        // Conservative separating planes from the room definitions. Use one half-space for the
        // whole mesh (including hidden corners) to cover every point of each triangle.
        void placement(const std::vector<ActorVertex>& vertices, const ActorPose& pose, bool shop) {
            const auto matrix = pose.transform();
            float bottom = INFINITY;
            for (const auto& vertex : vertices) {
                const Vec3 p = world(matrix, xyz(vertex.position_part.data()));
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                    ++invalid;
                bottom = std::min(bottom, p.y);
                const float gap = !shop            ? p.z - .05f
                                  : pose.x <= .91f ? std::min(p.z + 1.2f, -.87f - p.z)
                                                   : std::min(p.x - .4f, 2.f - p.x);
                clearance = std::min(clearance, gap);
            }
            stance_error = std::max(stance_error, std::abs(bottom));
        }

        void inspect(const Room& r, const HybridDynamicActorGpu& layer, const std::vector<ActorVertex>& vertices,
                     const std::vector<F4>& image, const std::vector<float>& original, const ActorPose& pose,
                     const Options& o, int frame) {
            Visibility vis(r);
            const auto gi = readback<F4>(r.ctx, layer.indirect());
            int x0 = width, y0 = height, x1 = 0, y1 = 0;
            Side frame_warm, frame_away;
            int prev_count = actor_pixels;
            double prev_before = before, prev_after = after;
            for (int i = 0; i < pixels; ++i) {
                const auto& pixel = image[i];
                if (vis.actor(i)) {
                    ++actor_pixels;
                    x0 = std::min(x0, i % width);
                    y0 = std::min(y0, i / width);
                    x1 = std::max(x1, i % width);
                    y1 = std::max(y1, i / width);
                    if (luminance(pixel.data()) <= 0)
                        ++black;
                    if (!std::isfinite(pixel[3]) || pixel[3] < 0)
                        ++invalid;
                    field += pixel[3];
                    const F4& e = gi[i];
                    const auto& v = vertices.at(3 * vis.tri(i));
                    // Compare the same neutral finish on opposed sides, before direct or specular terms.
                    // Workshop brick is on the left. The orange enclosure is toward the centre.
                    const bool shop = o.scene == "workshop";
                    if (v.normal_material[3] == 0 && std::abs(e[3]) > .55f && (shop || std::abs(pose.x) > .48f)) {
                        Side& side = (shop ? e[3] < 0 : e[3] * pose.x < 0) ? frame_warm : frame_away;
                        ++side.count;
                        side.red += e[0];
                        side.blue += e[2];
                    }
                    continue;
                }
                if (vis.tri(i) == UINT32_MAX)
                    continue;
                const auto& tri = r.scene.host_tri_meta.at(vis.tri(i));
                if (std::abs(tri.geo_n[1]) < .99f)
                    continue;
                const Vec3 p = position(tri, vis.weights(i));
                const float dx = p.x - pose.x, dz = p.z - pose.z;
                const float radius = .34f * pose.scale;
                if (std::abs(p.y) > .001f || dx * dx + dz * dz > radius * radius)
                    continue;
                const double base = luminance(&original[3 * i]), lit = luminance(pixel.data());
                before += base;
                after += lit;
                ++floor_pixels;
                if (pixel[3] > 0)
                    ++ao;
                if (lit < base * (1 - .65 * pixel[3]) - 1e-5)
                    ++shadow;
            }
            // Pair opposing orientations at the same location. Pooling all pixels alone weights
            // the two sides toward different poses when one side turns away from the camera.
            if (frame_warm.blue > 0 && frame_away.blue > 0 && frame_away.red > 0) {
                paired_contrast += frame_warm.ratio() / frame_away.ratio();
                ++paired_poses;
            }
            warm.count += frame_warm.count;
            warm.red += frame_warm.red;
            warm.blue += frame_warm.blue;
            away.count += frame_away.count;
            away.red += frame_away.red;
            away.blue += frame_away.blue;
            std::printf("frame=%d visible=%d warm_n=%d away_n=%d warm_rb=%.5f away_rb=%.5f floor_loss=%.3f%%\n", frame,
                        actor_pixels - prev_count, frame_warm.count, frame_away.count, frame_warm.ratio(),
                        frame_away.ratio(),
                        100 * (1 - (after - prev_after) / std::max<double>(1e-12, before - prev_before)));
            if (actor_pixels == prev_count)
                ++invalid;
            if (o.out.empty() || actor_pixels == prev_count)
                return;
            fs::create_directories(o.out);
            auto base = o.out / (o.scene + "_" + std::to_string(frame));
            png(base.string() + ".png", image, 0, 0, width, height, 1);
            x0 = std::max(0, x0 - 110);
            y0 = std::max(0, y0 - 40);
            x1 = std::min(width, x1 + 110);
            y1 = std::min(height, y1 + 110);
            png(base.string() + "_zoom.png", image, x0, y0, x1 - x0, y1 - y0, 2);
        }

        bool passed() const {
            std::printf("minimum_clearance=%.7f max_stance_error=%.8f\n", clearance, stance_error);
            const double contrast = paired_contrast / std::max(1, paired_poses);
            std::printf("paired_poses=%d paired_contrast=%.6f\n", paired_poses, contrast);
            std::printf("invalid=%d actor_black=%d inspected_actor=%d field_luma=%.6f "
                        "neutral_warm=%d neutral_away=%d warm_rb=%.6f away_rb=%.6f pooled_contrast=%.6f\n",
                        invalid, black, actor_pixels, field / std::max(1, actor_pixels), warm.count, away.count,
                        warm.ratio(), away.ratio(), warm.ratio() / std::max<double>(1e-12, away.ratio()));
            std::printf("floor_n=%d floor_before=%.6f floor_after=%.6f floor_loss=%.3f%% shadow_hits=%d ao_hits=%d\n",
                        floor_pixels, before / std::max(1, floor_pixels), after / std::max(1, floor_pixels),
                        100 * (1 - after / std::max<double>(1e-12, before)), shadow, ao);
            return !invalid && !black && clearance > 0 && stance_error <= 1e-5f && field > 0 && paired_poses &&
                   std::isfinite(contrast) && contrast > 1.01 && before > 0 && after < .99 * before && shadow && ao;
        }
    };

    double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return .5 * (v[v.size() / 2] + v[(v.size() - 1) / 2]);
    }

    int run(int argc, char** argv) {
        Options o = parse(argc, argv);
        if (o.validation) {
            const char* old = std::getenv("VK_LAYER_ENABLES");
            std::string enables = old ? old : "";
            if (!enables.empty())
                enables += ",";
            enables += "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT";
            if (setenv("VK_LAYER_ENABLES", enables.c_str(), 1) || setenv("VK_LAYER_VALIDATE_SYNC", "1", 1))
                throw std::runtime_error("cannot enable synchronization validation");
        }
        ContextConfig cfg{};
        cfg.device_index = o.device;
        cfg.enable_validation = o.validation;
        VkContext ctx(cfg);
        std::printf("gpu=%s requested_device=%d validation=%d\n", ctx.features().device_name.c_str(), o.device,
                    o.validation);
        Room room(ctx);
        room.solve_once(o);
        const bool shop = o.scene == "workshop";
        const GpuCamera cam = camera(room, shop);
        HybridDynamicActorGpu actor(ctx, room.scene, room.vis);
        std::printf("actor_triangles=%u\n", actor.triangle_count());
        bool ok = depth_gate(room, actor, cam, shop);
        FlightReaderGpu reader(ctx);
        actor.bind_flight(room.field, room.rgb);
        ok = motion_gate(room, actor, cam, shop, reader) && ok;
        const auto fixed = room.read(cam, reader);
        std::printf("Flight static GPU ms=%.4f\n", fixed.total_read_gpu_ms);
        auto pose = [&](int i) { return walk(shop, float(i) / std::max(o.frames - 1, 1)); };
        std::map<std::string, std::vector<double>> timings;
        // A fresh room Z pass per frame. The fixed camera reuses the same Flight readout.
        for (int i = -8; i < o.frames; ++i) {
            const double raster = room.rasterize(cam);
            const auto scopes = actor.render(cam, pose(std::max(0, i)), i <= 0);
            if (i < 0)
                continue;
            timings["room_raster_ms"].push_back(raster);
            for (const auto& scope : scopes)
                timings[scope.name].push_back(scope.milliseconds);
        }
        std::printf("median resolution=%dx%d frames=%d\n", width, height, o.frames);
        for (const auto& [name, values] : timings)
            std::printf("%s=%.6f\n", name.c_str(), median(values));
        Stats stats;
        // Replay every measured pose outside the timed loop for full-resolution numerical checks.
        for (int i = 0; i < o.frames; ++i) {
            room.rasterize(cam);
            actor.render(cam, pose(i), i == 0);
            const auto vertices = readback<ActorVertex>(ctx, actor.curr_verts());
            stats.placement(vertices, pose(i), shop);
            const auto composite = readback<F4>(ctx, actor.output());
            for (const auto& px : composite)
                for (int j = 0; j < 3; ++j)
                    if (!std::isfinite(px[j]) || px[j] < 0)
                        ++stats.invalid;
            if (i == 0 || i == o.frames / 4 || i == o.frames / 2 || i == 3 * o.frames / 4)
                stats.inspect(room, actor, vertices, composite, fixed.rgb, pose(i), o, i);
        }
        ok = stats.passed() && ok;
        std::printf("actor_check=%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
}  // namespace

int main(int argc, char** argv) {
    return setup::run_program(run, argc, argv);
}
