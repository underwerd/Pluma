#pragma once

#include "../frontend/formula/formula_operator.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/vulkan/scene_gpu.hpp"

namespace bolt::vk::full {
    using U = uint32_t;
    using Quad = std::array<Real, 4>;
    using Index = std::array<U, 4>;
    struct Cell {
        Vec3 origin;
        Real self_hit;
        U first, entry_end, end, k, faces, face_end, heads, pieces;
        Real measure;
        U head_count, first_tri, pad;
    };
    struct Node {
        U cell, col, target;
        int patch;
        U first, count, fine_first, fine_count;
        Real measure;
        U bin, bins, material_row;
    };
    struct Face {
        Vec3 origin;
        U grid;
        Vec3 u;
        U nu;
        Vec3 v;
        U nv;
        Vec3 normal;
        Real margin;
        Vec2 lo, scale;
    };
    struct PolygonRange {
        U first, end;
        int node, fragment;
    };
    struct Surface {
        Vec3 base;
        U tri;
        Vec3 e1;
        int next;
        Vec3 e2;
        int mesh;
        Vec3 t1;
        int plane;
        Vec3 t2;
        U first;
        Vec3 normal;
        U end;
    };
    struct Fragment {
        U piece, first, end, flags;
        int front, back;
        U pad[2];
    };
    struct Patch {
        Vec3 u;
        int first;
        Vec3 v;
        int uniform;
        Vec3 normal;
        int side;
    };
    struct Point {
        Vec3 pos;
        Real measure;
        int fragment;
        U face, pad[2];
    };
    static_assert(sizeof(Cell) == 64 && sizeof(Node) == 48 && sizeof(Face) == 80 && sizeof(Surface) == 96);
    static_assert(sizeof(Fragment) == 32 && sizeof(Patch) == 48 && sizeof(Point) == 32 && sizeof(PolygonRange) == 16);

    struct Binding {
        const CellGeometry* geometry = nullptr;
        Vec3 origin;
        const std::vector<Piece>* pieces = nullptr;
        const bolt::detail::PatchSet* patches = nullptr;
    };

    // The inputs are immutable quadrature supports, shared by all directions of a patch or entry piece.
    struct Layout final : bolt::detail::FormulaBatch {
        std::vector<Binding> bindings;
        const CellEntries* entries = nullptr;
        std::vector<Cell> cells;
        std::vector<Node> nodes;
        std::vector<Face> faces;
        std::vector<PolygonRange> polygons;
        std::vector<Quad> planes;
        std::vector<int> heads;
        std::vector<Surface> pieces;
        std::vector<Fragment> fragments;
        std::vector<Patch> patches;
        std::vector<Point> points;
        std::vector<std::array<U, 2>> jobs;
        std::vector<Quad> directions;
        U bin_count = 0;
        std::shared_ptr<bolt::detail::Operator> bind(const CellEntries&, const CellGeometry&, Vec3,
                                                     const std::vector<Piece>&, const bolt::detail::PatchSet&) override;
        void pack(const Scene&, const GpuScene&, const AssembledScene&);
    };
}  // namespace bolt::vk::full
