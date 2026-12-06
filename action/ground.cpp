#include "api.h"
#include "ground_mat.h"

#include <SDL3/SDL_system.h>
#include <filament/Box.h>
#include <filament/Color.h>
#include <filament/IndexBuffer.h>
#include <filament/Material.h>
#include <filament/MaterialInstance.h>
#include <filament/RenderableManager.h>
#include <filament/VertexBuffer.h>
#include <jni.h>
#include <math/vec3.h>
#include <utils/EntityManager.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace {
    constexpr uint32_t GRID_CELLS = 160;
    constexpr uint32_t GRID_VERTS = GRID_CELLS + 1;           // 161 x 161 = 25,921 vertices (< 65535)
    constexpr uint32_t VERTEX_COUNT = GRID_VERTS * GRID_VERTS;
    constexpr uint32_t INDEX_COUNT = GRID_CELLS * GRID_CELLS * 6;

    constexpr float WORLD_SIZE = 200.0f;                      // 200m x 200m playable ground patch
    constexpr float WORLD_HALF = WORLD_SIZE * 0.5f;
    constexpr float CELL_STEP = WORLD_SIZE / static_cast<float>(GRID_CELLS);

    constexpr size_t   MAX_MAP_BYTES = 32u * 1024u * 1024u;   // 32 MiB cap
    constexpr int      MAX_MAP_DIM = 4096;
    constexpr uint64_t MAX_MAP_PIXELS = 16'777'216ULL;        // 4096 x 4096

    std::mutex gHeightmapMutex;
    std::vector<uint8_t> gPendingMapBytes;
    bool gHasPendingMap = false;
    bool gMapTooLarge = false;

    enum class GroundMode : int {
        Flat = 0,
        Heightmap = 1
    };

    // Compact 20-byte vertex: FLOAT3 position + SHORT4 normalized TBN quaternion
    struct GroundVertex {
        float px, py, pz;
        int16_t qx, qy, qz, qw;
    };
    static_assert(sizeof(GroundVertex) == 20, "GroundVertex must remain tightly 4-byte aligned");

    struct MallocDeleter {
        void operator()(void* ptr) const noexcept { std::free(ptr); }
    };
    using VertexBufferPtr = std::unique_ptr<GroundVertex[], MallocDeleter>;

    struct StbiDeleter {
        void operator()(void* ptr) const noexcept { stbi_image_free(ptr); }
    };
    using StbiFloatPtr = std::unique_ptr<float, StbiDeleter>;
    using StbiU16Ptr = std::unique_ptr<stbi_us, StbiDeleter>;

    inline int16_t packSnorm16(float v) {
        return static_cast<int16_t>(std::lround(std::clamp(v, -1.0f, 1.0f) * 32767.0f));
    }

    // Pack orthonormal right-handed [T, B, N] basis into Filament SHORT4 quaternion
    inline void packNormalToQuat(float nx, float ny, float nz,
                                 int16_t& qx, int16_t& qy, int16_t& qz, int16_t& qw) {
        float tx = 1.0f - nx * nx;
        float ty = -nx * ny;
        float tz = -nx * nz;
        float tLen = std::sqrt(tx * tx + ty * ty + tz * tz);
        if (tLen > 1e-6f) {
            float invT = 1.0f / tLen;
            tx *= invT; ty *= invT; tz *= invT;
        } else {
            tx = 1.0f; ty = 0.0f; tz = 0.0f;
        }

        float bx = ny * tz - nz * ty;
        float by = nz * tx - nx * tz;
        float bz = nx * ty - ny * tx;

        float m00 = tx, m01 = bx, m02 = nx;
        float m10 = ty, m11 = by, m12 = ny;
        float m20 = tz, m21 = bz, m22 = nz;

        float x, y, z, w;
        float trace = m00 + m11 + m22;
        if (trace > 0.0f) {
            float s = 0.5f / std::sqrt(trace + 1.0f);
            w = 0.25f / s;
            x = (m21 - m12) * s;
            y = (m02 - m20) * s;
            z = (m10 - m01) * s;
        } else if (m00 > m11 && m00 > m22) {
            float s = 2.0f * std::sqrt(std::max(1e-8f, 1.0f + m00 - m11 - m22));
            w = (m21 - m12) / s;
            x = 0.25f * s;
            y = (m01 + m10) / s;
            z = (m02 + m20) / s;
        } else if (m11 > m22) {
            float s = 2.0f * std::sqrt(std::max(1e-8f, 1.0f + m11 - m00 - m22));
            w = (m02 - m20) / s;
            x = (m01 + m10) / s;
            y = 0.25f * s;
            z = (m12 + m21) / s;
        } else {
            float s = 2.0f * std::sqrt(std::max(1e-8f, 1.0f + m22 - m00 - m11));
            w = (m10 - m01) / s;
            x = (m02 + m20) / s;
            y = (m12 + m21) / s;
            z = 0.25f * s;
        }

        if (w < 0.0f) { x = -x; y = -y; z = -z; w = -w; }
        if (w < 1e-4f) w = 1e-4f;
        float invQ = 1.0f / std::sqrt(x * x + y * y + z * z + w * w);
        qx = packSnorm16(x * invQ);
        qy = packSnorm16(y * invQ);
        qz = packSnorm16(z * invQ);
        qw = std::max<int16_t>(1, packSnorm16(w * invQ));
    }

    // Separable [1, 2, 1]/4 Gaussian smoothing to remove 8-bit heightmap stair-stepping
    void smoothHeightGrid(const std::vector<float>& src,
                          std::vector<float>& dst,
                          int w,
                          int h,
                          int passes,
                          const std::atomic<bool>& cancel) {
        const size_t count = static_cast<size_t>(w) * static_cast<size_t>(h);
        dst = src;
        std::vector<float> tmp(count);

        for (int p = 0; p < passes; ++p) {
            for (int y = 0; y < h; ++y) {
                if (cancel.load()) return;
                const size_t row = static_cast<size_t>(y) * w;
                for (int x = 0; x < w; ++x) {
                    int xl = std::max(0, x - 1);
                    int xr = std::min(w - 1, x + 1);
                    tmp[row + x] = 0.25f * dst[row + xl] + 0.50f * dst[row + x] + 0.25f * dst[row + xr];
                }
            }
            for (int y = 0; y < h; ++y) {
                if (cancel.load()) return;
                int yu = std::max(0, y - 1);
                int yd = std::min(h - 1, y + 1);
                const size_t rowU = static_cast<size_t>(yu) * w;
                const size_t rowC = static_cast<size_t>(y) * w;
                const size_t rowD = static_cast<size_t>(yd) * w;
                for (int x = 0; x < w; ++x) {
                    dst[rowC + x] = 0.25f * tmp[rowU + x] + 0.50f * tmp[rowC + x] + 0.25f * tmp[rowD + x];
                }
            }
        }
    }

    // Chunk-ready height provider: queries exact world height for Flat or Heightmap
    struct HeightSource {
        GroundMode mode = GroundMode::Flat;
        float heightScale = 10.0f;
        bool smoothEnabled = true;

        int mapW = 0;
        int mapH = 0;
        bool isHdrMap = false;
        std::vector<float> rawSamples;        // Linear normalized [0..1]
        std::vector<float> smoothSamples;     // Anti-staircase smoothed [0..1]
        std::vector<float> cachedBaseHeights; // Pre-sampled 161x161 [0..1] for instant Height slider

        bool hasMap() const {
            const size_t expected = static_cast<size_t>(mapW) * static_cast<size_t>(mapH);
            return mapW > 1 && mapH > 1 &&
                   rawSamples.size() == expected &&
                   smoothSamples.size() == expected;
        }

        const std::vector<float>& activeSamples() const {
            return smoothEnabled ? smoothSamples : rawSamples;
        }

        float sampleNormalizedMap(float u, float v) const {
            if (!hasMap()) return 0.0f;
            const auto& samples = activeSamples();

            float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(mapW - 1);
            float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(mapH - 1);

            int x0 = static_cast<int>(std::floor(fx));
            int y0 = static_cast<int>(std::floor(fy));
            int x1 = std::min(x0 + 1, mapW - 1);
            int y1 = std::min(y0 + 1, mapH - 1);
            float tx = fx - static_cast<float>(x0);
            float ty = fy - static_cast<float>(y0);

            float h00 = samples[static_cast<size_t>(y0) * mapW + x0];
            float h10 = samples[static_cast<size_t>(y0) * mapW + x1];
            float h01 = samples[static_cast<size_t>(y1) * mapW + x0];
            float h11 = samples[static_cast<size_t>(y1) * mapW + x1];

            float top = h00 + (h10 - h00) * tx;
            float bot = h01 + (h11 - h01) * tx;
            return top + (bot - top) * ty;
        }

        void rebuildBaseGrid() {
            cachedBaseHeights.resize(VERTEX_COUNT);
            if (!hasMap()) {
                std::fill(cachedBaseHeights.begin(), cachedBaseHeights.end(), 0.0f);
                return;
            }
            const float invCells = 1.0f / static_cast<float>(GRID_CELLS);
            for (uint32_t iz = 0; iz < GRID_VERTS; ++iz) {
                float v = static_cast<float>(iz) * invCells;
                for (uint32_t ix = 0; ix < GRID_VERTS; ++ix) {
                    float u = static_cast<float>(ix) * invCells;
                    cachedBaseHeights[iz * GRID_VERTS + ix] = sampleNormalizedMap(u, v);
                }
            }
        }

        float sampleWorld(float worldX, float worldZ) const {
            if (mode == GroundMode::Flat || !hasMap()) return 0.0f;
            float u = (worldX + WORLD_HALF) / WORLD_SIZE;
            float v = (worldZ + WORLD_HALF) / WORLD_SIZE;
            return sampleNormalizedMap(u, v) * heightScale;
        }
    };

    struct DecodedHeightmap {
        int w = 0;
        int h = 0;
        bool isHdr = false;
        std::vector<float> rawSamples;
        std::vector<float> smoothSamples;
        bool ok = false;
        std::string errorMsg;
    };

    // Off-thread linear heightmap decode: 16-bit linear for PNG/JPG/BMP/TGA, linear float for HDR
    std::unique_ptr<DecodedHeightmap> decodeHeightmapOnCpu(const std::vector<uint8_t>& bytes,
                                                           const std::atomic<bool>& cancel) {
        auto out = std::make_unique<DecodedHeightmap>();
        if (bytes.empty() || bytes.size() > MAX_MAP_BYTES) {
            out->errorMsg = "Map Too Large (Max 32MB)";
            return out;
        }

        int iw = 0, ih = 0, ic = 0;
        if (!stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &iw, &ih, &ic)) {
            out->errorMsg = "Unsupported Map File";
            return out;
        }

        uint64_t totalPixels = static_cast<uint64_t>(std::max(0, iw)) *
                               static_cast<uint64_t>(std::max(0, ih));
        if (iw < 2 || ih < 2 || iw > MAX_MAP_DIM || ih > MAX_MAP_DIM || totalPixels > MAX_MAP_PIXELS) {
            out->errorMsg = "Map Too Large (Max 4K)";
            return out;
        }

        int w = 0, h = 0, comp = 0;
        const bool isHdr = (stbi_is_hdr_from_memory(bytes.data(), static_cast<int>(bytes.size())) != 0);
        out->isHdr = isHdr;

        StbiFloatPtr hdrPixels;
        StbiU16Ptr ldr16Pixels;
        if (isHdr) {
            hdrPixels.reset(stbi_loadf_from_memory(
                bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 1));
            if (!hdrPixels || w < 2 || h < 2) {
                out->errorMsg = "HDR Decode Failed";
                return out;
            }
        } else {
            // stbi_load_16 preserves true linear values (no gamma 2.2 curve) and full 16-bit PNG depth
            ldr16Pixels.reset(stbi_load_16_from_memory(
                bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 1));
            if (!ldr16Pixels || w < 2 || h < 2) {
                out->errorMsg = "Decode Failed";
                return out;
            }
        }
        if (cancel.load()) return out;

        constexpr int MAX_STORED = 512;
        int dstW = w;
        int dstH = h;
        while (dstW > MAX_STORED || dstH > MAX_STORED) {
            dstW = std::max(2, dstW / 2);
            dstH = std::max(2, dstH / 2);
        }

        out->w = dstW;
        out->h = dstH;
        out->rawSamples.resize(static_cast<size_t>(dstW) * static_cast<size_t>(dstH));

        const float* hdrSrc = hdrPixels.get();
        const stbi_us* u16Src = ldr16Pixels.get();
        constexpr float INV_U16 = 1.0f / 65535.0f;

        float minV = 1e9f;
        float maxV = -1e9f;

        // Area-averaged downsampling preserves peaks & slopes cleanly without aliasing
        for (int y = 0; y < dstH; ++y) {
            if (cancel.load()) return out;
            int sy0 = (y * h) / dstH;
            int sy1 = std::max(sy0 + 1, ((y + 1) * h) / dstH);
            sy1 = std::min(sy1, h);

            for (int x = 0; x < dstW; ++x) {
                int sx0 = (x * w) / dstW;
                int sx1 = std::max(sx0 + 1, ((x + 1) * w) / dstW);
                sx1 = std::min(sx1, w);

                float sum = 0.0f;
                int count = 0;
                for (int sy = sy0; sy < sy1; ++sy) {
                    const size_t row = static_cast<size_t>(sy) * w;
                    for (int sx = sx0; sx < sx1; ++sx) {
                        float v = isHdr ? hdrSrc[row + sx]
                                        : static_cast<float>(u16Src[row + sx]) * INV_U16;
                        if (!std::isfinite(v)) v = 0.0f;
                        sum += v;
                        ++count;
                    }
                }

                float avg = (count > 0) ? (sum / static_cast<float>(count)) : 0.0f;
                out->rawSamples[static_cast<size_t>(y) * dstW + x] = avg;
                minV = std::min(minV, avg);
                maxV = std::max(maxV, avg);
            }
        }

        float range = maxV - minV;
        if (range > 1e-5f) {
            float invRange = 1.0f / range;
            for (float& v : out->rawSamples) {
                v = (v - minV) * invRange;
            }
        } else {
            std::fill(out->rawSamples.begin(), out->rawSamples.end(), 0.0f);
        }

        smoothHeightGrid(out->rawSamples, out->smoothSamples, dstW, dstH, 2, cancel);
        if (cancel.load()) return out;

        out->ok = true;
        return out;
    }

    // Fast vertex & normal generation using the cached normalized base grid
    bool buildPatchVertices(const HeightSource& source,
                            VertexBufferPtr& outVerts,
                            float& outMinY,
                            float& outMaxY) {
        outVerts.reset(static_cast<GroundVertex*>(
            std::malloc(static_cast<size_t>(VERTEX_COUNT) * sizeof(GroundVertex))));
        if (!outVerts) return false;

        GroundVertex* dst = outVerts.get();

        // Fast path for flat ground (or heightmap mode before an image is picked)
        if (source.mode == GroundMode::Flat || !source.hasMap() ||
            source.cachedBaseHeights.size() != VERTEX_COUNT) {
            int16_t qx, qy, qz, qw;
            packNormalToQuat(0.0f, 1.0f, 0.0f, qx, qy, qz, qw);

            for (uint32_t iz = 0; iz < GRID_VERTS; ++iz) {
                float wz = -WORLD_HALF + static_cast<float>(iz) * CELL_STEP;
                for (uint32_t ix = 0; ix < GRID_VERTS; ++ix) {
                    float wx = -WORLD_HALF + static_cast<float>(ix) * CELL_STEP;
                    GroundVertex& v = dst[iz * GRID_VERTS + ix];
                    v.px = wx;
                    v.py = 0.0f;
                    v.pz = wz;
                    v.qx = qx;
                    v.qy = qy;
                    v.qz = qz;
                    v.qw = qw;
                }
            }
            outMinY = 0.0f;
            outMaxY = 0.0f;
            return true;
        }

        std::vector<float> heights(VERTEX_COUNT);
        outMinY = 1e9f;
        outMaxY = -1e9f;
        const float scale = source.heightScale;

        for (uint32_t i = 0; i < VERTEX_COUNT; ++i) {
            float h = source.cachedBaseHeights[i] * scale;
            heights[i] = h;
            outMinY = std::min(outMinY, h);
            outMaxY = std::max(outMaxY, h);
        }

        for (uint32_t iz = 0; iz < GRID_VERTS; ++iz) {
            float wz = -WORLD_HALF + static_cast<float>(iz) * CELL_STEP;
            uint32_t zPrev = (iz > 0) ? (iz - 1) : 0;
            uint32_t zNext = (iz + 1 < GRID_VERTS) ? (iz + 1) : (GRID_VERTS - 1);
            float dzSpan = static_cast<float>(zNext - zPrev) * CELL_STEP;

            for (uint32_t ix = 0; ix < GRID_VERTS; ++ix) {
                float wx = -WORLD_HALF + static_cast<float>(ix) * CELL_STEP;
                uint32_t xPrev = (ix > 0) ? (ix - 1) : 0;
                uint32_t xNext = (ix + 1 < GRID_VERTS) ? (ix + 1) : (GRID_VERTS - 1);
                float dxSpan = static_cast<float>(xNext - xPrev) * CELL_STEP;

                uint32_t idx = iz * GRID_VERTS + ix;
                float hL = heights[iz * GRID_VERTS + xPrev];
                float hR = heights[iz * GRID_VERTS + xNext];
                float hD = heights[zPrev * GRID_VERTS + ix];
                float hU = heights[zNext * GRID_VERTS + ix];

                float dhdx = (hR - hL) / dxSpan;
                float dhdz = (hU - hD) / dzSpan;

                float nx = -dhdx;
                float ny = 1.0f;
                float nz = -dhdz;
                float invLen = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
                nx *= invLen;
                ny *= invLen;
                nz *= invLen;

                GroundVertex& v = dst[idx];
                v.px = wx;
                v.py = heights[idx];
                v.pz = wz;
                packNormalToQuat(nx, ny, nz, v.qx, v.qy, v.qz, v.qw);
            }
        }
        return true;
    }

    struct TerrainPatch {
        filament::VertexBuffer* vertexBuffer = nullptr;
        filament::IndexBuffer* indexBuffer = nullptr;
        utils::Entity entity;

        bool create(filament::Engine& engine,
                    filament::Scene& scene,
                    filament::MaterialInstance* matInstance,
                    VertexBufferPtr initialVerts,
                    float minY,
                    float maxY) {
            if (!initialVerts || !matInstance) return false;

            vertexBuffer = filament::VertexBuffer::Builder()
                .vertexCount(VERTEX_COUNT)
                .bufferCount(1)
                .attribute(filament::VertexAttribute::POSITION, 0,
                           filament::VertexBuffer::AttributeType::FLOAT3,
                           0, sizeof(GroundVertex))
                .attribute(filament::VertexAttribute::TANGENTS, 0,
                           filament::VertexBuffer::AttributeType::SHORT4,
                           12, sizeof(GroundVertex))
                .normalized(filament::VertexAttribute::TANGENTS)
                .build(engine);

            indexBuffer = filament::IndexBuffer::Builder()
                .indexCount(INDEX_COUNT)
                .bufferType(filament::IndexBuffer::IndexType::USHORT)
                .build(engine);

            if (!vertexBuffer || !indexBuffer) {
                destroy(engine, scene);
                return false;
            }

            auto* rawIndices = static_cast<uint16_t*>(
                std::malloc(static_cast<size_t>(INDEX_COUNT) * sizeof(uint16_t)));
            if (!rawIndices) {
                destroy(engine, scene);
                return false;
            }

            size_t cursor = 0;
            for (uint32_t iz = 0; iz < GRID_CELLS; ++iz) {
                for (uint32_t ix = 0; ix < GRID_CELLS; ++ix) {
                    uint16_t i00 = static_cast<uint16_t>(iz * GRID_VERTS + ix);
                    uint16_t i10 = static_cast<uint16_t>(i00 + 1);
                    uint16_t i01 = static_cast<uint16_t>(i00 + GRID_VERTS);
                    uint16_t i11 = static_cast<uint16_t>(i01 + 1);

                    rawIndices[cursor++] = i00;
                    rawIndices[cursor++] = i01;
                    rawIndices[cursor++] = i10;

                    rawIndices[cursor++] = i10;
                    rawIndices[cursor++] = i01;
                    rawIndices[cursor++] = i11;
                }
            }

            filament::IndexBuffer::BufferDescriptor ibd(
                rawIndices,
                static_cast<size_t>(INDEX_COUNT) * sizeof(uint16_t),
                [](void* buf, size_t, void*) { std::free(buf); }
            );
            indexBuffer->setBuffer(engine, std::move(ibd));

            uploadVertices(engine, std::move(initialVerts));

            float centerY = 0.5f * (minY + maxY);
            float halfY = std::max(0.5f, 0.5f * (maxY - minY) + 0.5f);

            entity = utils::EntityManager::get().create();
            filament::RenderableManager::Builder(1)
                .boundingBox({{0.0f, centerY, 0.0f}, {WORLD_HALF, halfY, WORLD_HALF}})
                .material(0, matInstance)
                .geometry(0, filament::RenderableManager::PrimitiveType::TRIANGLES,
                          vertexBuffer, indexBuffer, 0, INDEX_COUNT)
                .culling(true)
                .receiveShadows(true)
                .castShadows(true)
                .build(engine, entity);

            scene.addEntity(entity);
            return true;
        }

        void uploadVertices(filament::Engine& engine, VertexBufferPtr verts) {
            if (!vertexBuffer || !verts) return;
            filament::VertexBuffer::BufferDescriptor vbd(
                verts.release(),
                static_cast<size_t>(VERTEX_COUNT) * sizeof(GroundVertex),
                [](void* buf, size_t, void*) { std::free(buf); }
            );
            vertexBuffer->setBufferAt(engine, 0, std::move(vbd));
        }

        void updateBounds(filament::Engine& engine, float minY, float maxY) {
            if (entity.isNull()) return;
            auto& rm = engine.getRenderableManager();
            auto ri = rm.getInstance(entity);
            if (!ri) return;
            float centerY = 0.5f * (minY + maxY);
            float halfY = std::max(0.5f, 0.5f * (maxY - minY) + 0.5f);
            filament::Box box{};
            box.center = {0.0f, centerY, 0.0f};
            box.halfExtent = {WORLD_HALF, halfY, WORLD_HALF};
            rm.setAxisAlignedBoundingBox(ri, box);
        }

        void destroy(filament::Engine& engine, filament::Scene& scene) {
            if (!entity.isNull()) {
                scene.remove(entity);
                engine.destroy(entity);
                utils::EntityManager::get().destroy(entity);
                entity = utils::Entity();
            }
            if (vertexBuffer) {
                engine.destroy(vertexBuffer);
                vertexBuffer = nullptr;
            }
            if (indexBuffer) {
                engine.destroy(indexBuffer);
                indexBuffer = nullptr;
            }
        }
    };
}

extern "C" JNIEXPORT void JNICALL
Java_com_myengine_MainActivity_nativeOnHeightmapBytes(JNIEnv* env, jclass, jbyteArray data) {
    if (!data) return;
    jsize len = env->GetArrayLength(data);

    if (len <= 0 || static_cast<size_t>(len) > MAX_MAP_BYTES) {
        std::lock_guard<std::mutex> lock(gHeightmapMutex);
        gMapTooLarge = true;
        gHasPendingMap = false;
        gPendingMapBytes.clear();
        return;
    }

    std::vector<uint8_t> buffer(static_cast<size_t>(len));
    env->GetByteArrayRegion(data, 0, len, reinterpret_cast<jbyte*>(buffer.data()));
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return;
    }

    std::lock_guard<std::mutex> lock(gHeightmapMutex);
    gPendingMapBytes = std::move(buffer);
    gMapTooLarge = false;
    gHasPendingMap = true;
}

static void launchAndroidHeightmapPicker() {
    auto* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    auto activity = static_cast<jobject>(SDL_GetAndroidActivity());
    if (!env || !activity) return;

    jclass cls = env->GetObjectClass(activity);
    if (cls) {
        jmethodID mid = env->GetMethodID(cls, "openHeightmapPicker", "()V");
        if (mid) {
            env->CallVoidMethod(activity, mid);
        }
        env->DeleteLocalRef(cls);
    }
    if (env->ExceptionCheck()) env->ExceptionClear();
    env->DeleteLocalRef(activity);
}

class GroundAction : public IAction {
    filament::Material* material = nullptr;
    filament::MaterialInstance* matInstance = nullptr;
    TerrainPatch patch;
    HeightSource heightSource;

    std::thread workerThread;
    std::atomic<bool> workerBusy{false};
    std::atomic<bool> cancelRequested{false};
    std::mutex readyMutex;
    std::unique_ptr<DecodedHeightmap> readyMap;

    int resumeDelayFrames = 0;
    float roughness = 0.78f;
    float metallic = 0.0f;
    float gridStrength = 0.45f;
    float gridScale = 2.0f;
    float slopeBlend = 0.0f;
    std::string statusText = "Flat 200m";

    void applyMaterialParams() {
        if (!matInstance) return;
        const bool isTerrain = (heightSource.mode == GroundMode::Heightmap && heightSource.hasMap());

        filament::math::float3 baseCol = isTerrain
            ? filament::math::float3{0.24f, 0.34f, 0.21f}
            : filament::math::float3{0.24f, 0.27f, 0.31f};
        filament::math::float3 slopeCol = {0.36f, 0.34f, 0.31f};
        filament::math::float3 gridCol = {0.58f, 0.64f, 0.72f};

        matInstance->setParameter("baseColor", filament::RgbType::sRGB, baseCol);
        matInstance->setParameter("slopeColor", filament::RgbType::sRGB, slopeCol);
        matInstance->setParameter("gridColor", filament::RgbType::sRGB, gridCol);
        matInstance->setParameter("roughness", roughness);
        matInstance->setParameter("metallic", metallic);
        matInstance->setParameter("gridStrength", gridStrength);
        matInstance->setParameter("gridScale", gridScale);
        matInstance->setParameter("slopeBlend", slopeBlend);
    }

    void rebuildPatch(EngineContext& ctx) {
        if (!ctx.engine || !ctx.scene) return;
        VertexBufferPtr verts;
        float minY = 0.0f, maxY = 0.0f;
        if (!buildPatchVertices(heightSource, verts, minY, maxY)) {
            statusText = "Mesh Alloc Failed";
            return;
        }
        patch.uploadVertices(*ctx.engine, std::move(verts));
        patch.updateBounds(*ctx.engine, minY, maxY);
    }

    void switchMode(EngineContext& ctx, GroundMode nextMode) {
        heightSource.mode = nextMode;
        if (nextMode == GroundMode::Flat) {
            gridStrength = 0.45f;
            slopeBlend = 0.0f;
            statusText = "Flat 200m";
        } else if (heightSource.hasMap()) {
            gridStrength = 0.10f;
            slopeBlend = 0.85f;
            statusText = heightSource.isHdrMap ? "Map Ready (HDR)" : "Map Ready (Linear)";
        } else {
            gridStrength = 0.45f;
            slopeBlend = 0.0f;
            statusText = "No Map Loaded";
        }
        applyMaterialParams();
        rebuildPatch(ctx);
    }

public:
    const char* name() const override { return "Hybrid PBR Ground"; }

    void onInit(EngineContext& ctx) override {
        if (!ctx.engine || !ctx.scene) return;

        material = filament::Material::Builder()
                       .package(GROUND_MAT_DATA, GROUND_MAT_SIZE)
                       .build(*ctx.engine);
        if (!material) {
            statusText = "Material Failed";
            return;
        }

        matInstance = material->createInstance();
        if (!matInstance) {
            statusText = "Instance Failed";
            return;
        }

        applyMaterialParams();

        VertexBufferPtr initialVerts;
        float minY = 0.0f, maxY = 0.0f;
        if (!buildPatchVertices(heightSource, initialVerts, minY, maxY) ||
            !patch.create(*ctx.engine, *ctx.scene, matInstance, std::move(initialVerts), minY, maxY)) {
            statusText = "Ground Init Failed";
            return;
        }

        ctx.sampleGroundHeight = [this](float x, float z) -> float {
            return heightSource.sampleWorld(x, z);
        };
    }

    void onEvent(EngineContext&, const SDL_Event& event) override {
        if (event.type == SDL_EVENT_DID_ENTER_FOREGROUND) {
            resumeDelayFrames = 4;
        }
    }

    void onUpdate(EngineContext& ctx, float) override {
        std::unique_ptr<DecodedHeightmap> completed;
        {
            std::lock_guard<std::mutex> lock(readyMutex);
            if (readyMap) {
                completed = std::move(readyMap);
            }
        }
        if (completed) {
            if (workerThread.joinable() && !workerBusy.load()) {
                workerThread.join();
            }
            if (completed->ok) {
                heightSource.mapW = completed->w;
                heightSource.mapH = completed->h;
                heightSource.isHdrMap = completed->isHdr;
                heightSource.rawSamples = std::move(completed->rawSamples);
                heightSource.smoothSamples = std::move(completed->smoothSamples);
                heightSource.rebuildBaseGrid();
                switchMode(ctx, GroundMode::Heightmap);
            } else {
                statusText = completed->errorMsg.empty() ? "Map Load Failed" : completed->errorMsg;
            }
        }

        if (resumeDelayFrames > 0) {
            --resumeDelayFrames;
            return;
        }

        if (!workerBusy.load()) {
            std::vector<uint8_t> bytes;
            bool tooLarge = false;
            {
                std::lock_guard<std::mutex> lock(gHeightmapMutex);
                if (gMapTooLarge) {
                    tooLarge = true;
                    gMapTooLarge = false;
                } else if (gHasPendingMap) {
                    bytes = std::move(gPendingMapBytes);
                    gHasPendingMap = false;
                }
            }

            if (tooLarge) {
                statusText = "Map Too Large (Max 32MB)";
            } else if (!bytes.empty()) {
                if (workerThread.joinable()) workerThread.join();
                workerBusy.store(true);
                statusText = "Loading Map...";
                workerThread = std::thread([this, data = std::move(bytes)]() {
                    auto decoded = decodeHeightmapOnCpu(data, cancelRequested);
                    if (!cancelRequested.load()) {
                        std::lock_guard<std::mutex> lock(readyMutex);
                        readyMap = std::move(decoded);
                    }
                    workerBusy.store(false);
                });
            }
        }
    }

    void onGui(EngineContext& ctx) override {
        ImGuiWindowFlags pillFlags = ImGuiWindowFlags_NoDecoration |
                                     ImGuiWindowFlags_AlwaysAutoResize |
                                     ImGuiWindowFlags_NoSavedSettings |
                                     ImGuiWindowFlags_NoMove;

        const bool panelOpen = (ctx.activeTopPanel == 2);

        ImGui::SetNextWindowPos(ImVec2(148, 18), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.65f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10, 6));

        ImGui::Begin("##GroundPill", nullptr, pillFlags);
        ctx.recordGuiWindow();
        if (ImGui::Button(panelOpen ? "Ground  v" : "Ground  >")) {
            ctx.activeTopPanel = panelOpen ? 0 : 2;
        }
        ImGui::End();

        if (panelOpen) {
            ImGui::SetNextWindowPos(ImVec2(14, 62), ImGuiCond_Always);
            ImGui::SetNextWindowBgAlpha(0.82f);
            ImGui::Begin("##GroundMenu", nullptr, pillFlags);
            ctx.recordGuiWindow();

            auto modeBtn = [&](const char* label, GroundMode m, float w) {
                bool active = (heightSource.mode == m);
                if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.52f, 0.85f, 1.0f));
                if (ImGui::Button(label, ImVec2(w, 28))) {
                    switchMode(ctx, m);
                }
                if (active) ImGui::PopStyleColor();
            };

            modeBtn("Flat", GroundMode::Flat, 103);
            ImGui::SameLine();
            modeBtn("Heightmap", GroundMode::Heightmap, 104);

            const bool loading = workerBusy.load();
            if (loading) ImGui::BeginDisabled();
            if (ImGui::Button(loading ? "Loading Map..." : "Pick Heightmap (Gallery)", ImVec2(215, 30))) {
                launchAndroidHeightmapPicker();
            }
            if (loading) ImGui::EndDisabled();

            const bool mapControlsDisabled = (heightSource.mode == GroundMode::Flat || !heightSource.hasMap());
            if (mapControlsDisabled) ImGui::BeginDisabled();

            ImGui::SetNextItemWidth(145.0f);
            if (ImGui::SliderFloat("Height", &heightSource.heightScale, 1.0f, 35.0f, "%.1fm")) {
                rebuildPatch(ctx);
            }

            if (ImGui::Checkbox("Smooth Terrain", &heightSource.smoothEnabled)) {
                heightSource.rebuildBaseGrid();
                rebuildPatch(ctx);
            }

            if (mapControlsDisabled) ImGui::EndDisabled();

            ImGui::SetNextItemWidth(145.0f);
            if (ImGui::SliderFloat("Rough", &roughness, 0.10f, 1.0f, "%.2f")) {
                applyMaterialParams();
            }

            ImGui::SetNextItemWidth(145.0f);
            if (ImGui::SliderFloat("Grid", &gridStrength, 0.0f, 1.0f, "%.2f")) {
                applyMaterialParams();
            }

            ImGui::TextDisabled("%s", statusText.c_str());
            ImGui::End();
        }

        ImGui::PopStyleVar(2);
    }

    void onShutdown(EngineContext& ctx) override {
        cancelRequested.store(true);
        if (workerThread.joinable()) {
            workerThread.join();
        }
        {
            std::lock_guard<std::mutex> lock(readyMutex);
            readyMap.reset();
        }
        ctx.sampleGroundHeight = nullptr;

        if (!ctx.engine || !ctx.scene) return;
        patch.destroy(*ctx.engine, *ctx.scene);
        if (matInstance) {
            ctx.engine->destroy(matInstance);
            matInstance = nullptr;
        }
        if (material) {
            ctx.engine->destroy(material);
            material = nullptr;
        }
    }
};

REGISTER_ACTION(GroundAction)
