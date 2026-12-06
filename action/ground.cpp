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
        Hills = 1,
        Heightmap = 2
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
        void operator()(float* ptr) const noexcept { stbi_image_free(ptr); }
    };
    using StbiFloatPtr = std::unique_ptr<float, StbiDeleter>;

    inline int16_t packSnorm16(float v) {
        return static_cast<int16_t>(std::lround(std::clamp(v, -1.0f, 1.0f) * 32767.0f));
    }

    // Pack orthonormal right-handed [T, B, N] basis into Filament SHORT4 quaternion
    inline void packNormalToQuat(float nx, float ny, float nz,
                                 int16_t& qx, int16_t& qy, int16_t& qz, int16_t& qw) {
        // Tangent along +X orthogonalized against N (ny > 0 for all heightfields)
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

        // Bitangent B = N x T (guarantees right-handed T x B = N)
        float bx = ny * tz - nz * ty;
        float by = nz * tx - nx * tz;
        float bz = nx * ty - ny * tx;

        // Rotation matrix columns: col0 = T, col1 = B, col2 = N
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

        // Keep w strictly positive so Filament SHORT4 preserves right-handed sign
        if (w < 0.0f) { x = -x; y = -y; z = -z; w = -w; }
        if (w < 1e-4f) w = 1e-4f;
        float invQ = 1.0f / std::sqrt(x * x + y * y + z * z + w * w);
        qx = packSnorm16(x * invQ);
        qy = packSnorm16(y * invQ);
        qz = packSnorm16(z * invQ);
        qw = std::max<int16_t>(1, packSnorm16(w * invQ));
    }

    // Smooth deterministic 2D value noise + 4-octave FBM for procedural hills
    inline float hash2D(int x, int z) {
        uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(z) * 668265263u;
        h = (h ^ (h >> 13)) * 1274126177u;
        return static_cast<float>((h ^ (h >> 16)) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    }

    inline float valueNoise(float x, float z) {
        int xi = static_cast<int>(std::floor(x));
        int zi = static_cast<int>(std::floor(z));
        float xf = x - static_cast<float>(xi);
        float zf = z - static_cast<float>(zi);

        // Quintic smoothstep for C2-continuous hills
        float u = xf * xf * xf * (xf * (xf * 6.0f - 15.0f) + 10.0f);
        float v = zf * zf * zf * (zf * (zf * 6.0f - 15.0f) + 10.0f);

        float a = hash2D(xi, zi);
        float b = hash2D(xi + 1, zi);
        float c = hash2D(xi, zi + 1);
        float d = hash2D(xi + 1, zi + 1);

        float x1 = a + (b - a) * u;
        float x2 = c + (d - c) * u;
        return x1 + (x2 - x1) * v;
    }

    inline float sampleProceduralHills(float worldX, float worldZ, float maxHeight) {
        float nx = worldX * 0.022f;
        float nz = worldZ * 0.022f;

        float sum = 0.0f;
        float amp = 0.55f;
        float freq = 1.0f;
        for (int oct = 0; oct < 4; ++oct) {
            sum += valueNoise(nx * freq + 17.3f * oct, nz * freq - 11.7f * oct) * amp;
            freq *= 2.05f;
            amp *= 0.48f;
        }

        // Gentle open clearing near origin so initial camera view looks across scenic hills
        float dist = std::sqrt(worldX * worldX + worldZ * worldZ);
        float centerMask = std::clamp((dist - 4.0f) / 22.0f, 0.0f, 1.0f);
        centerMask = centerMask * centerMask * (3.0f - 2.0f * centerMask);
        float blended = sum * (0.22f + 0.78f * centerMask);
        return (blended - 0.18f) * maxHeight;
    }

    // Chunk-ready height provider: queries exact world height for Flat, Hills, or Heightmap
    struct HeightSource {
        GroundMode mode = GroundMode::Flat;
        float heightScale = 10.0f;
        int mapW = 0;
        int mapH = 0;
        std::vector<float> mapSamples; // Normalized [0..1] luminance grid

        bool hasMap() const {
            return mapW > 1 && mapH > 1 &&
                   mapSamples.size() == static_cast<size_t>(mapW) * static_cast<size_t>(mapH);
        }

        float sampleNormalizedMap(float u, float v) const {
            if (!hasMap()) return 0.0f;
            float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(mapW - 1);
            float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(mapH - 1);

            int x0 = static_cast<int>(std::floor(fx));
            int y0 = static_cast<int>(std::floor(fy));
            int x1 = std::min(x0 + 1, mapW - 1);
            int y1 = std::min(y0 + 1, mapH - 1);
            float tx = fx - static_cast<float>(x0);
            float ty = fy - static_cast<float>(y0);

            float h00 = mapSamples[static_cast<size_t>(y0) * mapW + x0];
            float h10 = mapSamples[static_cast<size_t>(y0) * mapW + x1];
            float h01 = mapSamples[static_cast<size_t>(y1) * mapW + x0];
            float h11 = mapSamples[static_cast<size_t>(y1) * mapW + x1];

            float top = h00 + (h10 - h00) * tx;
            float bot = h01 + (h11 - h01) * tx;
            return top + (bot - top) * ty;
        }

        float sampleWorld(float worldX, float worldZ) const {
            if (mode == GroundMode::Flat) return 0.0f;
            if (mode == GroundMode::Hills) {
                return sampleProceduralHills(worldX, worldZ, heightScale);
            }
            if (!hasMap()) return 0.0f;
            float u = (worldX + WORLD_HALF) / WORLD_SIZE;
            float v = (worldZ + WORLD_HALF) / WORLD_SIZE;
            return sampleNormalizedMap(u, v) * heightScale;
        }
    };

    struct DecodedHeightmap {
        int w = 0;
        int h = 0;
        std::vector<float> samples;
        bool ok = false;
        std::string errorMsg;
    };

    // Off-thread safe heightmap decode (PNG / JPG / BMP / TGA / HDR)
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
        StbiFloatPtr raw(stbi_loadf_from_memory(
            bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 1));
        if (!raw || w < 2 || h < 2) {
            out->errorMsg = "Decode Failed";
            return out;
        }
        if (cancel.load()) return out;

        // Downsample large heightmaps cleanly to <= 512x512 for fast sampling & tiny RAM
        constexpr int MAX_STORED = 512;
        int dstW = w;
        int dstH = h;
        while (dstW > MAX_STORED || dstH > MAX_STORED) {
            dstW = std::max(2, dstW / 2);
            dstH = std::max(2, dstH / 2);
        }

        out->w = dstW;
        out->h = dstH;
        out->samples.resize(static_cast<size_t>(dstW) * static_cast<size_t>(dstH));

        const float* src = raw.get();
        float minV = 1e9f;
        float maxV = -1e9f;

        for (int y = 0; y < dstH; ++y) {
            if (cancel.load()) return out;
            int sy = std::min(h - 1, static_cast<int>((static_cast<float>(y) + 0.5f) * h / dstH));
            for (int x = 0; x < dstW; ++x) {
                int sx = std::min(w - 1, static_cast<int>((static_cast<float>(x) + 0.5f) * w / dstW));
                float v = src[static_cast<size_t>(sy) * w + sx];
                if (!std::isfinite(v)) v = 0.0f;
                out->samples[static_cast<size_t>(y) * dstW + x] = v;
                minV = std::min(minV, v);
                maxV = std::max(maxV, v);
            }
        }

        // Normalize cleanly to [0..1] so HDR or low-contrast maps always give predictable height
        float range = maxV - minV;
        if (range > 1e-5f) {
            float invRange = 1.0f / range;
            for (float& v : out->samples) {
                v = (v - minV) * invRange;
            }
        } else {
            std::fill(out->samples.begin(), out->samples.end(), 0.0f);
        }

        out->ok = true;
        return out;
    }

    // Build smooth vertex positions + central-difference normals for a TerrainPatch
    bool buildPatchVertices(const HeightSource& source,
                            VertexBufferPtr& outVerts,
                            float& outMinY,
                            float& outMaxY) {
        outVerts.reset(static_cast<GroundVertex*>(
            std::malloc(static_cast<size_t>(VERTEX_COUNT) * sizeof(GroundVertex))));
        if (!outVerts) return false;

        std::vector<float> heights(VERTEX_COUNT);
        outMinY = 1e9f;
        outMaxY = -1e9f;

        for (uint32_t iz = 0; iz < GRID_VERTS; ++iz) {
            float wz = -WORLD_HALF + static_cast<float>(iz) * CELL_STEP;
            for (uint32_t ix = 0; ix < GRID_VERTS; ++ix) {
                float wx = -WORLD_HALF + static_cast<float>(ix) * CELL_STEP;
                float h = source.sampleWorld(wx, wz);
                heights[iz * GRID_VERTS + ix] = h;
                outMinY = std::min(outMinY, h);
                outMaxY = std::max(outMaxY, h);
            }
        }

        GroundVertex* dst = outVerts.get();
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

    // Single modular terrain patch (can be instanced into chunks later without rewrite)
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

            // Build CCW upward-facing triangle indices once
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
            rm.setAxisAlignedBoundingBox(
                ri, filament::Box().set({0.0f, centerY, 0.0f}, {WORLD_HALF, halfY, WORLD_HALF}));
        }

        void destroy(filament::Engine& engine, filament::Scene& scene) {
            if (!entity.isNull()) {
                scene.remove(entity);
                engine.destroy(entity);
                utils::EntityManager::get().destroy(entity);
                entity.clear();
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
        const bool isFlat = (heightSource.mode == GroundMode::Flat);

        filament::math::float3 baseCol = isFlat
            ? filament::math::float3{0.24f, 0.27f, 0.31f}
            : filament::math::float3{0.24f, 0.34f, 0.21f};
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
        } else if (nextMode == GroundMode::Hills) {
            gridStrength = 0.12f;
            slopeBlend = 0.85f;
            statusText = "Hills Ready";
        } else {
            gridStrength = 0.10f;
            slopeBlend = 0.85f;
            statusText = heightSource.hasMap() ? "Map Ready" : "Pick Map Image";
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

        // Expose exact ground height query for camera, player, vehicles & physics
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
        // 1. Apply decoded heightmap on render thread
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
                heightSource.mapSamples = std::move(completed->samples);
                switchMode(ctx, GroundMode::Heightmap);
            } else {
                statusText = completed->errorMsg.empty() ? "Map Load Failed" : completed->errorMsg;
            }
        }

        if (resumeDelayFrames > 0) {
            --resumeDelayFrames;
            return;
        }

        // 2. Start background heightmap decode if user picked a file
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

            modeBtn("Flat", GroundMode::Flat, 64);
            ImGui::SameLine();
            modeBtn("Hills", GroundMode::Hills, 68);
            ImGui::SameLine();
            modeBtn("Map", GroundMode::Heightmap, 66);

            const bool loading = workerBusy.load();
            if (loading) ImGui::BeginDisabled();
            if (ImGui::Button(loading ? "Loading Map..." : "Pick Heightmap (Gallery)", ImVec2(215, 30))) {
                launchAndroidHeightmapPicker();
            }
            if (loading) ImGui::EndDisabled();

            ImGui::SetNextItemWidth(145.0f);
            bool heightDisabled = (heightSource.mode == GroundMode::Flat);
            if (heightDisabled) ImGui::BeginDisabled();
            if (ImGui::SliderFloat("Height", &heightSource.heightScale, 1.0f, 35.0f, "%.1fm")) {
                rebuildPatch(ctx);
            }
            if (heightDisabled) ImGui::EndDisabled();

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
