#include "api.h"

#include <SDL3/SDL_system.h>
#include <filament/Texture.h>
#include <jni.h>
#include <math/vec3.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace {
    constexpr uint32_t SKY_FACE_STD  = 512;   // Auto-used for <= 1K images
    constexpr uint32_t SKY_FACE_HIGH = 1024;  // Auto-used for 2K/4K images
    constexpr uint32_t REFL_BASE_SIZE = 64;   // 64 -> 1 (7 mip levels) for smooth IBL reflections
    constexpr uint8_t  REFL_MIP_LEVELS = 7;

    constexpr size_t   MAX_INPUT_BYTES = 64u * 1024u * 1024u; // 64 MiB safety cap
    constexpr int      MAX_IMAGE_W = 8192;
    constexpr int      MAX_IMAGE_H = 4096;
    constexpr uint64_t MAX_IMAGE_PIXELS = 33'554'432ULL;      // 8192 * 4096

    constexpr float    MAX_HDR_VAL = 50000.0f;
    constexpr float    PI = 3.14159265358979323846f;
    constexpr float    INV_PI = 1.0f / PI;
    constexpr float    INV_TWO_PI = 1.0f / (2.0f * PI);

    std::mutex gSkyMutex;
    std::vector<uint8_t> gPendingBytes;
    bool gHasPendingSky = false;
    bool gPendingTooLarge = false;

    struct MallocDeleter {
        void operator()(void* ptr) const noexcept { std::free(ptr); }
    };
    using HalfBuffer = std::unique_ptr<uint16_t[], MallocDeleter>;

    struct StbiDeleter {
        void operator()(float* ptr) const noexcept { stbi_image_free(ptr); }
    };
    using StbiFloatPtr = std::unique_ptr<float, StbiDeleter>;

    struct PreparedSkyData {
        uint32_t skyFaceSize = SKY_FACE_STD;
        std::array<HalfBuffer, 6> skyFaces;
        std::array<std::array<HalfBuffer, REFL_MIP_LEVELS>, 6> reflMips;
        filament::math::float3 sh[9]{};
        bool ok = false;
        std::string errorMsg;
    };

    inline float cleanHdr(float v) {
        if (!std::isfinite(v) || v < 0.0f) return 0.0f;
        return std::min(v, MAX_HDR_VAL);
    }

    // Non-negative float -> IEEE-754 half float (native GLES 3.0+ RGBA16F)
    inline uint16_t floatToHalf(float value) {
        value = cleanHdr(value);
        if (value <= 0.0f) return 0;

        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));

        uint32_t exp = (bits >> 23) & 0xFFu;
        uint32_t mant = bits & 0x7FFFFFu;
        if (exp == 0) return 0;

        int newExp = static_cast<int>(exp) - 127 + 15;
        if (newExp >= 31) return 0x7BFFu;
        if (newExp <= 0) {
            if (newExp < -10) return 0;
            mant = (mant | 0x800000u) >> (1 - newExp);
            return static_cast<uint16_t>((mant + 0x1000u) >> 13);
        }

        uint32_t halfBits = (static_cast<uint32_t>(newExp) << 10) + ((mant + 0x1000u) >> 13);
        if (halfBits > 0x7BFFu) halfBits = 0x7BFFu;
        return static_cast<uint16_t>(halfBits);
    }

    // OpenGL / Filament cubemap face direction from normalized (u, v) in [-1, 1]
    inline void faceDirection(uint32_t face, float u, float v, float& dx, float& dy, float& dz) {
        switch (face) {
            case 0:  dx =  1.0f; dy = -v;    dz = -u;    break; // +X
            case 1:  dx = -1.0f; dy = -v;    dz =  u;    break; // -X
            case 2:  dx =  u;    dy =  1.0f; dz =  v;    break; // +Y
            case 3:  dx =  u;    dy = -1.0f; dz = -v;    break; // -Y
            case 4:  dx =  u;    dy = -v;    dz =  1.0f; break; // +Z
            default: dx = -u;    dy = -v;    dz = -1.0f; break; // -Z
        }
        float invLen = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
        dx *= invLen;
        dy *= invLen;
        dz *= invLen;
    }

    // Exact bilinear equirectangular sampling with proper north/south pole clamping
    inline void sampleEquirect(const float* src, int w, int h, float dx, float dy, float dz,
                               float& r, float& g, float& b) {
        float u = std::atan2(dz, dx) * INV_TWO_PI + 0.5f;
        float v = 0.5f - std::asin(std::clamp(dy, -1.0f, 1.0f)) * INV_PI;

        float fx = u * static_cast<float>(w) - 0.5f;
        float fy = v * static_cast<float>(h) - 0.5f;

        const int rawX0 = static_cast<int>(std::floor(fx));
        const int rawY0 = static_cast<int>(std::floor(fy));
        const int rawY1 = rawY0 + 1;

        const float tx = fx - static_cast<float>(rawX0);
        const float ty = fy - static_cast<float>(rawY0);

        const int x0 = ((rawX0 % w) + w) % w;
        const int x1 = (x0 + 1) % w;
        const int y0 = std::clamp(rawY0, 0, h - 1);
        const int y1 = std::clamp(rawY1, 0, h - 1);

        const float* p00 = src + (static_cast<size_t>(y0) * w + x0) * 4;
        const float* p10 = src + (static_cast<size_t>(y0) * w + x1) * 4;
        const float* p01 = src + (static_cast<size_t>(y1) * w + x0) * 4;
        const float* p11 = src + (static_cast<size_t>(y1) * w + x1) * 4;

        float w00 = (1.0f - tx) * (1.0f - ty);
        float w10 = tx * (1.0f - ty);
        float w01 = (1.0f - tx) * ty;
        float w11 = tx * ty;

        r = cleanHdr(p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11);
        g = cleanHdr(p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11);
        b = cleanHdr(p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11);
    }

    // 3-band irradiance Spherical Harmonics for diffuse ambient lighting
    void computeIrradianceSH(const float* src, int w, int h, filament::math::float3 sh[9]) {
        for (int i = 0; i < 9; ++i) sh[i] = {0.0f, 0.0f, 0.0f};

        constexpr int SW = 64;
        constexpr int SH_H = 32;
        float weightSum = 0.0f;

        for (int y = 0; y < SH_H; ++y) {
            float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(SH_H);
            float theta = (0.5f - v) * PI;
            float cosTheta = std::cos(theta);
            float sinTheta = std::sin(theta);

            int sy = std::clamp(static_cast<int>(v * h), 0, h - 1);
            float wVal = cosTheta;

            for (int x = 0; x < SW; ++x) {
                float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(SW);
                float phi = (u - 0.5f) * (2.0f * PI);

                float dx = cosTheta * std::cos(phi);
                float dy = sinTheta;
                float dz = cosTheta * std::sin(phi);

                int sx = std::clamp(static_cast<int>(u * w), 0, w - 1);
                const float* p = src + (static_cast<size_t>(sy) * w + sx) * 4;
                filament::math::float3 c = {
                    std::min(cleanHdr(p[0]), 50.0f),
                    std::min(cleanHdr(p[1]), 50.0f),
                    std::min(cleanHdr(p[2]), 50.0f)
                };

                weightSum += wVal;
                sh[0] += c * (0.282095f * wVal);
                sh[1] += c * (0.488603f * dy * (2.0f / 3.0f) * wVal);
                sh[2] += c * (0.488603f * dz * (2.0f / 3.0f) * wVal);
                sh[3] += c * (0.488603f * dx * (2.0f / 3.0f) * wVal);
                sh[4] += c * (1.092548f * dx * dy * 0.25f * wVal);
                sh[5] += c * (1.092548f * dy * dz * 0.25f * wVal);
                sh[6] += c * (0.315392f * (3.0f * dz * dz - 1.0f) * 0.25f * wVal);
                sh[7] += c * (1.092548f * dx * dz * 0.25f * wVal);
                sh[8] += c * (0.546274f * (dx * dx - dy * dy) * 0.25f * wVal);
            }
        }

        if (weightSum > 0.0f) {
            float scale = (4.0f * PI) / weightSum;
            for (int i = 0; i < 9; ++i) sh[i] *= scale;
        }
    }

    // Runs completely off the render thread: decode + cubemap + reflection mipmaps + SH
    std::unique_ptr<PreparedSkyData> prepareSkyOnCpu(const std::vector<uint8_t>& bytes,
                                                     const std::atomic<bool>& cancel) {
        auto out = std::make_unique<PreparedSkyData>();

        if (bytes.empty() || bytes.size() > MAX_INPUT_BYTES) {
            out->errorMsg = "File Too Large (Max 64MB)";
            return out;
        }

        int infoW = 0, infoH = 0, infoComp = 0;
        if (!stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &infoW, &infoH, &infoComp)) {
            out->errorMsg = "Unsupported File";
            return out;
        }

        const uint64_t totalPixels = static_cast<uint64_t>(std::max(0, infoW)) *
                                     static_cast<uint64_t>(std::max(0, infoH));
        if (infoW <= 0 || infoH <= 0 || infoW > MAX_IMAGE_W || infoH > MAX_IMAGE_H ||
            totalPixels > MAX_IMAGE_PIXELS) {
            out->errorMsg = "Image Too Large (Max 8K)";
            return out;
        }

        int w = 0, h = 0, comp = 0;
        StbiFloatPtr rawPixels(stbi_loadf_from_memory(
            bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 4));
        if (!rawPixels || w <= 0 || h <= 0) {
            out->errorMsg = "Decode Failed";
            return out;
        }
        if (cancel.load()) return out;

        const uint32_t skyFaceSize = (w >= 2048) ? SKY_FACE_HIGH : SKY_FACE_STD;
        out->skyFaceSize = skyFaceSize;

        const size_t skyFaceBytes = static_cast<size_t>(skyFaceSize) * skyFaceSize * 4 * sizeof(uint16_t);
        constexpr uint16_t HALF_ONE = 0x3C00u;

        for (uint32_t f = 0; f < 6; ++f) {
            out->skyFaces[f].reset(static_cast<uint16_t*>(std::malloc(skyFaceBytes)));
            if (!out->skyFaces[f]) {
                out->errorMsg = "Out of Memory";
                return out;
            }
            uint32_t sz = REFL_BASE_SIZE;
            for (uint8_t lvl = 0; lvl < REFL_MIP_LEVELS; ++lvl) {
                size_t mipBytes = static_cast<size_t>(sz) * sz * 4 * sizeof(uint16_t);
                out->reflMips[f][lvl].reset(static_cast<uint16_t*>(std::malloc(mipBytes)));
                if (!out->reflMips[f][lvl]) {
                    out->errorMsg = "Out of Memory";
                    return out;
                }
                if (sz > 1) sz /= 2;
            }
        }

        const float* src = rawPixels.get();
        std::array<std::thread, 6> workers;

        for (uint32_t f = 0; f < 6; ++f) {
            workers[f] = std::thread([f, src, w, h, skyFaceSize, &out, &cancel]() {
                uint16_t* skyDst = out->skyFaces[f].get();
                const float invSkySize = 1.0f / static_cast<float>(skyFaceSize);
                for (uint32_t y = 0; y < skyFaceSize; ++y) {
                    if (cancel.load()) return;
                    float v = (2.0f * (static_cast<float>(y) + 0.5f) * invSkySize) - 1.0f;
                    for (uint32_t x = 0; x < skyFaceSize; ++x) {
                        float u = (2.0f * (static_cast<float>(x) + 0.5f) * invSkySize) - 1.0f;
                        float dx, dy, dz, r, g, b;
                        faceDirection(f, u, v, dx, dy, dz);
                        sampleEquirect(src, w, h, dx, dy, dz, r, g, b);

                        size_t idx = (static_cast<size_t>(y) * skyFaceSize + x) * 4;
                        skyDst[idx + 0] = floatToHalf(r);
                        skyDst[idx + 1] = floatToHalf(g);
                        skyDst[idx + 2] = floatToHalf(b);
                        skyDst[idx + 3] = HALF_ONE;
                    }
                }

                // Base reflection face + box-filtered mip chain on CPU
                std::vector<float> cur(static_cast<size_t>(REFL_BASE_SIZE) * REFL_BASE_SIZE * 4);
                const float invReflSize = 1.0f / static_cast<float>(REFL_BASE_SIZE);
                for (uint32_t y = 0; y < REFL_BASE_SIZE; ++y) {
                    if (cancel.load()) return;
                    float v = (2.0f * (static_cast<float>(y) + 0.5f) * invReflSize) - 1.0f;
                    for (uint32_t x = 0; x < REFL_BASE_SIZE; ++x) {
                        float u = (2.0f * (static_cast<float>(x) + 0.5f) * invReflSize) - 1.0f;
                        float dx, dy, dz, r, g, b;
                        faceDirection(f, u, v, dx, dy, dz);
                        sampleEquirect(src, w, h, dx, dy, dz, r, g, b);

                        size_t idx = (static_cast<size_t>(y) * REFL_BASE_SIZE + x) * 4;
                        cur[idx + 0] = r;
                        cur[idx + 1] = g;
                        cur[idx + 2] = b;
                        cur[idx + 3] = 1.0f;
                    }
                }

                uint32_t sz = REFL_BASE_SIZE;
                for (uint8_t lvl = 0; lvl < REFL_MIP_LEVELS; ++lvl) {
                    if (cancel.load()) return;
                    uint16_t* halfDst = out->reflMips[f][lvl].get();
                    size_t pixelCount = static_cast<size_t>(sz) * sz;
                    for (size_t i = 0; i < pixelCount; ++i) {
                        halfDst[i * 4 + 0] = floatToHalf(cur[i * 4 + 0]);
                        halfDst[i * 4 + 1] = floatToHalf(cur[i * 4 + 1]);
                        halfDst[i * 4 + 2] = floatToHalf(cur[i * 4 + 2]);
                        halfDst[i * 4 + 3] = HALF_ONE;
                    }

                    if (sz > 1) {
                        uint32_t nextSz = sz / 2;
                        std::vector<float> next(static_cast<size_t>(nextSz) * nextSz * 4);
                        for (uint32_t y = 0; y < nextSz; ++y) {
                            for (uint32_t x = 0; x < nextSz; ++x) {
                                size_t d = (static_cast<size_t>(y) * nextSz + x) * 4;
                                size_t s00 = (static_cast<size_t>(y * 2) * sz + x * 2) * 4;
                                size_t s10 = s00 + 4;
                                size_t s01 = (static_cast<size_t>(y * 2 + 1) * sz + x * 2) * 4;
                                size_t s11 = s01 + 4;
                                for (int c = 0; c < 3; ++c) {
                                    next[d + c] = 0.25f * (cur[s00 + c] + cur[s10 + c] + cur[s01 + c] + cur[s11 + c]);
                                }
                                next[d + 3] = 1.0f;
                            }
                        }
                        cur = std::move(next);
                        sz = nextSz;
                    }
                }
            });
        }

        computeIrradianceSH(src, w, h, out->sh);

        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }

        if (cancel.load()) return out;
        out->ok = true;
        return out;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_myengine_MainActivity_nativeOnSkyboxBytes(JNIEnv* env, jclass, jbyteArray data) {
    if (!data) return;
    jsize len = env->GetArrayLength(data);

    if (len <= 0) {
        std::lock_guard<std::mutex> lock(gSkyMutex);
        gPendingTooLarge = true;
        gHasPendingSky = false;
        gPendingBytes.clear();
        return;
    }

    if (static_cast<size_t>(len) > MAX_INPUT_BYTES) {
        std::lock_guard<std::mutex> lock(gSkyMutex);
        gPendingTooLarge = true;
        return;
    }

    std::vector<uint8_t> buffer(static_cast<size_t>(len));
    env->GetByteArrayRegion(data, 0, len, reinterpret_cast<jbyte*>(buffer.data()));
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return;
    }

    std::lock_guard<std::mutex> lock(gSkyMutex);
    gPendingBytes = std::move(buffer);
    gPendingTooLarge = false;
    gHasPendingSky = true;
}

static void launchAndroidSkyboxPicker() {
    auto* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    auto activity = static_cast<jobject>(SDL_GetAndroidActivity());
    if (!env || !activity) return;

    jclass cls = env->GetObjectClass(activity);
    if (cls) {
        jmethodID mid = env->GetMethodID(cls, "openSkyboxPicker", "()V");
        if (mid) {
            env->CallVoidMethod(activity, mid);
        }
        env->DeleteLocalRef(cls);
    }
    if (env->ExceptionCheck()) env->ExceptionClear();
    env->DeleteLocalRef(activity);
}

class SkyboxAction : public IAction {
    filament::Texture* skyboxTex = nullptr;
    filament::Texture* reflectionsTex = nullptr;

    std::thread workerThread;
    std::atomic<bool> workerBusy{false};
    std::atomic<bool> cancelRequested{false};
    std::mutex readyMutex;
    std::unique_ptr<PreparedSkyData> readySky;

    bool panelOpen = false;
    bool isDragging = false;
    SDL_FingerID activeFinger = 0;
    int resumeDelayFrames = 0;

    float yaw = 0.0f;
    float pitch = 0.0f;
    float rotateDeg = 0.0f;
    float brightness = 1.0f;
    std::string statusText = "Default Sky";

    void applyCamera(EngineContext& ctx) {
        if (!ctx.camera) return;
        float totalYaw = yaw + rotateDeg * (PI / 180.0f);
        float cosP = std::cos(pitch);
        double dx = std::sin(totalYaw) * cosP;
        double dy = std::sin(pitch);
        double dz = -std::cos(totalYaw) * cosP;
        ctx.camera->lookAt({0.0, 1.5, 0.0}, {dx, 1.5 + dy, dz}, {0.0, 1.0, 0.0});
    }

    void applyBrightness(EngineContext& ctx) {
        if (!ctx.camera) return;
        float iso = std::clamp(100.0f * brightness, 10.0f, 800.0f);
        ctx.camera->setExposure(16.0f, 1.0f / 125.0f, iso);
    }

    void destroySkyResources(EngineContext& ctx) {
        if (!ctx.engine) return;
        if (ctx.scene) {
            ctx.scene->setSkybox(nullptr);
            ctx.scene->setIndirectLight(nullptr);
        }
        if (ctx.skybox) { ctx.engine->destroy(ctx.skybox); ctx.skybox = nullptr; }
        if (ctx.indirectLight) { ctx.engine->destroy(ctx.indirectLight); ctx.indirectLight = nullptr; }
        if (skyboxTex) { ctx.engine->destroy(skyboxTex); skyboxTex = nullptr; }
        if (reflectionsTex) { ctx.engine->destroy(reflectionsTex); reflectionsTex = nullptr; }
    }

    void resetToDefaultSky(EngineContext& ctx) {
        if (!ctx.engine || !ctx.scene) return;
        destroySkyResources(ctx);

        ctx.skybox = filament::Skybox::Builder()
                         .color({0.07f, 0.13f, 0.22f, 1.0f})
                         .build(*ctx.engine);
        if (ctx.skybox) ctx.scene->setSkybox(ctx.skybox);

        brightness = 1.0f;
        rotateDeg = 0.0f;
        applyBrightness(ctx);
        applyCamera(ctx);
        statusText = "Default Sky";
    }

    // Upload prepared CPU cubemaps to Filament on the render thread (retains old skybox on failure)
    void applyPreparedSky(EngineContext& ctx, std::unique_ptr<PreparedSkyData> data) {
        if (!ctx.engine || !ctx.scene || !data) return;
        if (!data->ok) {
            statusText = data->errorMsg.empty() ? "Load Failed" : data->errorMsg;
            return;
        }

        const uint32_t skyFaceSize = data->skyFaceSize;
        const size_t skyFaceBytes = static_cast<size_t>(skyFaceSize) * skyFaceSize * 4 * sizeof(uint16_t);

        filament::Texture* newSkyTex = filament::Texture::Builder()
            .width(skyFaceSize)
            .height(skyFaceSize)
            .levels(1)
            .sampler(filament::Texture::Sampler::SAMPLER_CUBEMAP)
            .format(filament::Texture::InternalFormat::RGBA16F)
            .build(*ctx.engine);

        filament::Texture* newReflTex = filament::Texture::Builder()
            .width(REFL_BASE_SIZE)
            .height(REFL_BASE_SIZE)
            .levels(REFL_MIP_LEVELS)
            .sampler(filament::Texture::Sampler::SAMPLER_CUBEMAP)
            .format(filament::Texture::InternalFormat::RGBA16F)
            .build(*ctx.engine);

        if (!newSkyTex || !newReflTex) {
            if (newSkyTex) ctx.engine->destroy(newSkyTex);
            if (newReflTex) ctx.engine->destroy(newReflTex);
            statusText = "GPU Texture Failed";
            return;
        }

        for (uint32_t f = 0; f < 6; ++f) {
            filament::Texture::PixelBufferDescriptor pbd(
                data->skyFaces[f].release(),
                skyFaceBytes,
                filament::Texture::Format::RGBA,
                filament::Texture::Type::HALF,
                [](void* buf, size_t, void*) { std::free(buf); }
            );
            newSkyTex->setImage(*ctx.engine, 0, 0, 0, f, skyFaceSize, skyFaceSize, 1, std::move(pbd));
        }

        for (uint32_t f = 0; f < 6; ++f) {
            uint32_t sz = REFL_BASE_SIZE;
            for (uint8_t lvl = 0; lvl < REFL_MIP_LEVELS; ++lvl) {
                size_t mipBytes = static_cast<size_t>(sz) * sz * 4 * sizeof(uint16_t);
                filament::Texture::PixelBufferDescriptor pbd(
                    data->reflMips[f][lvl].release(),
                    mipBytes,
                    filament::Texture::Format::RGBA,
                    filament::Texture::Type::HALF,
                    [](void* buf, size_t, void*) { std::free(buf); }
                );
                newReflTex->setImage(*ctx.engine, lvl, 0, 0, f, sz, sz, 1, std::move(pbd));
                if (sz > 1) sz /= 2;
            }
        }

        filament::Skybox* newSkybox = filament::Skybox::Builder()
            .environment(newSkyTex)
            .intensity(30000.0f)
            .build(*ctx.engine);

        filament::IndirectLight* newIndirect = filament::IndirectLight::Builder()
            .reflections(newReflTex)
            .irradiance(3, data->sh)
            .intensity(30000.0f)
            .build(*ctx.engine);

        if (!newSkybox || !newIndirect) {
            if (newSkybox) ctx.engine->destroy(newSkybox);
            if (newIndirect) ctx.engine->destroy(newIndirect);
            ctx.engine->destroy(newSkyTex);
            ctx.engine->destroy(newReflTex);
            statusText = "Skybox Build Failed";
            return;
        }

        // Swap cleanly only after all new GPU resources are ready
        destroySkyResources(ctx);
        skyboxTex = newSkyTex;
        reflectionsTex = newReflTex;
        ctx.skybox = newSkybox;
        ctx.indirectLight = newIndirect;

        ctx.scene->setSkybox(ctx.skybox);
        ctx.scene->setIndirectLight(ctx.indirectLight);

        applyBrightness(ctx);
        statusText = (skyFaceSize >= SKY_FACE_HIGH) ? "Sky Ready (1024)" : "Sky Ready (512)";
    }

public:
    const char* name() const override { return "Skybox & 360 Camera"; }

    void onInit(EngineContext& ctx) override {
        applyBrightness(ctx);
        applyCamera(ctx);
    }

    void onEvent(EngineContext& ctx, const SDL_Event& event) override {
        switch (event.type) {
            case SDL_EVENT_WILL_ENTER_BACKGROUND:
                isDragging = false;
                break;

            case SDL_EVENT_DID_ENTER_FOREGROUND:
                resumeDelayFrames = 4;
                break;

            case SDL_EVENT_FINGER_DOWN:
                if (!ctx.uiWantsTouch && !isDragging) {
                    isDragging = true;
                    activeFinger = event.tfinger.fingerID;
                }
                break;

            case SDL_EVENT_FINGER_MOTION:
                if (isDragging && event.tfinger.fingerID == activeFinger && !ctx.uiWantsTouch) {
                    yaw -= event.tfinger.dx * 2.6f;
                    pitch = std::clamp(pitch + event.tfinger.dy * 2.0f, -1.48f, 1.48f);
                    applyCamera(ctx);
                }
                break;

            case SDL_EVENT_FINGER_UP:
            case SDL_EVENT_FINGER_CANCELED:
                if (isDragging && event.tfinger.fingerID == activeFinger) {
                    isDragging = false;
                }
                break;

            default:
                break;
        }
    }

    void onUpdate(EngineContext& ctx, float) override {
        // 1. Apply completed background skybox on render thread (zero frame freeze)
        std::unique_ptr<PreparedSkyData> completed;
        {
            std::lock_guard<std::mutex> lock(readyMutex);
            if (readySky) {
                completed = std::move(readySky);
            }
        }
        if (completed) {
            if (workerThread.joinable() && !workerBusy.load()) {
                workerThread.join();
            }
            applyPreparedSky(ctx, std::move(completed));
        }

        if (resumeDelayFrames > 0) {
            --resumeDelayFrames;
            return;
        }

        // 2. Kick off next pending skybox decode on background thread
        if (!workerBusy.load()) {
            std::vector<uint8_t> bytes;
            bool tooLarge = false;
            {
                std::lock_guard<std::mutex> lock(gSkyMutex);
                if (gPendingTooLarge) {
                    tooLarge = true;
                    gPendingTooLarge = false;
                } else if (gHasPendingSky) {
                    bytes = std::move(gPendingBytes);
                    gHasPendingSky = false;
                }
            }

            if (tooLarge) {
                statusText = "File Too Large (Max 64MB)";
            } else if (!bytes.empty()) {
                if (workerThread.joinable()) workerThread.join();
                workerBusy.store(true);
                statusText = "Loading Sky...";
                workerThread = std::thread([this, data = std::move(bytes)]() {
                    auto prepared = prepareSkyOnCpu(data, cancelRequested);
                    if (!cancelRequested.load()) {
                        std::lock_guard<std::mutex> lock(readyMutex);
                        readySky = std::move(prepared);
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

        ImGui::SetNextWindowPos(ImVec2(14, 18), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.65f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10, 6));

        ImGui::Begin("##SkyPill", nullptr, pillFlags);
        ctx.recordGuiWindow();
        if (ImGui::Button(panelOpen ? "Sky  v" : "Sky  >")) {
            panelOpen = !panelOpen;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("%.0f FPS", ctx.fps);
        ImGui::End();

        if (panelOpen) {
            ImGui::SetNextWindowPos(ImVec2(14, 62), ImGuiCond_Always);
            ImGui::SetNextWindowBgAlpha(0.82f);
            ImGui::Begin("##SkyMenu", nullptr, pillFlags);
            ctx.recordGuiWindow();

            const bool loading = workerBusy.load();
            if (loading) ImGui::BeginDisabled();
            if (ImGui::Button(loading ? "Loading Sky..." : "Pick Sky (HDR / JPG / PNG)", ImVec2(215, 32))) {
                launchAndroidSkyboxPicker();
            }
            if (loading) ImGui::EndDisabled();

            ImGui::SetNextItemWidth(145.0f);
            if (ImGui::SliderFloat("Bright", &brightness, 0.2f, 3.0f, "%.2f")) {
                applyBrightness(ctx);
            }

            ImGui::SetNextItemWidth(145.0f);
            if (ImGui::SliderFloat("Rotate", &rotateDeg, 0.0f, 360.0f, "%.0f")) {
                applyCamera(ctx);
            }

            if (ImGui::Button("Reset Default", ImVec2(105, 26))) {
                resetToDefaultSky(ctx);
            }
            ImGui::SameLine();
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
            readySky.reset();
        }
        destroySkyResources(ctx);
    }
};

REGISTER_ACTION(SkyboxAction)
