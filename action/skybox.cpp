#include "api.h"

#include <SDL3/SDL_system.h>
#include <filament/Texture.h>
#include <jni.h>
#include <math/vec3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace {
    constexpr uint32_t SKY_FACE_SIZE = 512;   // 512x512 per face = crisp 2K equirectangular equivalent
    constexpr uint32_t REFL_BASE_SIZE = 64;   // 64 -> 1 (7 mip levels) for smooth IndirectLight reflections
    constexpr uint8_t  REFL_MIP_LEVELS = 7;
    constexpr float    MAX_HDR_VAL = 50000.0f;
    constexpr float    PI = 3.14159265358979323846f;
    constexpr float    INV_PI = 1.0f / PI;
    constexpr float    INV_TWO_PI = 1.0f / (2.0f * PI);

    std::mutex gSkyMutex;
    std::vector<uint8_t> gPendingBytes;
    bool gHasPendingSky = false;

    std::string getTracePath() {
        static std::string cached;
        if (cached.empty()) {
            if (char* dir = SDL_GetPrefPath("myengine", "3dengine")) {
                cached = std::string(dir) + "sky_trace.txt";
                SDL_free(dir);
            }
        }
        return cached;
    }

    void writeTrace(const char* stage) {
        const std::string path = getTracePath();
        if (path.empty()) return;
        std::ofstream out(path, std::ios::trunc);
        if (out) {
            out << stage;
            out.flush();
        }
    }

    std::string readLastTrace() {
        const std::string path = getTracePath();
        if (path.empty()) return {};
        std::ifstream in(path);
        std::string line;
        if (in) std::getline(in, line);
        return line;
    }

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
            case 0: dx =  1.0f; dy = -v;    dz = -u;    break; // +X
            case 1: dx = -1.0f; dy = -v;    dz =  u;    break; // -X
            case 2: dx =  u;    dy =  1.0f; dz =  v;    break; // +Y
            case 3: dx =  u;    dy = -1.0f; dz = -v;    break; // -Y
            case 4: dx =  u;    dy = -v;    dz =  1.0f; break; // +Z
            default: dx = -u;   dy = -v;    dz = -1.0f; break; // -Z
        }
        float invLen = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
        dx *= invLen;
        dy *= invLen;
        dz *= invLen;
    }

    // Bilinear sample from equirectangular HDR/LDR float buffer (4 channels)
    inline void sampleEquirect(const float* src, int w, int h, float dx, float dy, float dz,
                               float& r, float& g, float& b) {
        float u = std::atan2(dz, dx) * INV_TWO_PI + 0.5f;
        float v = 0.5f - std::asin(std::clamp(dy, -1.0f, 1.0f)) * INV_PI;

        float fx = u * static_cast<float>(w) - 0.5f;
        float fy = v * static_cast<float>(h) - 0.5f;

        int x0 = static_cast<int>(std::floor(fx));
        int y0 = static_cast<int>(std::floor(fy));
        float tx = fx - static_cast<float>(x0);
        float ty = fy - static_cast<float>(y0);

        x0 = ((x0 % w) + w) % w;
        int x1 = (x0 + 1) % w;
        y0 = std::clamp(y0, 0, h - 1);
        int y1 = std::clamp(y0 + 1, 0, h - 1);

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

    // Compute 3-band irradiance Spherical Harmonics directly from equirectangular pixels
    void computeIrradianceSH(const float* src, int w, int h, filament::math::float3 sh[9]) {
        for (int i = 0; i < 9; ++i) sh[i] = {0.0f, 0.0f, 0.0f};

        constexpr int SW = 64;
        constexpr int SH_H = 32;
        float weightSum = 0.0f;

        for (int y = 0; y < SH_H; ++y) {
            float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(SH_H);
            float theta = (0.5f - v) * PI; // [-pi/2, pi/2]
            float cosTheta = std::cos(theta);
            float sinTheta = std::sin(theta);

            int sy = std::clamp(static_cast<int>(v * h), 0, h - 1);
            float dOmega = cosTheta; // solid angle weight proportional to cos(latitude)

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

                float wVal = dOmega;
                weightSum += wVal;

                // Pre-convolved Lambertian SH basis weights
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
            for (int i = 0; i < 9; ++i) {
                sh[i] *= scale;
            }
        }
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_myengine_MainActivity_nativeOnSkyboxBytes(JNIEnv* env, jclass, jbyteArray data) {
    if (!data) return;
    jsize len = env->GetArrayLength(data);
    if (len <= 0) return;

    std::vector<uint8_t> buffer(static_cast<size_t>(len));
    env->GetByteArrayRegion(data, 0, len, reinterpret_cast<jbyte*>(buffer.data()));

    std::lock_guard<std::mutex> lock(gSkyMutex);
    gPendingBytes = std::move(buffer);
    gHasPendingSky = true;
}

static void launchAndroidSkyboxPicker() {
    auto* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv());
    auto activity = static_cast<jobject>(SDL_GetAndroidActivity());
    if (!env || !activity) return;

    jclass cls = env->GetObjectClass(activity);
    jmethodID mid = env->GetMethodID(cls, "openSkyboxPicker", "()V");
    if (mid) {
        writeTrace("0:Picker");
        env->CallVoidMethod(activity, mid);
    }
    if (env->ExceptionCheck()) env->ExceptionClear();
    env->DeleteLocalRef(cls);
    env->DeleteLocalRef(activity);
}

class SkyboxAction : public IAction {
    filament::Texture* skyboxTex = nullptr;
    filament::Texture* reflectionsTex = nullptr;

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
        ctx.scene->setSkybox(ctx.skybox);

        brightness = 1.0f;
        rotateDeg = 0.0f;
        applyBrightness(ctx);
        applyCamera(ctx);
        statusText = "Default Sky";
    }

    void loadSkyboxFromBytes(EngineContext& ctx, const std::vector<uint8_t>& bytes) {
        if (!ctx.engine || !ctx.scene || bytes.empty()) return;

        writeTrace("1:Decode");
        int w = 0, h = 0, comp = 0;
        float* rawPixels = stbi_loadf_from_memory(
            bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 4);

        if (!rawPixels || w <= 0 || h <= 0) {
            writeTrace("OK");
            statusText = "Unsupported File";
            return;
        }

        // Convert equirectangular -> 6 skybox faces (512x512) + 6 reflection faces (64x64) in parallel
        writeTrace("2:CubeCPU");
        constexpr uint16_t HALF_ONE = 0x3C00u;
        std::array<uint16_t*, 6> skyFaces{};
        std::array<std::vector<float>, 6> reflBaseFaces{};
        std::array<std::thread, 6> workers;

        for (uint32_t f = 0; f < 6; ++f) {
            skyFaces[f] = static_cast<uint16_t*>(
                std::malloc(static_cast<size_t>(SKY_FACE_SIZE) * SKY_FACE_SIZE * 4 * sizeof(uint16_t)));
            reflBaseFaces[f].resize(static_cast<size_t>(REFL_BASE_SIZE) * REFL_BASE_SIZE * 4);
        }

        bool allocOk = true;
        for (uint32_t f = 0; f < 6; ++f) {
            if (!skyFaces[f]) allocOk = false;
        }
        if (!allocOk) {
            for (uint32_t f = 0; f < 6; ++f) std::free(skyFaces[f]);
            stbi_image_free(rawPixels);
            writeTrace("OK");
            statusText = "Memory Error";
            return;
        }

        for (uint32_t f = 0; f < 6; ++f) {
            workers[f] = std::thread([f, rawPixels, w, h, &skyFaces, &reflBaseFaces]() {
                // High-res 512x512 face for Skybox
                uint16_t* dst = skyFaces[f];
                for (uint32_t y = 0; y < SKY_FACE_SIZE; ++y) {
                    float v = (2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(SKY_FACE_SIZE)) - 1.0f;
                    for (uint32_t x = 0; x < SKY_FACE_SIZE; ++x) {
                        float u = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(SKY_FACE_SIZE)) - 1.0f;
                        float dx, dy, dz, r, g, b;
                        faceDirection(f, u, v, dx, dy, dz);
                        sampleEquirect(rawPixels, w, h, dx, dy, dz, r, g, b);

                        size_t idx = (static_cast<size_t>(y) * SKY_FACE_SIZE + x) * 4;
                        dst[idx + 0] = floatToHalf(r);
                        dst[idx + 1] = floatToHalf(g);
                        dst[idx + 2] = floatToHalf(b);
                        dst[idx + 3] = HALF_ONE;
                    }
                }

                // 64x64 base face for reflections mip chain
                float* rDst = reflBaseFaces[f].data();
                for (uint32_t y = 0; y < REFL_BASE_SIZE; ++y) {
                    float v = (2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(REFL_BASE_SIZE)) - 1.0f;
                    for (uint32_t x = 0; x < REFL_BASE_SIZE; ++x) {
                        float u = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(REFL_BASE_SIZE)) - 1.0f;
                        float dx, dy, dz, r, g, b;
                        faceDirection(f, u, v, dx, dy, dz);
                        sampleEquirect(rawPixels, w, h, dx, dy, dz, r, g, b);

                        size_t idx = (static_cast<size_t>(y) * REFL_BASE_SIZE + x) * 4;
                        rDst[idx + 0] = r;
                        rDst[idx + 1] = g;
                        rDst[idx + 2] = b;
                        rDst[idx + 3] = 1.0f;
                    }
                }
            });
        }

        filament::math::float3 sh[9];
        computeIrradianceSH(rawPixels, w, h, sh);

        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
        stbi_image_free(rawPixels);

        // Upload 6-face Skybox Cubemap (zero GPU prefilter shader required!)
        writeTrace("3:SkyTex");
        filament::Texture* newSkyTex = filament::Texture::Builder()
            .width(SKY_FACE_SIZE)
            .height(SKY_FACE_SIZE)
            .levels(1)
            .sampler(filament::Texture::Sampler::SAMPLER_CUBEMAP)
            .format(filament::Texture::InternalFormat::RGBA16F)
            .build(*ctx.engine);

        for (uint32_t f = 0; f < 6; ++f) {
            filament::Texture::PixelBufferDescriptor pbd(
                skyFaces[f],
                static_cast<size_t>(SKY_FACE_SIZE) * SKY_FACE_SIZE * 4 * sizeof(uint16_t),
                filament::Texture::Format::RGBA,
                filament::Texture::Type::HALF,
                [](void* buf, size_t, void*) { std::free(buf); }
            );
            newSkyTex->setImage(*ctx.engine, 0, 0, 0, f, SKY_FACE_SIZE, SKY_FACE_SIZE, 1, std::move(pbd));
        }

        // Upload 7-level CPU-box-filtered Reflection Cubemap for future 3D models
        writeTrace("4:ReflTex");
        filament::Texture* newReflTex = filament::Texture::Builder()
            .width(REFL_BASE_SIZE)
            .height(REFL_BASE_SIZE)
            .levels(REFL_MIP_LEVELS)
            .sampler(filament::Texture::Sampler::SAMPLER_CUBEMAP)
            .format(filament::Texture::InternalFormat::RGBA16F)
            .build(*ctx.engine);

        for (uint32_t f = 0; f < 6; ++f) {
            std::vector<float> cur = std::move(reflBaseFaces[f]);
            uint32_t sz = REFL_BASE_SIZE;

            for (uint8_t lvl = 0; lvl < REFL_MIP_LEVELS; ++lvl) {
                size_t pixelCount = static_cast<size_t>(sz) * sz;
                auto* halfBuf = static_cast<uint16_t*>(std::malloc(pixelCount * 4 * sizeof(uint16_t)));
                if (halfBuf) {
                    for (size_t i = 0; i < pixelCount; ++i) {
                        halfBuf[i * 4 + 0] = floatToHalf(cur[i * 4 + 0]);
                        halfBuf[i * 4 + 1] = floatToHalf(cur[i * 4 + 1]);
                        halfBuf[i * 4 + 2] = floatToHalf(cur[i * 4 + 2]);
                        halfBuf[i * 4 + 3] = HALF_ONE;
                    }
                    filament::Texture::PixelBufferDescriptor pbd(
                        halfBuf,
                        pixelCount * 4 * sizeof(uint16_t),
                        filament::Texture::Format::RGBA,
                        filament::Texture::Type::HALF,
                        [](void* buf, size_t, void*) { std::free(buf); }
                    );
                    newReflTex->setImage(*ctx.engine, lvl, 0, 0, f, sz, sz, 1, std::move(pbd));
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
        }

        writeTrace("5:Apply");
        destroySkyResources(ctx);
        skyboxTex = newSkyTex;
        reflectionsTex = newReflTex;

        ctx.skybox = filament::Skybox::Builder()
                         .environment(skyboxTex)
                         .intensity(30000.0f)
                         .build(*ctx.engine);

        ctx.indirectLight = filament::IndirectLight::Builder()
                                .reflections(reflectionsTex)
                                .irradiance(3, sh)
                                .intensity(30000.0f)
                                .build(*ctx.engine);

        ctx.scene->setSkybox(ctx.skybox);
        ctx.scene->setIndirectLight(ctx.indirectLight);
        ctx.engine->flushAndWait();

        applyBrightness(ctx);
        writeTrace("OK");
        statusText = "Sky Ready";
    }

public:
    const char* name() const override { return "Skybox & 360 Camera"; }

    void onInit(EngineContext& ctx) override {
        applyBrightness(ctx);
        applyCamera(ctx);

        std::string prev = readLastTrace();
        if (!prev.empty() && prev != "OK") {
            statusText = "Prev: " + prev;
            writeTrace("OK");
        }
    }

    void onEvent(EngineContext& ctx, const SDL_Event& event) override {
        switch (event.type) {
            case SDL_EVENT_DID_ENTER_FOREGROUND:
                resumeDelayFrames = 5;
                break;

            case SDL_EVENT_FINGER_DOWN:
                if (!ctx.uiWantsTouch && !isDragging) {
                    isDragging = true;
                    activeFinger = event.tfinger.fingerID;
                }
                break;

            case SDL_EVENT_FINGER_MOTION:
                if (isDragging && event.tfinger.fingerID == activeFinger) {
                    yaw -= event.tfinger.dx * 3.2f;
                    pitch = std::clamp(pitch + event.tfinger.dy * 2.2f, -1.48f, 1.48f);
                    applyCamera(ctx);
                }
                break;

            case SDL_EVENT_FINGER_UP:
                if (isDragging && event.tfinger.fingerID == activeFinger) {
                    isDragging = false;
                }
                break;

            default:
                break;
        }
    }

    void onUpdate(EngineContext& ctx, float) override {
        if (resumeDelayFrames > 0) {
            --resumeDelayFrames;
            return;
        }

        std::vector<uint8_t> bytes;
        {
            std::lock_guard<std::mutex> lock(gSkyMutex);
            if (gHasPendingSky) {
                bytes = std::move(gPendingBytes);
                gHasPendingSky = false;
            }
        }
        if (!bytes.empty()) {
            loadSkyboxFromBytes(ctx, bytes);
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

            if (ImGui::Button("Pick Sky (HDR / JPG / PNG)", ImVec2(215, 32))) {
                launchAndroidSkyboxPicker();
            }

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
        destroySkyResources(ctx);
    }
};

REGISTER_ACTION(SkyboxAction)
