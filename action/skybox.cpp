#include "api.h"

#include <SDL3/SDL_system.h>
#include <filament-iblprefilter/IBLPrefilterContext.h>
#include <filament/Texture.h>
#include <jni.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace {
    constexpr int MAX_SKY_W = 2048;
    constexpr int MAX_SKY_H = 1024;
    constexpr float MAX_HDR_VAL = 50000.0f;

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

// Convert non-negative finite float -> IEEE-754 half float (native GLES 3.0+ RGBA16F)
static uint16_t floatToHalf(float value) {
    if (!std::isfinite(value) || value <= 0.0f) return 0;
    if (value > MAX_HDR_VAL) value = MAX_HDR_VAL;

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

// Cap to 2048x1024 and pack as native RGBA16F (half the RAM, 100% GLES 3.2 filterable)
static uint16_t* buildSafe2KHalfPixels(float* src, int& w, int& h) {
    int dstW = w;
    int dstH = h;
    while (dstW > MAX_SKY_W || dstH > MAX_SKY_H) {
        dstW = std::max(1, dstW / 2);
        dstH = std::max(1, dstH / 2);
    }

    size_t count = static_cast<size_t>(dstW) * static_cast<size_t>(dstH) * 4;
    auto* dst = static_cast<uint16_t*>(std::malloc(count * sizeof(uint16_t)));
    if (!dst) {
        stbi_image_free(src);
        return nullptr;
    }

    constexpr uint16_t HALF_ONE = 0x3C00u;
    float sxScale = static_cast<float>(w) / static_cast<float>(dstW);
    float syScale = static_cast<float>(h) / static_cast<float>(dstH);

    for (int y = 0; y < dstH; ++y) {
        int sy = std::min(h - 1, static_cast<int>(y * syScale));
        for (int x = 0; x < dstW; ++x) {
            int sx = std::min(w - 1, static_cast<int>(x * sxScale));
            size_t sIdx = (static_cast<size_t>(sy) * w + sx) * 4;
            size_t dIdx = (static_cast<size_t>(y) * dstW + x) * 4;
            dst[dIdx + 0] = floatToHalf(src[sIdx + 0]);
            dst[dIdx + 1] = floatToHalf(src[sIdx + 1]);
            dst[dIdx + 2] = floatToHalf(src[sIdx + 2]);
            dst[dIdx + 3] = HALF_ONE;
        }
    }

    stbi_image_free(src);
    w = dstW;
    h = dstH;
    return dst;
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
        float totalYaw = yaw + rotateDeg * (3.14159265f / 180.0f);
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

        writeTrace("2:Half");
        uint16_t* pixels = buildSafe2KHalfPixels(rawPixels, w, h);
        if (!pixels) {
            writeTrace("OK");
            statusText = "Memory Error";
            return;
        }

        writeTrace("3:Upload");
        filament::Texture* equirect = filament::Texture::Builder()
            .width(static_cast<uint32_t>(w))
            .height(static_cast<uint32_t>(h))
            .levels(1)
            .format(filament::Texture::InternalFormat::RGBA16F)
            .sampler(filament::Texture::Sampler::SAMPLER_2D)
            .build(*ctx.engine);

        filament::Texture::PixelBufferDescriptor pbd(
            pixels,
            static_cast<size_t>(w) * static_cast<size_t>(h) * 4 * sizeof(uint16_t),
            filament::Texture::Format::RGBA,
            filament::Texture::Type::HALF,
            [](void* buf, size_t, void*) { std::free(buf); }
        );
        equirect->setImage(*ctx.engine, 0, std::move(pbd));
        ctx.engine->flushAndWait();

        filament::Texture* newSkyTex = nullptr;
        filament::Texture* newReflTex = nullptr;
        {
            writeTrace("4:Cube");
            IBLPrefilterContext prefilter(*ctx.engine);
            IBLPrefilterContext::EquirectangularToCubemap eqToCube(prefilter);
            newSkyTex = eqToCube(equirect);
            ctx.engine->flushAndWait();

            writeTrace("5:Spec");
            IBLPrefilterContext::SpecularFilter specFilter(prefilter);
            newReflTex = specFilter(newSkyTex);
            ctx.engine->flushAndWait();
        }
        ctx.engine->destroy(equirect);
        ctx.engine->flushAndWait();

        if (!newSkyTex || !newReflTex) {
            if (newSkyTex) ctx.engine->destroy(newSkyTex);
            if (newReflTex) ctx.engine->destroy(newReflTex);
            writeTrace("OK");
            statusText = "Prefilter Failed";
            return;
        }

        writeTrace("6:Apply");
        destroySkyResources(ctx);
        skyboxTex = newSkyTex;
        reflectionsTex = newReflTex;

        ctx.skybox = filament::Skybox::Builder()
                         .environment(skyboxTex)
                         .intensity(30000.0f)
                         .build(*ctx.engine);

        ctx.indirectLight = filament::IndirectLight::Builder()
                                .reflections(reflectionsTex)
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

            if (ImGui::Button("Pick Sky (Max 2K)", ImVec2(205, 32))) {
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
