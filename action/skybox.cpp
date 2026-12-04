#include "api.h"

#include <SDL3/SDL_system.h>
#include <filament-iblprefilter/IBLPrefilterContext.h>
#include <filament/Texture.h>
#include <jni.h>
#include <math/mat3.h>
#include <math/vec3.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <vector>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace {
    std::mutex gSkyMutex;
    std::vector<uint8_t> gPendingBytes;
    bool gHasPendingSky = false;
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
        env->CallVoidMethod(activity, mid);
    }
    env->DeleteLocalRef(cls);
    env->DeleteLocalRef(activity);
}

class SkyboxAction : public IAction {
    filament::Texture* skyboxTex = nullptr;
    filament::Texture* reflectionsTex = nullptr;

    bool panelOpen = false;
    bool isDragging = false;
    SDL_FingerID activeFinger = 0;

    float yaw = 0.0f;
    float pitch = 0.0f;
    float rotateDeg = 0.0f;
    float brightness = 1.0f;
    const char* statusText = "Default Sky";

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

    void resetToDefaultSky(EngineContext& ctx) {
        if (!ctx.engine || !ctx.scene) return;

        ctx.scene->setSkybox(nullptr);
        ctx.scene->setIndirectLight(nullptr);

        if (ctx.skybox) { ctx.engine->destroy(ctx.skybox); ctx.skybox = nullptr; }
        if (ctx.indirectLight) { ctx.engine->destroy(ctx.indirectLight); ctx.indirectLight = nullptr; }
        if (skyboxTex) { ctx.engine->destroy(skyboxTex); skyboxTex = nullptr; }
        if (reflectionsTex) { ctx.engine->destroy(reflectionsTex); reflectionsTex = nullptr; }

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

        int w = 0, h = 0, comp = 0;
        float* pixels = stbi_loadf_from_memory(
            bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 4);

        if (!pixels || w <= 0 || h <= 0) {
            statusText = "Load Failed (Try JPG/PNG/HDR)";
            return;
        }

        // Upload equirectangular image to GPU
        filament::Texture* equirect = filament::Texture::Builder()
            .width(static_cast<uint32_t>(w))
            .height(static_cast<uint32_t>(h))
            .levels(1)
            .format(filament::Texture::InternalFormat::RGBA16F)
            .sampler(filament::Texture::Sampler::SAMPLER_2D)
            .build(*ctx.engine);

        filament::Texture::PixelBufferDescriptor pbd(
            pixels,
            static_cast<size_t>(w) * static_cast<size_t>(h) * 4 * sizeof(float),
            filament::Texture::Format::RGBA,
            filament::Texture::Type::FLOAT,
            [](void* buf, size_t, void*) { stbi_image_free(buf); }
        );
        equirect->setImage(*ctx.engine, 0, std::move(pbd));

        // Convert equirectangular -> Cubemap Skybox + IBL Reflections on GPU
        IBLPrefilterContext prefilter(*ctx.engine);
        IBLPrefilterContext::EquirectangularToCubemap eqToCube(prefilter);
        IBLPrefilterContext::SpecularFilter specFilter(prefilter);

        filament::Texture* newSkyTex = eqToCube(equirect);
        filament::Texture* newReflTex = specFilter(newSkyTex);
        ctx.engine->destroy(equirect);

        // Safely replace old skybox & indirect light
        ctx.scene->setSkybox(nullptr);
        ctx.scene->setIndirectLight(nullptr);
        if (ctx.skybox) ctx.engine->destroy(ctx.skybox);
        if (ctx.indirectLight) ctx.engine->destroy(ctx.indirectLight);
        if (skyboxTex) ctx.engine->destroy(skyboxTex);
        if (reflectionsTex) ctx.engine->destroy(reflectionsTex);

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

        applyBrightness(ctx);
        statusText = "Custom Sky Loaded";
    }

public:
    const char* name() const override { return "Skybox & 360 Camera"; }

    void onInit(EngineContext& ctx) override {
        applyBrightness(ctx);
        applyCamera(ctx);
    }

    void onEvent(EngineContext& ctx, const SDL_Event& event) override {
        switch (event.type) {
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

        // Compact top-left pill button + FPS badge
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

        // Compact expandable mini-panel
        if (panelOpen) {
            ImGui::SetNextWindowPos(ImVec2(14, 62), ImGuiCond_Always);
            ImGui::SetNextWindowBgAlpha(0.82f);
            ImGui::Begin("##SkyMenu", nullptr, pillFlags);

            if (ImGui::Button("Pick Sky (Gallery / HDR)", ImVec2(215, 32))) {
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

            if (ImGui::Button("Reset Default", ImVec2(110, 26))) {
                resetToDefaultSky(ctx);
            }
            ImGui::SameLine();
            ImGui::TextDisabled("%s", statusText);

            ImGui::End();
        }

        ImGui::PopStyleVar(2);
    }

    void onShutdown(EngineContext& ctx) override {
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
};

REGISTER_ACTION(SkyboxAction)
