#pragma once

#include <SDL3/SDL.h>
#include <filament/Camera.h>
#include <filament/Engine.h>
#include <filament/IndirectLight.h>
#include <filament/Scene.h>
#include <filament/Skybox.h>
#include <filament/View.h>
#include <imgui.h>
#include <functional>
#include <vector>

struct UiRect {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
};

struct EngineContext {
    filament::Engine* engine = nullptr;
    filament::Scene* scene = nullptr;
    filament::View* view = nullptr;
    filament::Camera* camera = nullptr;
    filament::Skybox* skybox = nullptr;
    filament::IndirectLight* indirectLight = nullptr;
    int width = 0;
    int height = 0;
    float fps = 0.0f;
    bool uiWantsTouch = false;
    int activeTopPanel = 0; // 0 = closed, 1 = Sky, 2 = Ground, 3 = Sun...
    std::vector<UiRect> uiRects;

    // Registered by GroundAction so camera, player & future vehicles stay cleanly on terrain
    std::function<float(float, float)> sampleGroundHeight;

    void recordGuiWindow() {
        ImVec2 pos = ImGui::GetWindowPos();
        ImVec2 size = ImGui::GetWindowSize();
        uiRects.push_back({pos.x, pos.y, size.x, size.y});
    }

    bool isPointOverUi(float x, float y) const {
        for (const auto& r : uiRects) {
            if (x >= r.x && x <= (r.x + r.w) && y >= r.y && y <= (r.y + r.h)) {
                return true;
            }
        }
        return false;
    }
};

struct IAction {
    virtual ~IAction() = default;
    virtual const char* name() const = 0;
    virtual void onInit(EngineContext& ctx) {}
    virtual void onEvent(EngineContext& ctx, const SDL_Event& event) {}
    virtual void onUpdate(EngineContext& ctx, float dt) {}
    virtual void onGui(EngineContext& ctx) {}
    virtual void onShutdown(EngineContext& ctx) {}
};

class ActionRegistry {
public:
    static std::vector<IAction*>& all() {
        static std::vector<IAction*> actions;
        return actions;
    }

    static void add(IAction* action) {
        all().push_back(action);
    }
};

#define REGISTER_ACTION(ClassName)                          \
    namespace {                                             \
        struct ClassName##AutoReg {                         \
            ClassName##AutoReg() {                          \
                static ClassName instance;                  \
                ActionRegistry::add(&instance);             \
            }                                               \
        };                                                  \
        static ClassName##AutoReg g_##ClassName##AutoReg;   \
    }
