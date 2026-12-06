#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <SDL3/SDL_system.h>

#include <android/native_window.h>
#include <android/native_window_jni.h>
#include <dlfcn.h>
#include <jni.h>

#include <filagui/ImGuiHelper.h>
#include <filament/Camera.h>
#include <filament/ColorGrading.h>
#include <filament/Engine.h>
#include <filament/IndirectLight.h>
#include <filament/Renderer.h>
#include <filament/Scene.h>
#include <filament/Skybox.h>
#include <filament/SwapChain.h>
#include <filament/ToneMapper.h>
#include <filament/View.h>
#include <filament/Viewport.h>
#include <utils/EntityManager.h>
#include <utils/Path.h>

#include <algorithm>

#include "api.h"

struct AppState {
    SDL_Window* window = nullptr;
    ANativeWindow* nativeWindow = nullptr;
    filament::SwapChain* swapChain = nullptr;
    filament::Renderer* renderer = nullptr;
    filament::View* uiView = nullptr;
    filament::ColorGrading* colorGrading = nullptr;
    filagui::ImGuiHelper* imgui = nullptr;
    utils::Entity cameraEntity;

    EngineContext ctx{};
    float targetFps = 120.0f;
    Uint64 targetFrameNs = static_cast<Uint64>(1'000'000'000.0 / 120.0);

    bool actionsInitialized = false;
    bool paused = false;
    bool needSwapChainRebuild = false;
    bool clearHoverAfterFrame = false;

    // Explicit per-finger UI touch ownership (prevents stale WantCaptureMouse glitches)
    bool uiFingerActive = false;
    SDL_FingerID uiFingerId = 0;

    Uint64 lastFrameNs = 0;
    Uint64 fpsWindowStartNs = 0;
    uint32_t fpsFrameCount = 0;
    float uiScale = 2.5f;
};

// Detect highest clean display refresh tier (60 / 90 / 120 Hz) supported by the device
static float detectTargetFps(SDL_Window* window) {
    float bestHz = 0.0f;
    SDL_DisplayID displayId = SDL_GetDisplayForWindow(window);
    if (displayId != 0) {
        int count = 0;
        if (SDL_DisplayMode** modes = SDL_GetFullscreenDisplayModes(displayId, &count)) {
            for (int i = 0; i < count; ++i) {
                if (modes[i] && modes[i]->refresh_rate > bestHz) {
                    bestHz = modes[i]->refresh_rate;
                }
            }
            SDL_free(modes);
        }
        if (bestHz <= 0.0f) {
            if (const SDL_DisplayMode* cur = SDL_GetCurrentDisplayMode(displayId)) {
                bestHz = cur->refresh_rate;
            }
        }
    }

    if (bestHz >= 118.0f) return 120.0f;
    if (bestHz >= 88.0f)  return 90.0f;
    if (bestHz >= 58.0f)  return 60.0f;
    return 120.0f;
}

// Always acquire the live Android Surface after startup or Activity resume
static ANativeWindow* acquireFreshNativeWindow(SDL_Window* window) {
    if (auto* env = static_cast<JNIEnv*>(SDL_GetAndroidJNIEnv())) {
        if (auto activity = static_cast<jobject>(SDL_GetAndroidActivity())) {
            jclass cls = env->GetObjectClass(activity);
            jmethodID mid = env->GetStaticMethodID(cls, "getNativeSurface", "()Landroid/view/Surface;");
            ANativeWindow* nw = nullptr;
            if (mid) {
                jobject surface = env->CallStaticObjectMethod(cls, mid);
                if (surface) {
                    nw = ANativeWindow_fromSurface(env, surface);
                    env->DeleteLocalRef(surface);
                }
            }
            if (env->ExceptionCheck()) env->ExceptionClear();
            env->DeleteLocalRef(cls);
            env->DeleteLocalRef(activity);
            if (nw) return nw;
        }
    }

    SDL_PropertiesID props = SDL_GetWindowProperties(window);
    auto* nw = static_cast<ANativeWindow*>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, nullptr));
    if (nw) ANativeWindow_acquire(nw);
    return nw;
}

static void releaseSwapChainSafely(AppState* app) {
    if (app->swapChain && app->ctx.engine) {
        app->ctx.engine->destroy(app->swapChain);
        app->ctx.engine->flushAndWait();
        app->swapChain = nullptr;
    }
    if (app->nativeWindow) {
        ANativeWindow_release(app->nativeWindow);
        app->nativeWindow = nullptr;
    }
}

// Safe on minSdk 26; syncs Android 11+ (API 30+) display cleanly to target Hz
static void setNativeWindowFrameRate(ANativeWindow* nativeWindow, float hz) {
    if (!nativeWindow) return;
    using SetFrameRateFn = int32_t (*)(ANativeWindow*, float, int8_t);
    static auto fn = reinterpret_cast<SetFrameRateFn>(
        dlsym(RTLD_DEFAULT, "ANativeWindow_setFrameRate"));
    if (fn) {
        fn(nativeWindow, hz, 0);
    }
}

static void updateViewport(AppState* app, int w, int h) {
    if (w <= 0 || h <= 0 || !app->ctx.view || !app->uiView || !app->ctx.camera) return;
    app->ctx.width = w;
    app->ctx.height = h;

    app->ctx.view->setViewport({0, 0, static_cast<uint32_t>(w), static_cast<uint32_t>(h)});
    app->uiView->setViewport({0, 0, static_cast<uint32_t>(w), static_cast<uint32_t>(h)});

    // Natural wide FOV for both portrait (horizontal) and landscape (vertical)
    double aspect = static_cast<double>(w) / static_cast<double>(h);
    auto fovDir = (h > w) ? filament::Camera::Fov::HORIZONTAL
                          : filament::Camera::Fov::VERTICAL;
    app->ctx.camera->setProjection(52.0, aspect, 0.1, 500.0, fovDir);

    if (app->imgui) {
        int logicalW = static_cast<int>(w / app->uiScale);
        int logicalH = static_cast<int>(h / app->uiScale);
        app->imgui->setDisplaySize(logicalW, logicalH, app->uiScale, app->uiScale);
    }
}

SDL_AppResult SDL_AppInit(void** appstate, int argc, char* argv[]) {
    SDL_SetHint(SDL_HINT_TOUCH_MOUSE_EVENTS, "0");

    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
        SDL_Log("SDL_Init failed: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    auto* app = new AppState();
    *appstate = app;

    app->window = SDL_CreateWindow("My 3D Engine", 0, 0, SDL_WINDOW_FULLSCREEN | SDL_WINDOW_RESIZABLE);
    if (!app->window) {
        SDL_Log("SDL_CreateWindow failed: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    app->targetFps = detectTargetFps(app->window);
    app->targetFrameNs = static_cast<Uint64>(1'000'000'000.0 / static_cast<double>(app->targetFps));

    app->nativeWindow = acquireFreshNativeWindow(app->window);
    if (!app->nativeWindow) {
        SDL_Log("Failed to acquire ANativeWindow");
        return SDL_APP_FAILURE;
    }

    setNativeWindowFrameRate(app->nativeWindow, app->targetFps);

    app->ctx.engine = filament::Engine::create(filament::Engine::Backend::OPENGL);
    if (!app->ctx.engine) {
        SDL_Log("Filament Engine::create failed");
        return SDL_APP_FAILURE;
    }

    app->swapChain = app->ctx.engine->createSwapChain(app->nativeWindow);
    app->renderer = app->ctx.engine->createRenderer();
    app->ctx.scene = app->ctx.engine->createScene();
    app->ctx.view = app->ctx.engine->createView();
    app->uiView = app->ctx.engine->createView();

    if (!app->swapChain || !app->renderer || !app->ctx.scene || !app->ctx.view || !app->uiView) {
        SDL_Log("Failed to create core Filament objects");
        return SDL_APP_FAILURE;
    }

    filament::Renderer::DisplayInfo displayInfo{};
    displayInfo.refreshRate = app->targetFps;
    app->renderer->setDisplayInfo(displayInfo);

    filament::Renderer::FrameRateOptions frameOpts{};
    frameOpts.interval = 1;
    frameOpts.headRoomRatio = 0.0f;
    frameOpts.scaleRate = 0.125f;
    frameOpts.history = 15;
    app->renderer->setFrameRateOptions(frameOpts);

    filament::View::DynamicResolutionOptions dynRes{};
    dynRes.enabled = true;
    dynRes.minScale = {0.65f, 0.65f};
    dynRes.maxScale = {1.0f, 1.0f};
    dynRes.quality = filament::View::QualityLevel::HIGH;
    app->ctx.view->setDynamicResolutionOptions(dynRes);

    // 4x MSAA eliminates horizon & 3D geometry edge jaggedness (virtually free on mobile tile GPUs)
    filament::View::MultiSampleAntiAliasingOptions msaaOpts{};
    msaaOpts.enabled = true;
    msaaOpts.sampleCount = 4;
    app->ctx.view->setMultiSampleAntiAliasingOptions(msaaOpts);

    filament::ACESToneMapper toneMapper;
    app->colorGrading = filament::ColorGrading::Builder()
                            .toneMapper(&toneMapper)
                            .build(*app->ctx.engine);
    if (!app->colorGrading) {
        SDL_Log("Failed to build Filament ColorGrading");
        return SDL_APP_FAILURE;
    }
    app->ctx.view->setColorGrading(app->colorGrading);
    app->ctx.view->setPostProcessingEnabled(true);
    app->ctx.view->setAntiAliasing(filament::View::AntiAliasing::FXAA);
    app->ctx.view->setDithering(filament::View::Dithering::TEMPORAL);

    app->cameraEntity = utils::EntityManager::get().create();
    app->ctx.camera = app->ctx.engine->createCamera(app->cameraEntity);
    if (!app->ctx.camera) {
        SDL_Log("Failed to create Filament Camera");
        return SDL_APP_FAILURE;
    }
    app->ctx.camera->lookAt({0.0, 1.5, 4.0}, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0});

    app->ctx.view->setScene(app->ctx.scene);
    app->ctx.view->setCamera(app->ctx.camera);

    app->ctx.skybox = filament::Skybox::Builder()
                          .color({0.07f, 0.13f, 0.22f, 1.0f})
                          .build(*app->ctx.engine);
    if (!app->ctx.skybox) {
        SDL_Log("Failed to build default Filament Skybox");
        return SDL_APP_FAILURE;
    }
    app->ctx.scene->setSkybox(app->ctx.skybox);

    app->uiView->setPostProcessingEnabled(false);
    app->uiView->setShadowingEnabled(false);
    app->uiView->setBlendMode(filament::View::BlendMode::TRANSLUCENT);

    app->imgui = new filagui::ImGuiHelper(app->ctx.engine, app->uiView, utils::Path(""));
    ImGui::GetIO().IniFilename = nullptr;
    ImGui::StyleColorsDark();
    ImGui::GetStyle().WindowRounding = 8.0f;
    ImGui::GetStyle().FrameRounding = 6.0f;

    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(app->window, &w, &h);
    updateViewport(app, w, h);

    for (IAction* action : ActionRegistry::all()) {
        action->onInit(app->ctx);
    }
    app->actionsInitialized = true;

    Uint64 now = SDL_GetTicksNS();
    app->lastFrameNs = now;
    app->fpsWindowStartNs = now;
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* event) {
    auto* app = static_cast<AppState*>(appstate);
    if (!app || !app->imgui) return SDL_APP_CONTINUE;
    ImGuiIO& io = ImGui::GetIO();

    switch (event->type) {
        case SDL_EVENT_QUIT:
            return SDL_APP_SUCCESS;

        case SDL_EVENT_WILL_ENTER_BACKGROUND:
            app->paused = true;
            app->uiFingerActive = false;
            app->ctx.uiWantsTouch = false;
            releaseSwapChainSafely(app);
            break;

        case SDL_EVENT_DID_ENTER_FOREGROUND:
            app->paused = false;
            app->needSwapChainRebuild = true;
            break;

        case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
        case SDL_EVENT_WINDOW_RESIZED: {
            int w = 0, h = 0;
            SDL_GetWindowSizeInPixels(app->window, &w, &h);
            updateViewport(app, w, h);
            break;
        }

        case SDL_EVENT_FINGER_DOWN: {
            const float lx = event->tfinger.x * io.DisplaySize.x;
            const float ly = event->tfinger.y * io.DisplaySize.y;
            const bool hitUi = app->ctx.isPointOverUi(lx, ly) || io.WantCaptureMouse;
            if (hitUi && !app->uiFingerActive) {
                app->uiFingerActive = true;
                app->uiFingerId = event->tfinger.fingerID;
                app->clearHoverAfterFrame = false;
                io.AddMousePosEvent(lx, ly);
                io.AddMouseButtonEvent(0, true);
            }
            app->ctx.uiWantsTouch = (app->uiFingerActive && event->tfinger.fingerID == app->uiFingerId);
            break;
        }

        case SDL_EVENT_FINGER_MOTION: {
            if (app->uiFingerActive && event->tfinger.fingerID == app->uiFingerId) {
                io.AddMousePosEvent(event->tfinger.x * io.DisplaySize.x,
                                    event->tfinger.y * io.DisplaySize.y);
                app->ctx.uiWantsTouch = true;
            } else {
                app->ctx.uiWantsTouch = false;
            }
            break;
        }

        case SDL_EVENT_FINGER_UP:
        case SDL_EVENT_FINGER_CANCELED: {
            if (app->uiFingerActive && event->tfinger.fingerID == app->uiFingerId) {
                io.AddMousePosEvent(event->tfinger.x * io.DisplaySize.x,
                                    event->tfinger.y * io.DisplaySize.y);
                io.AddMouseButtonEvent(0, false);
                app->clearHoverAfterFrame = true;
                app->uiFingerActive = false;
                app->ctx.uiWantsTouch = true;
            } else {
                app->ctx.uiWantsTouch = false;
            }
            break;
        }

        default:
            app->ctx.uiWantsTouch = app->uiFingerActive || io.WantCaptureMouse;
            break;
    }

    for (IAction* action : ActionRegistry::all()) {
        action->onEvent(app->ctx, *event);
    }

    if (event->type == SDL_EVENT_FINGER_UP || event->type == SDL_EVENT_FINGER_CANCELED) {
        app->ctx.uiWantsTouch = app->uiFingerActive;
    }

    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void* appstate) {
    auto* app = static_cast<AppState*>(appstate);
    if (!app || app->paused) {
        SDL_Delay(16);
        return SDL_APP_CONTINUE;
    }

    // Safely rebuild SwapChain once the new Android Surface is live
    if (app->needSwapChainRebuild || !app->swapChain) {
        ANativeWindow* freshWindow = acquireFreshNativeWindow(app->window);
        if (!freshWindow) {
            SDL_Delay(16);
            return SDL_APP_CONTINUE;
        }
        releaseSwapChainSafely(app);
        app->nativeWindow = freshWindow;
        setNativeWindowFrameRate(app->nativeWindow, app->targetFps);
        app->swapChain = app->ctx.engine->createSwapChain(app->nativeWindow);
        if (!app->swapChain) {
            ANativeWindow_release(app->nativeWindow);
            app->nativeWindow = nullptr;
            SDL_Delay(16);
            return SDL_APP_CONTINUE;
        }

        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(app->window, &w, &h);
        updateViewport(app, w, h);

        app->lastFrameNs = SDL_GetTicksNS();
        app->fpsWindowStartNs = app->lastFrameNs;
        app->fpsFrameCount = 0;
        app->needSwapChainRebuild = false;
    }

    Uint64 frameStartNs = SDL_GetTicksNS();
    float dt = static_cast<float>(frameStartNs - app->lastFrameNs) / 1e9f;
    if (dt <= 0.0f || dt > 0.25f) dt = 1.0f / app->targetFps;
    app->lastFrameNs = frameStartNs;

    app->ctx.uiWantsTouch = app->uiFingerActive || ImGui::GetIO().WantCaptureMouse;
    for (IAction* action : ActionRegistry::all()) {
        action->onUpdate(app->ctx, dt);
    }

    app->imgui->render(dt, [app](filament::Engine*, filament::View*) {
        app->ctx.uiRects.clear();
        for (IAction* action : ActionRegistry::all()) {
            action->onGui(app->ctx);
        }
    });

    if (app->clearHoverAfterFrame) {
        ImGui::GetIO().AddMousePosEvent(-10000.0f, -10000.0f);
        app->clearHoverAfterFrame = false;
    }

    if (app->renderer->beginFrame(app->swapChain)) {
        app->renderer->render(app->ctx.view);
        app->renderer->render(app->uiView);
        app->renderer->endFrame();

        app->fpsFrameCount++;
        Uint64 now = SDL_GetTicksNS();
        Uint64 windowNs = now - app->fpsWindowStartNs;
        if (windowNs >= 250'000'000ULL) {
            app->ctx.fps = static_cast<float>(app->fpsFrameCount) * 1e9f / static_cast<float>(windowNs);
            app->fpsFrameCount = 0;
            app->fpsWindowStartNs = now;
        }
    } else {
        SDL_Delay(1);
    }

    Uint64 elapsedNs = SDL_GetTicksNS() - frameStartNs;
    if (elapsedNs < app->targetFrameNs) {
        SDL_DelayNS(app->targetFrameNs - elapsedNs);
    }

    return SDL_APP_CONTINUE;
}

void SDL_AppQuit(void* appstate, SDL_AppResult result) {
    auto* app = static_cast<AppState*>(appstate);
    if (!app) return;

    if (app->actionsInitialized) {
        for (IAction* action : ActionRegistry::all()) {
            action->onShutdown(app->ctx);
        }
    }

    delete app->imgui;
    app->imgui = nullptr;

    if (app->ctx.engine) {
        if (app->ctx.scene) {
            app->ctx.scene->setSkybox(nullptr);
            app->ctx.scene->setIndirectLight(nullptr);
        }
        if (app->ctx.indirectLight) app->ctx.engine->destroy(app->ctx.indirectLight);
        if (app->ctx.skybox) app->ctx.engine->destroy(app->ctx.skybox);
        if (app->colorGrading) app->ctx.engine->destroy(app->colorGrading);
        if (!app->cameraEntity.isNull()) {
            app->ctx.engine->destroyCameraComponent(app->cameraEntity);
            utils::EntityManager::get().destroy(app->cameraEntity);
        }
        if (app->uiView) app->ctx.engine->destroy(app->uiView);
        if (app->ctx.view) app->ctx.engine->destroy(app->ctx.view);
        if (app->ctx.scene) app->ctx.engine->destroy(app->ctx.scene);
        if (app->renderer) app->ctx.engine->destroy(app->renderer);
        releaseSwapChainSafely(app);
        filament::Engine::destroy(&app->ctx.engine);
    } else if (app->nativeWindow) {
        ANativeWindow_release(app->nativeWindow);
        app->nativeWindow = nullptr;
    }

    if (app->window) SDL_DestroyWindow(app->window);
    delete app;
    SDL_Quit();
}
