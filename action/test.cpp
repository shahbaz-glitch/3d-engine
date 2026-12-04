#include "api.h"

class TestPanelAction : public IAction {
    float bgColor[3] = {0.07f, 0.13f, 0.22f};

public:
    const char* name() const override { return "Step 1 Production Base"; }

    void onGui(EngineContext& ctx) override {
        ImGui::SetNextWindowPos(ImVec2(20, 40), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(340, 185), ImGuiCond_FirstUseEver);

        ImGui::Begin("3D Engine - Step 1");
        ImGui::Text("SDL3 + Filament + ImGui Ready");
        ImGui::Text("Resolution: %dx%d | FPS: %.1f", ctx.width, ctx.height, ctx.fps);
        ImGui::Text("ACES | FXAA | DynRes | 120Hz");
        ImGui::Separator();

        if (ImGui::ColorEdit3("Test Sky", bgColor)) {
            if (ctx.skybox) {
                ctx.skybox->setColor({bgColor[0], bgColor[1], bgColor[2], 1.0f});
            }
        }
        ImGui::End();
    }
};

REGISTER_ACTION(TestPanelAction)
