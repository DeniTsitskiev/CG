#pragma once

#include "graphics_internal.hpp"

namespace application {

bool initialize();
void shutdown();

void update(double time);
void render(const graphics::internal::FrameData& fd);

struct Vec3 {
    float x;
    float y;
    float z;
};

struct Mat4 {
    float values[16];
};

} // namespace application
