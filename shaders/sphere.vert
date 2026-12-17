#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;
// LAB 2: нормали процедурной сферы нужны для освещения во fragment shader.
layout(location = 2) in vec3 in_normal;

layout(location = 0) out vec3 fragment_color;
layout(location = 1) out vec3 fragment_normal;
layout(location = 2) out vec3 fragment_position;

layout(set = 0, binding = 0) uniform Scene {
    mat4 view_projection;
    vec4 camera_position;
    vec4 ambient_color_strength;
    vec4 directional_direction;
    vec4 directional_color_intensity;
    uvec4 light_counts;
} scene;

layout(set = 1, binding = 0) uniform Model {
    mat4 model;
    vec4 albedo;
    vec4 specular_color_shininess;
} material;

// LAB 2: push constants позволяют рисовать маркеры без изменения model buffer.
layout(push_constant) uniform Draw {
    mat4 model;
    vec4 emissive_color;
    uint emissive;
} draw_data;

void main() {
    // LAB 2 / DEFENSE-01: передаём процедурную нормаль в координаты мира.
    mat4 model_matrix = draw_data.emissive != 0u
                            ? draw_data.model
                            : material.model;
    vec4 world_position = model_matrix * vec4(in_position, 1.0);
    gl_Position = scene.view_projection * world_position;
    fragment_color = in_color;
    fragment_normal = mat3(model_matrix) * in_normal;
    fragment_position = world_position.xyz;
}
