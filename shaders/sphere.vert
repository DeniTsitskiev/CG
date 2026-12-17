#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_texcoord;

layout(location = 0) out vec2 fragment_texcoord;
layout(location = 1) out vec3 fragment_normal;
layout(location = 2) out vec3 fragment_position;
layout(location = 3) out vec4 fragment_light_position;

layout(set = 0, binding = 0) uniform Scene {
    mat4 view_projection;
    mat4 light_view_projection;
    vec4 camera_position;
    vec4 ambient_color_strength;
    vec4 directional_direction;
    vec4 directional_color_intensity;
    uvec4 light_counts;
} scene;

layout(set = 0, binding = 3) uniform Model {
    mat4 model;
    vec4 specular_color_shininess;
    vec4 emissive_color;
    vec4 draw_parameters;
} model_data;

void main() {
    vec4 world_position = model_data.model * vec4(in_position, 1.0);
    gl_Position = scene.view_projection * world_position;
    fragment_light_position = scene.light_view_projection * world_position;
    fragment_texcoord = in_texcoord;
    fragment_normal = mat3(model_data.model) * in_normal;
    fragment_position = world_position.xyz;
}
