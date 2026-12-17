#version 450

layout(location = 0) in vec3 in_position;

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
    gl_Position = scene.light_view_projection * model_data.model *
                  vec4(in_position, 1.0);
}
