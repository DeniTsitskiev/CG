#version 450

layout(location = 0) in vec2 fragment_texcoord;
layout(location = 1) in vec3 fragment_normal;
layout(location = 2) in vec3 fragment_position;
layout(location = 3) in vec4 fragment_light_position;
layout(location = 0) out vec4 out_color;

struct PointLight {
    vec4 position;
    vec4 color_intensity;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color_intensity;
    vec4 cone_angles;
};

layout(set = 0, binding = 0) uniform Scene {
    mat4 view_projection;
    mat4 light_view_projection;
    vec4 camera_position;
    vec4 ambient_color_strength;
    vec4 directional_direction;
    vec4 directional_color_intensity;
    uvec4 light_counts;
} scene;

layout(std430, set = 0, binding = 1) readonly buffer PointLightBuffer {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLightBuffer {
    SpotLight spot_lights[];
};

layout(set = 0, binding = 3) uniform Model {
    mat4 model;
    vec4 specular_color_shininess;
    vec4 emissive_color;
    vec4 draw_parameters;
} model_data;

layout(set = 0, binding = 4) uniform sampler2D albedo_texture;
layout(set = 0, binding = 5) uniform sampler2DShadow shadow_map; //lab4

float directional_visibility() { //lab4
    vec3 light_position = fragment_light_position.xyz /
                         fragment_light_position.w;
    vec3 shadow_coordinates = vec3(light_position.xy * 0.5 + 0.5,
                                   light_position.z);
    if (shadow_coordinates.x < 0.0 || shadow_coordinates.x > 1.0 ||
        shadow_coordinates.y < 0.0 || shadow_coordinates.y > 1.0 ||
        shadow_coordinates.z < 0.0 || shadow_coordinates.z > 1.0) {
        return 1.0;
    }
    return texture(shadow_map,
                   vec3(shadow_coordinates.xy, shadow_coordinates.z - 0.0005));
}

vec3 blinn_phong(vec3 normal, vec3 view_direction, vec3 light_direction,
                 vec3 light_color, vec3 albedo, vec3 specular_color,
                 float shininess, float attenuation) {
    float diffuse = max(dot(normal, light_direction), 0.0);
    float specular = 0.0;
    if (diffuse > 0.0) {
        vec3 halfway_sum = light_direction + view_direction;
        float halfway_length = length(halfway_sum);
        if (halfway_length > 0.0001) {
            vec3 halfway_direction = halfway_sum / halfway_length;
            specular = pow(max(dot(normal, halfway_direction), 0.0), shininess);
        }
    }
    return light_color * attenuation *
           (albedo * diffuse + specular_color * specular);
}

void main() {
    if (model_data.draw_parameters.x > 0.5) {
        out_color = vec4(model_data.emissive_color.rgb, 1.0);
        return;
    }

    vec3 normal = normalize(fragment_normal);
    vec3 view_direction = normalize(scene.camera_position.xyz -
                                    fragment_position);
    vec3 albedo = model_data.draw_parameters.y > 0.5
                      ? texture(albedo_texture, fragment_texcoord).rgb
                      : vec3(0.35, 0.38, 0.42);
    vec3 specular_color = model_data.specular_color_shininess.rgb;
    float shininess = max(model_data.specular_color_shininess.w, 1.0);
    vec3 result = albedo * scene.ambient_color_strength.rgb *
                  scene.ambient_color_strength.w;

    vec3 directional_light = normalize(-scene.directional_direction.xyz);
    result += blinn_phong(normal, view_direction, directional_light,
                          scene.directional_color_intensity.rgb,
                          albedo, specular_color, shininess,
                          scene.directional_color_intensity.w *
                              directional_visibility());

    for (uint i = 0u; i < scene.light_counts.x; ++i) {
        PointLight light = point_lights[i];
        vec3 to_light = light.position.xyz - fragment_position;
        float distance_squared = max(dot(to_light, to_light), 0.01);
        vec3 light_direction = to_light * inversesqrt(distance_squared);
        float attenuation = light.color_intensity.w / distance_squared;
        result += blinn_phong(normal, view_direction, light_direction,
                              light.color_intensity.rgb, albedo,
                              specular_color, shininess, attenuation);
    }

    for (uint i = 0u; i < scene.light_counts.y; ++i) {
        SpotLight light = spot_lights[i];
        vec3 to_light = light.position.xyz - fragment_position;
        float distance_squared = max(dot(to_light, to_light), 0.01);
        vec3 light_direction = to_light * inversesqrt(distance_squared);
        vec3 from_light = -light_direction;
        float cone_cosine = dot(from_light, normalize(light.direction.xyz));
        float cone_factor = smoothstep(light.cone_angles.x,
                                       light.cone_angles.y, cone_cosine);
        float attenuation = light.color_intensity.w * cone_factor /
                            distance_squared;
        result += blinn_phong(normal, view_direction, light_direction,
                              light.color_intensity.rgb, albedo,
                              specular_color, shininess, attenuation);
    }

    out_color = vec4(result, 1.0);
}
