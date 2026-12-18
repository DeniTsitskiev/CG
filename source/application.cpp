#include "application.hpp"

#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <cstddef>
#include <string>
#include <vector>

#include <imgui.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace {

struct Vec3 {
    float x;
    float y;
    float z;
};

struct Vec2 {
    float x;
    float y;
};

struct Vec4 {
    float x;
    float y;
    float z;
    float w;
};

struct Mat4 {
    float values[16];
};

struct Vertex {
    Vec3 position;
    Vec3 normal;
    Vec2 texcoord;
};

struct alignas(16) GpuVec4 {
    float x;
    float y;
    float z;
    float w;
};

struct SceneUniforms {
    Mat4 view_projection;
    Mat4 light_view_projection;
    GpuVec4 camera_position;
    GpuVec4 ambient_color_strength;
    GpuVec4 directional_direction;
    GpuVec4 directional_color_intensity;
    uint32_t light_counts[4];
};

struct ModelUniforms {
    Mat4 model;
    GpuVec4 specular_color_shininess;
    GpuVec4 emissive_color;
    GpuVec4 draw_parameters;
};

struct PointLight {
    Vec3 position;
    Vec3 color;
    float intensity;
};

struct SpotLight {
    Vec3 position;
    Vec3 direction;
    Vec3 color;
    float intensity;
    float inner_angle_degrees;
    float outer_angle_degrees;
};

struct GpuPointLight {
    GpuVec4 position;
    GpuVec4 color_intensity;
};

struct GpuSpotLight {
    GpuVec4 position;
    GpuVec4 direction;
    GpuVec4 color_intensity;
    GpuVec4 cone_angles;
};

Vec3 camera_position = {0.0f, 0.0f, 3.0f};
float camera_yaw = -std::numbers::pi_v<float> / 2.0f;
float camera_pitch = 0.0f;
float camera_fov_degrees = 60.0f;
float sphere_rotation = 0.0f;
Vec3 directional_direction = {-0.5f, -1.0f, -0.5f};
Vec3 directional_color = {1.0f, 0.95f, 0.85f};
float directional_intensity = 0.8f;
Vec3 ambient_color = {1.0f, 1.0f, 1.0f};
float ambient_strength = 0.18f;
Vec3 material_specular_color = {1.0f, 1.0f, 1.0f};
float material_shininess = 32.0f;
float shadow_orthographic_extent = 5.0f;
float shadow_depth_bias = 1.0f;
bool show_light_visualizations = true;

std::vector<PointLight> point_lights = {
    {{2.0f, 1.5f, 1.0f}, {0.25f, 0.55f, 1.0f}, 8.0f},
};
std::vector<SpotLight> spot_lights = {
    {{-2.0f, 2.0f, 1.5f}, {0.5f, -0.6f, -0.6f}, {1.0f, 0.35f, 0.15f},
     12.0f, 18.0f, 28.0f},
};

struct SphereMesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

SphereMesh sphere_mesh;
SphereMesh floor_mesh;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_buffer_allocation = VK_NULL_HANDLE;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_buffer_allocation = VK_NULL_HANDLE;

VkCommandPool transfer_command_pool = VK_NULL_HANDLE;
VkCommandBuffer transfer_command_buffer = VK_NULL_HANDLE;

VkPipeline graphics_pipeline = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout scene_descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;

VkBuffer scene_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation scene_uniform_buffer_allocation = VK_NULL_HANDLE;
VkBuffer model_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation model_uniform_buffer_allocation = VK_NULL_HANDLE;
VkDeviceSize model_uniform_buffer_capacity = 0;
VkDeviceSize model_uniform_stride = 0;
VkBuffer point_lights_buffer = VK_NULL_HANDLE;
VmaAllocation point_lights_buffer_allocation = VK_NULL_HANDLE;
VkDeviceSize point_lights_buffer_capacity = 0;
VkBuffer spot_lights_buffer = VK_NULL_HANDLE;
VmaAllocation spot_lights_buffer_allocation = VK_NULL_HANDLE;
VkDeviceSize spot_lights_buffer_capacity = 0;
SceneUniforms current_scene = {};
std::vector<ModelUniforms> draw_models;

VkImage texture_image = VK_NULL_HANDLE;
VmaAllocation texture_image_allocation = VK_NULL_HANDLE;
VkImageView texture_image_view = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;
VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_image_allocation = VK_NULL_HANDLE;
VkImageView shadow_image_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;
VkFormat shadow_image_format = VK_FORMAT_UNDEFINED;
VkImageLayout shadow_image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
constexpr uint32_t shadow_map_resolution = 2048;

VkBuffer floor_vertex_buffer = VK_NULL_HANDLE;
VmaAllocation floor_vertex_buffer_allocation = VK_NULL_HANDLE;
VkBuffer floor_index_buffer = VK_NULL_HANDLE;
VmaAllocation floor_index_buffer_allocation = VK_NULL_HANDLE;

constexpr size_t sphere_model_index = 0;
constexpr size_t floor_model_index = 1;

// LAB 2: векторные операции и модели сегментов используются камерой,
// расчётом направлений света и визуализацией прожекторов.
Vec3 operator*(Vec3 vector, float scalar) {
    return {
        vector.x * scalar,
        vector.y * scalar,
        vector.z * scalar,
    };
}

Vec3 operator+(Vec3 left, Vec3 right) {
    return {left.x + right.x, left.y + right.y, left.z + right.z};
}

Vec3 operator-(Vec3 left, Vec3 right) {
    return {left.x - right.x, left.y - right.y, left.z - right.z};
}

float dot(Vec3 left, Vec3 right) {
    return left.x * right.x + left.y * right.y + left.z * right.z;
}

Vec3 cross(Vec3 left, Vec3 right) {
    return {
        left.y * right.z - left.z * right.y,
        left.z * right.x - left.x * right.z,
        left.x * right.y - left.y * right.x,
    };
}

GpuVec4 gpuVec4(Vec3 vector, float w = 0.0f) {
    return {vector.x, vector.y, vector.z, w};
}

Vec3 normalize(Vec3 vector) {
    const float length = std::sqrt(vector.x * vector.x + vector.y * vector.y + vector.z * vector.z);
    return length > 0.0f ? vector * (1.0f / length) : Vec3{0.0f, 0.0f, 0.0f};
}

Vec3 normalizeOr(Vec3 vector, Vec3 fallback) {
    const float length = std::sqrt(dot(vector, vector));
    return length > 0.000001f ? vector * (1.0f / length) : fallback;
}

static_assert(sizeof(SceneUniforms) == 208);
static_assert(sizeof(ModelUniforms) == 112);
static_assert(sizeof(GpuPointLight) == 32);
static_assert(sizeof(GpuSpotLight) == 64);

Mat4 scaledSphere(Vec3 position, float radius) {
    Mat4 matrix = {};
    matrix.values[0] = radius;
    matrix.values[5] = radius;
    matrix.values[10] = radius;
    matrix.values[15] = 1.0f;
    matrix.values[12] = position.x;
    matrix.values[13] = position.y;
    matrix.values[14] = position.z;
    return matrix;
}

Mat4 sphereRod(Vec3 start, Vec3 end, float radius) {
    const Vec3 delta = end - start;
    const float length = std::sqrt(dot(delta, delta));
    const Vec3 direction = normalize(delta);
    const Vec3 reference = std::abs(direction.y) < 0.9f
                               ? Vec3{0.0f, 1.0f, 0.0f}
                               : Vec3{1.0f, 0.0f, 0.0f};
    const Vec3 right = normalize(cross(direction, reference));
    const Vec3 forward = normalize(cross(right, direction));
    const Vec3 center = (start + end) * 0.5f;

    return {
        right.x * radius, right.y * radius, right.z * radius, 0.0f,
        direction.x * length * 0.5f, direction.y * length * 0.5f,
        direction.z * length * 0.5f, 0.0f,
        forward.x * radius, forward.y * radius, forward.z * radius, 0.0f,
        center.x, center.y, center.z, 1.0f,
    };
}

Mat4 identity() {
    return {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
}

Mat4 multiply(Mat4 left, Mat4 right) {
    Mat4 result = {};

    for (int column = 0; column < 4; ++column) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int i = 0; i < 4; ++i) {
                sum += left.values[i * 4 + row] * right.values[column * 4 + i];
            }
            result.values[column * 4 + row] = sum;
        }
    }

    return result;
}

Mat4 translation(float x, float y, float z) {
    Mat4 matrix = identity();
    matrix.values[12] = x;
    matrix.values[13] = y;
    matrix.values[14] = z;
    return matrix;
}

Mat4 rotationX(float angle) {
    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);
    return {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, cosine, sine, 0.0f,
        0.0f, -sine, cosine, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
}

Mat4 rotationY(float angle) {
    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);
    return {
        cosine, 0.0f, -sine, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        sine, 0.0f, cosine, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
}

Mat4 perspective(float vertical_fov, float aspect, float near_plane,
                 float far_plane) {
    const float focal_length = 1.0f / std::tan(vertical_fov * 0.5f);
    Mat4 matrix = {};
    matrix.values[0] = focal_length / aspect;
    matrix.values[5] = focal_length;
    matrix.values[10] = far_plane / (near_plane - far_plane);
    matrix.values[11] = -1.0f;
    matrix.values[14] = (near_plane * far_plane) / (near_plane - far_plane);
    return matrix;
}

Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
    const Vec3 forward = normalizeOr(target - eye, {0.0f, 0.0f, -1.0f});
    const Vec3 side = normalizeOr(cross(forward, up), {1.0f, 0.0f, 0.0f});
    const Vec3 corrected_up = cross(side, forward);
    return {
        side.x, corrected_up.x, -forward.x, 0.0f,
        side.y, corrected_up.y, -forward.y, 0.0f,
        side.z, corrected_up.z, -forward.z, 0.0f,
        -dot(side, eye), -dot(corrected_up, eye), dot(forward, eye), 1.0f,
    };
}

Mat4 orthographic(float extent, float near_plane, float far_plane) {
    Mat4 matrix = {};
    matrix.values[0] = 1.0f / extent;
    matrix.values[5] = 1.0f / extent;
    matrix.values[10] = 1.0f / (near_plane - far_plane);
    matrix.values[14] = near_plane / (near_plane - far_plane);
    matrix.values[15] = 1.0f;
    return matrix;
}

SphereMesh generateSphere(float radius, uint32_t segments, uint32_t rings) {
    SphereMesh mesh;
    const uint32_t row_length = segments + 1;
    mesh.vertices.reserve((rings + 1) * row_length);
    mesh.indices.reserve(rings * segments * 6);

    for (uint32_t ring = 0; ring <= rings; ++ring) {
        const float phi = std::numbers::pi_v<float> *
                          static_cast<float>(ring) / static_cast<float>(rings);
        const float sin_phi = std::sin(phi);
        const float cos_phi = std::cos(phi);

        for (uint32_t segment = 0; segment <= segments; ++segment) {
            const float theta = 2.0f * std::numbers::pi_v<float> *
                                static_cast<float>(segment) /
                                static_cast<float>(segments);

            const Vec3 position = {
                radius * sin_phi * std::cos(theta),
                radius * cos_phi,
                radius * sin_phi * std::sin(theta),
            };

            mesh.vertices.push_back({
                .position = position,
                .normal = normalize(position),
                .texcoord = {
                    static_cast<float>(segment) / static_cast<float>(segments),
                    static_cast<float>(ring) / static_cast<float>(rings),
                },
            });
        }
    }

    for (uint32_t ring = 0; ring < rings; ++ring) {
        for (uint32_t segment = 0; segment < segments; ++segment) {
            const uint32_t current = ring * row_length + segment;
            const uint32_t current_next = current + 1;
            const uint32_t next = (ring + 1) * row_length + segment;
            const uint32_t next_next = next + 1;

            mesh.indices.insert(mesh.indices.end(), {
                current, next, current_next,
                current_next, next, next_next,
            });
        }
    }

    return mesh;
}

SphereMesh generateFloor(float half_extent, float height) {
    SphereMesh mesh;
    mesh.vertices = {
        {{-half_extent, height, -half_extent}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f}},
        {{ half_extent, height, -half_extent}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f}},
        {{ half_extent, height,  half_extent}, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f}},
        {{-half_extent, height,  half_extent}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f}},
    };
    mesh.indices = {0, 1, 2, 0, 2, 3};
    return mesh;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                  VmaMemoryUsage memory_usage, VkBuffer& buffer,
                  VmaAllocation& allocation,
                  VmaAllocationCreateFlags allocation_flags = 0) {
    const VkBufferCreateInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };

    const VmaAllocationCreateInfo allocation_info = {
        .flags = allocation_flags,
        .usage = memory_usage,
    };

    if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info,
                        &allocation_info, &buffer, &allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create Vulkan buffer\n";
        return false;
    }

    return true;
}

bool createTransferResources() {
    const VkCommandPoolCreateInfo command_pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = graphics::internal::context.graphics_queue_index,
    };

    if (vkCreateCommandPool(graphics::internal::context.device, &command_pool_info,
                            nullptr, &transfer_command_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create command pool for buffer transfers\n";
        return false;
    }

    const VkCommandBufferAllocateInfo command_buffer_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = transfer_command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };

    if (vkAllocateCommandBuffers(graphics::internal::context.device,
                                 &command_buffer_info,
                                 &transfer_command_buffer) != VK_SUCCESS) {
        std::cerr << "Failed to allocate command buffer for buffer transfers\n";
        return false;
    }

    return true;
}

bool copyBuffer(VkBuffer source, VkBuffer destination, VkDeviceSize size) {
    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };

    if (vkBeginCommandBuffer(transfer_command_buffer, &begin_info) != VK_SUCCESS) {
        std::cerr << "Failed to begin buffer transfer command buffer\n";
        return false;
    }

    const VkBufferCopy copy_region = {
        .size = size,
    };
    vkCmdCopyBuffer(transfer_command_buffer, source, destination, 1, &copy_region);

    if (vkEndCommandBuffer(transfer_command_buffer) != VK_SUCCESS) {
        std::cerr << "Failed to finish buffer transfer command buffer\n";
        return false;
    }

    const VkSubmitInfo submit_info = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &transfer_command_buffer,
    };

    if (vkQueueSubmit(graphics::internal::context.graphics_queue, 1,
                       &submit_info, VK_NULL_HANDLE) != VK_SUCCESS) {
        std::cerr << "Failed to submit buffer transfer command buffer\n";
        return false;
    }

    if (vkQueueWaitIdle(graphics::internal::context.graphics_queue) != VK_SUCCESS) {
        std::cerr << "Failed to wait for buffer transfer completion\n";
        return false;
    }

    return true;
}

bool uploadBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                  VkBuffer& destination, VmaAllocation& destination_allocation) {
    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VmaAllocation staging_allocation = VK_NULL_HANDLE;

    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VMA_MEMORY_USAGE_AUTO, staging_buffer,
                      staging_allocation,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)) {
        return false;
    }

    void* mapped_data = nullptr;
    if (vmaMapMemory(graphics::internal::context.allocator,
                     staging_allocation, &mapped_data) != VK_SUCCESS) {
        std::cerr << "Failed to map staging buffer memory\n";
        vmaDestroyBuffer(graphics::internal::context.allocator,
                         staging_buffer, staging_allocation);
        return false;
    }

    std::memcpy(mapped_data, data, static_cast<size_t>(size));
    vmaUnmapMemory(graphics::internal::context.allocator, staging_allocation);

    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | usage,
                      VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                      destination, destination_allocation)) {
        vmaDestroyBuffer(graphics::internal::context.allocator,
                         staging_buffer, staging_allocation);
        return false;
    }

    const bool copied = copyBuffer(staging_buffer, destination, size);
    vmaDestroyBuffer(graphics::internal::context.allocator,
                     staging_buffer, staging_allocation);

    if (!copied) {
        vmaDestroyBuffer(graphics::internal::context.allocator,
                         destination, destination_allocation);
        destination = VK_NULL_HANDLE;
        destination_allocation = VK_NULL_HANDLE;
        return false;
    }

    return true;
}

void destroyTextureResources() {
    auto& context = graphics::internal::context;
    if (texture_sampler != VK_NULL_HANDLE) {
        vkDestroySampler(context.device, texture_sampler, nullptr);
        texture_sampler = VK_NULL_HANDLE;
    }
    if (texture_image_view != VK_NULL_HANDLE) {
        vkDestroyImageView(context.device, texture_image_view, nullptr);
        texture_image_view = VK_NULL_HANDLE;
    }
    if (texture_image != VK_NULL_HANDLE) {
        vmaDestroyImage(context.allocator, texture_image,
                        texture_image_allocation);
        texture_image = VK_NULL_HANDLE;
        texture_image_allocation = VK_NULL_HANDLE;
    }
}

bool createTextureResources() {
    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc* pixels = stbi_load("assets/textures/solar.png", &width, &height,
                                &channels, STBI_rgb_alpha);
    if (pixels == nullptr || width <= 0 || height <= 0) {
        std::cerr << "Failed to load assets/textures/solar.png: "
                  << (stbi_failure_reason() != nullptr
                          ? stbi_failure_reason()
                          : "invalid image dimensions")
                  << '\n';
        stbi_image_free(pixels);
        return false;
    }

    const VkDeviceSize image_size =
        static_cast<VkDeviceSize>(width) * static_cast<VkDeviceSize>(height) * 4;
    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VmaAllocation staging_allocation = VK_NULL_HANDLE;
    if (!createBuffer(image_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VMA_MEMORY_USAGE_AUTO, staging_buffer, staging_allocation,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)) {
        stbi_image_free(pixels);
        return false;
    }

    void* mapped_data = nullptr;
    if (vmaMapMemory(graphics::internal::context.allocator,
                     staging_allocation, &mapped_data) != VK_SUCCESS) {
        std::cerr << "Failed to map texture staging buffer\n";
        vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer,
                         staging_allocation);
        stbi_image_free(pixels);
        return false;
    }
    std::memcpy(mapped_data, pixels, static_cast<size_t>(image_size));
    const VkResult flush_result = vmaFlushAllocation(
        graphics::internal::context.allocator, staging_allocation, 0,
        image_size);
    vmaUnmapMemory(graphics::internal::context.allocator, staging_allocation);
    stbi_image_free(pixels);
    if (flush_result != VK_SUCCESS) {
        std::cerr << "Failed to flush texture staging buffer\n";
        vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer,
                         staging_allocation);
        return false;
    }

    const VkImageCreateInfo image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_SRGB,
        .extent = {
            static_cast<uint32_t>(width),
            static_cast<uint32_t>(height),
            1,
        },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VmaAllocationCreateInfo image_allocation_info = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    if (vmaCreateImage(graphics::internal::context.allocator, &image_info,
                       &image_allocation_info, &texture_image,
                       &texture_image_allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create Vulkan texture image\n";
        vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer,
                         staging_allocation);
        return false;
    }

    const VkCommandBuffer command_buffer = transfer_command_buffer;
    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    bool upload_succeeded =
        vkBeginCommandBuffer(command_buffer, &begin_info) == VK_SUCCESS;
    if (upload_succeeded) {
        const VkImageMemoryBarrier to_transfer = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = texture_image,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        };
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &to_transfer);

        const VkBufferImageCopy copy_region = {
            .imageSubresource = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .imageExtent = {
                static_cast<uint32_t>(width),
                static_cast<uint32_t>(height),
                1,
            },
        };
        vkCmdCopyBufferToImage(command_buffer, staging_buffer, texture_image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                               &copy_region);

        const VkImageMemoryBarrier to_shader_read = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = texture_image,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        };
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &to_shader_read);
        upload_succeeded =
            vkEndCommandBuffer(command_buffer) == VK_SUCCESS;
    }

    if (upload_succeeded) {
        const VkSubmitInfo submit_info = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &command_buffer,
        };
        upload_succeeded =
            vkQueueSubmit(graphics::internal::context.graphics_queue, 1,
                          &submit_info, VK_NULL_HANDLE) == VK_SUCCESS;
    }
    if (upload_succeeded) {
        upload_succeeded =
            vkQueueWaitIdle(graphics::internal::context.graphics_queue) ==
            VK_SUCCESS;
    }
    vmaDestroyBuffer(graphics::internal::context.allocator, staging_buffer,
                     staging_allocation);
    if (!upload_succeeded) {
        std::cerr << "Failed to upload texture image to GPU\n";
        destroyTextureResources();
        return false;
    }

    const VkImageViewCreateInfo view_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = texture_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_SRGB,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    if (vkCreateImageView(graphics::internal::context.device, &view_info,
                          nullptr, &texture_image_view) != VK_SUCCESS) {
        std::cerr << "Failed to create texture image view\n";
        destroyTextureResources();
        return false;
    }

    const VkSamplerCreateInfo sampler_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxAnisotropy = 1.0f,
        .minLod = 0.0f,
        .maxLod = 0.0f,
    };
    if (vkCreateSampler(graphics::internal::context.device, &sampler_info,
                        nullptr, &texture_sampler) != VK_SUCCESS) {
        std::cerr << "Failed to create texture sampler\n";
        destroyTextureResources();
        return false;
    }

    return true;
}

std::vector<char> readFile(const char* path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file) {
        std::cerr << "Failed to open shader file: " << path << '\n';
        return {};
    }

    const std::streamsize size = file.tellg();
    if (size <= 0) {
        std::cerr << "Shader file is empty: " << path << '\n';
        return {};
    }

    std::vector<char> code(static_cast<size_t>(size));
    file.seekg(0);
    file.read(code.data(), size);
    if (!file) {
        std::cerr << "Failed to read shader file: " << path << '\n';
        return {};
    }

    return code;
}

void destroyShadowResources() {
    auto& context = graphics::internal::context;
    if (shadow_sampler != VK_NULL_HANDLE) {
        vkDestroySampler(context.device, shadow_sampler, nullptr);
        shadow_sampler = VK_NULL_HANDLE;
    }
    if (shadow_image_view != VK_NULL_HANDLE) {
        vkDestroyImageView(context.device, shadow_image_view, nullptr);
        shadow_image_view = VK_NULL_HANDLE;
    }
    if (shadow_image != VK_NULL_HANDLE) {
        vmaDestroyImage(context.allocator, shadow_image,
                        shadow_image_allocation);
        shadow_image = VK_NULL_HANDLE;
        shadow_image_allocation = VK_NULL_HANDLE;
    }
    shadow_image_format = VK_FORMAT_UNDEFINED;
    shadow_image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
}
//lab4
bool createShadowResources() {
    auto& context = graphics::internal::context;
    const VkFormat candidates[] = {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_D24_UNORM_S8_UINT,
    };
    for (VkFormat format : candidates) {
        VkFormatProperties3 properties_3 = {
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
        };
        VkFormatProperties2 properties_2 = {
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
            .pNext = &properties_3,
        };
        vkGetPhysicalDeviceFormatProperties2(context.physical_device, format,
                                             &properties_2);
        const VkFormatFeatureFlags2 needed =
            VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
        if ((properties_3.optimalTilingFeatures & needed) == needed) {
            shadow_image_format = format;
            break;
        }
    }
    if (shadow_image_format == VK_FORMAT_UNDEFINED) {
        std::cerr << "No depth format supports shadow-map sampling\n";
        return false;
    }

    const VkImageCreateInfo image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = shadow_image_format,
        .extent = {shadow_map_resolution, shadow_map_resolution, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT, //lab4
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VmaAllocationCreateInfo allocation_info = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
                       &shadow_image, &shadow_image_allocation,
                       nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow-map image\n";
        return false;
    }

    const VkImageViewCreateInfo view_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = shadow_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = shadow_image_format,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    if (vkCreateImageView(context.device, &view_info, nullptr,
                          &shadow_image_view) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow-map image view\n";
        destroyShadowResources();
        return false;
    }

    const VkSamplerCreateInfo sampler_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .mipLodBias = 0.0f,
        .anisotropyEnable = VK_FALSE,
        .compareEnable = VK_TRUE, //lab4
        .compareOp = VK_COMPARE_OP_LESS, //lab4
        .minLod = 0.0f,
        .maxLod = 0.0f,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
        .unnormalizedCoordinates = VK_FALSE,
    };
    if (vkCreateSampler(context.device, &sampler_info, nullptr,
                        &shadow_sampler) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow comparison sampler\n";
        destroyShadowResources();
        return false;
    }
    return true;
}

VkShaderModule createShaderModule(const std::vector<char>& code) {
    if (code.empty() || code.size() % sizeof(uint32_t) != 0) {
        return VK_NULL_HANDLE;
    }

    const VkShaderModuleCreateInfo create_info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = code.size(),
        .pCode = reinterpret_cast<const uint32_t*>(code.data()),
    };

    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(graphics::internal::context.device, &create_info,
                              nullptr, &module) != VK_SUCCESS) {
        std::cerr << "Failed to create shader module\n";
        return VK_NULL_HANDLE;
    }

    return module;
}

bool createGraphicsPipeline() {
    const auto vertex_code = readFile("shaders/sphere.vert.spv");
    const auto fragment_code = readFile("shaders/sphere.frag.spv");
    VkShaderModule vertex_shader = createShaderModule(vertex_code);
    VkShaderModule fragment_shader = createShaderModule(fragment_code);

    if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
        if (vertex_shader != VK_NULL_HANDLE) {
            vkDestroyShaderModule(graphics::internal::context.device,
                                  vertex_shader, nullptr);
        }
        if (fragment_shader != VK_NULL_HANDLE) {
            vkDestroyShaderModule(graphics::internal::context.device,
                                  fragment_shader, nullptr);
        }
        return false;
    }

    const VkPipelineShaderStageCreateInfo shader_stages[] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vertex_shader,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = fragment_shader,
            .pName = "main",
        },
    };

    const VkVertexInputBindingDescription binding = {
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };

    const VkVertexInputAttributeDescription attributes[] = {
        {
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(Vertex, position),
        },
        {
            .location = 1,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(Vertex, normal),
        },
        {
            .location = 2,
            .binding = 0,
            .format = VK_FORMAT_R32G32_SFLOAT,
            .offset = offsetof(Vertex, texcoord),
        },
    };

    const VkPipelineVertexInputStateCreateInfo vertex_input = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = attributes,
    };

    const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        .primitiveRestartEnable = VK_FALSE,
    };

    const VkPipelineViewportStateCreateInfo viewport_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };

    const VkPipelineRasterizationStateCreateInfo rasterization = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };

    const VkPipelineMultisampleStateCreateInfo multisampling = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };

    const VkPipelineColorBlendAttachmentState color_blend_attachment = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                          VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT |
                          VK_COLOR_COMPONENT_A_BIT,
    };

    const VkPipelineColorBlendStateCreateInfo color_blending = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &color_blend_attachment,
    };

    const VkDynamicState dynamic_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };

    const VkPipelineDynamicStateCreateInfo dynamic_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dynamic_states,
    };

    const VkGraphicsPipelineCreateInfo pipeline_info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = shader_stages,
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisampling,
        .pDepthStencilState = &depth_stencil,
        .pColorBlendState = &color_blending,
        .pDynamicState = &dynamic_state,
        .layout = pipeline_layout,
        .renderPass = graphics::internal::context.render_pass,
        .subpass = 0,
    };

    const VkResult result = vkCreateGraphicsPipelines(
        graphics::internal::context.device, VK_NULL_HANDLE, 1, &pipeline_info,
        nullptr, &graphics_pipeline);

    vkDestroyShaderModule(graphics::internal::context.device,
                          vertex_shader, nullptr);
    vkDestroyShaderModule(graphics::internal::context.device,
                          fragment_shader, nullptr);

    if (result != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline\n";
        return false;
    }

    return true;
}
//lab4
bool createShadowGraphicsPipeline() {
    const auto vertex_code = readFile("shaders/shadow.vert.spv");
    VkShaderModule vertex_shader = createShaderModule(vertex_code);
    if (vertex_shader == VK_NULL_HANDLE) {
        return false;
    }

    const VkPipelineShaderStageCreateInfo shader_stage = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT,
        .module = vertex_shader,
        .pName = "main",
    };
    const VkVertexInputBindingDescription binding = {
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };
    const VkVertexInputAttributeDescription attributes[] = {
        {
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(Vertex, position),
        },
        {
            .location = 1,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(Vertex, normal),
        },
        {
            .location = 2,
            .binding = 0,
            .format = VK_FORMAT_R32G32_SFLOAT,
            .offset = offsetof(Vertex, texcoord),
        },
    };
    const VkPipelineVertexInputStateCreateInfo vertex_input = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = attributes,
    };
    const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        .primitiveRestartEnable = VK_FALSE,
    };
    const VkPipelineViewportStateCreateInfo viewport_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };
    const VkPipelineRasterizationStateCreateInfo rasterization = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_TRUE,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo multisampling = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkPipelineColorBlendStateCreateInfo color_blending = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
    };
    const VkDynamicState dynamic_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
    };
    const VkPipelineDynamicStateCreateInfo dynamic_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 3,
        .pDynamicStates = dynamic_states,
    };
    const VkPipelineRenderingCreateInfo rendering_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 0,
        .depthAttachmentFormat = shadow_image_format,
    };
    const VkGraphicsPipelineCreateInfo pipeline_info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering_info,
        .stageCount = 1,
        .pStages = &shader_stage,
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisampling,
        .pDepthStencilState = &depth_stencil,
        .pColorBlendState = &color_blending,
        .pDynamicState = &dynamic_state,
        .layout = pipeline_layout,
        .renderPass = VK_NULL_HANDLE,
    };

    const VkResult result = vkCreateGraphicsPipelines(
        graphics::internal::context.device, VK_NULL_HANDLE, 1, &pipeline_info,
        nullptr, &shadow_pipeline);
    vkDestroyShaderModule(graphics::internal::context.device, vertex_shader,
                          nullptr);
    if (result != VK_SUCCESS) {
        std::cerr << "Failed to create dynamic-rendering shadow pipeline\n";
        return false;
    }
    return true;
}

// LAB 2: вспомогательные функции обновляют host-visible данные шейдеров.
bool writeAllocation(VmaAllocation allocation, const void* data,
                     VkDeviceSize size, const char* description) {
    void* mapped_data = nullptr;
    if (vmaMapMemory(graphics::internal::context.allocator, allocation,
                     &mapped_data) != VK_SUCCESS) {
        std::cerr << "Failed to map " << description << " buffer\n";
        return false;
    }

    std::memcpy(mapped_data, data, static_cast<size_t>(size));
    const VkResult flush_result = vmaFlushAllocation(
        graphics::internal::context.allocator, allocation, 0, size);
    vmaUnmapMemory(graphics::internal::context.allocator, allocation);
    if (flush_result != VK_SUCCESS) {
        std::cerr << "Failed to flush " << description << " buffer\n";
        return false;
    }
    return true;
}

void updateStorageDescriptor(VkDescriptorSet descriptor_set, uint32_t binding,
                             VkBuffer buffer, VkDeviceSize range) {
    const VkDescriptorBufferInfo buffer_info = {
        .buffer = buffer,
        .offset = 0,
        .range = range,
    };
    const VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = descriptor_set,
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &buffer_info,
    };
    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0,
                           nullptr);
}

// LAB 2 / DEFENSE-03: storage-буфер растёт по мере добавления источников света.
bool ensureStorageBuffer(VkBuffer& buffer, VmaAllocation& allocation,
                         VkDeviceSize& capacity, VkDeviceSize required,
                         uint32_t descriptor_binding) {
    if (capacity >= required) {
        return true;
    }

    VkDeviceSize new_capacity = capacity == 0 ? required : capacity;
    while (new_capacity < required) {
        new_capacity *= 2;
    }
    VkPhysicalDeviceProperties properties = {};
    vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device,
                                  &properties);
    if (new_capacity > properties.limits.maxStorageBufferRange) {
        std::cerr << "Requested light array exceeds the device's maximum "
                     "storage-buffer range\n";
        return false;
    }

    if (vkQueueWaitIdle(graphics::internal::context.graphics_queue) != VK_SUCCESS) {
        std::cerr << "Failed to wait before resizing a light storage buffer\n";
        return false;
    }

    VkBuffer replacement_buffer = VK_NULL_HANDLE;
    VmaAllocation replacement_allocation = VK_NULL_HANDLE;
    if (!createBuffer(new_capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VMA_MEMORY_USAGE_AUTO, replacement_buffer,
                      replacement_allocation,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)) {
        return false;
    }
    updateStorageDescriptor(scene_descriptor_set, descriptor_binding,
                            replacement_buffer, new_capacity);
    if (buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(graphics::internal::context.allocator, buffer,
                         allocation);
    }
    buffer = replacement_buffer;
    allocation = replacement_allocation;
    capacity = new_capacity;
    return true;
}

VkDeviceSize alignUniformOffset(VkDeviceSize value, VkDeviceSize alignment) {
    const VkDeviceSize safe_alignment = std::max<VkDeviceSize>(alignment, 1);
    return ((value + safe_alignment - 1) / safe_alignment) * safe_alignment;
}

void updateModelBufferDescriptor(VkBuffer buffer) {
    const VkDescriptorBufferInfo model_info = {
        .buffer = buffer,
        .offset = 0,
        .range = sizeof(ModelUniforms),
    };
    const VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = scene_descriptor_set,
        .dstBinding = 3,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
        .pBufferInfo = &model_info,
    };
    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0,
                           nullptr);
}

bool ensureModelUniformBuffer(size_t model_count) {
    const VkDeviceSize required =
        model_uniform_stride * static_cast<VkDeviceSize>(model_count);
    if (model_uniform_buffer_capacity >= required) {
        return true;
    }

    if (required == 0 ||
        required - model_uniform_stride >
            std::numeric_limits<uint32_t>::max()) {
        std::cerr << "Dynamic model uniform offsets exceed Vulkan's range\n";
        return false;
    }
    if (vkQueueWaitIdle(graphics::internal::context.graphics_queue) !=
        VK_SUCCESS) {
        std::cerr << "Failed to wait before resizing the model uniform buffer\n";
        return false;
    }

    VkDeviceSize new_capacity = std::max(model_uniform_buffer_capacity,
                                         model_uniform_stride);
    while (new_capacity < required) {
        new_capacity *= 2;
    }
    VkBuffer replacement_buffer = VK_NULL_HANDLE;
    VmaAllocation replacement_allocation = VK_NULL_HANDLE;
    if (!createBuffer(new_capacity, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      VMA_MEMORY_USAGE_AUTO, replacement_buffer,
                      replacement_allocation,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)) {
        return false;
    }

    updateModelBufferDescriptor(replacement_buffer);
    if (model_uniform_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(graphics::internal::context.allocator,
                         model_uniform_buffer,
                         model_uniform_buffer_allocation);
    }
    model_uniform_buffer = replacement_buffer;
    model_uniform_buffer_allocation = replacement_allocation;
    model_uniform_buffer_capacity = new_capacity;
    return true;
}

bool createUniformResources() {
    auto& context = graphics::internal::context;
    VkPhysicalDeviceProperties properties = {};
    vkGetPhysicalDeviceProperties(context.physical_device, &properties);
    model_uniform_stride = alignUniformOffset(
        sizeof(ModelUniforms),
        properties.limits.minUniformBufferOffsetAlignment);
    model_uniform_buffer_capacity = model_uniform_stride;

    if (!createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      VMA_MEMORY_USAGE_AUTO, scene_uniform_buffer,
                      scene_uniform_buffer_allocation,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT) ||
        !createBuffer(model_uniform_buffer_capacity,
                      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      VMA_MEMORY_USAGE_AUTO, model_uniform_buffer,
                      model_uniform_buffer_allocation,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT) ||
        !createBuffer(sizeof(GpuPointLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VMA_MEMORY_USAGE_AUTO, point_lights_buffer,
                      point_lights_buffer_allocation,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT) ||
        !createBuffer(sizeof(GpuSpotLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VMA_MEMORY_USAGE_AUTO, spot_lights_buffer,
                      spot_lights_buffer_allocation,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)) {
        return false;
    }
    point_lights_buffer_capacity = sizeof(GpuPointLight);
    spot_lights_buffer_capacity = sizeof(GpuSpotLight);

    const VkDescriptorSetLayoutBinding bindings[] = {
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 2,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 3,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT |
                          VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 4,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 5,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
    };
    const VkDescriptorSetLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 6,
        .pBindings = bindings,
    };
    if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
                                    &scene_descriptor_set_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor set layout\n";
        return false;
    }

    const VkDescriptorPoolSize pool_sizes[] = {
        { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
        { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
          .descriptorCount = 1 },
        { .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 2 },
    };
    const VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 4,
        .pPoolSizes = pool_sizes,
    };
    if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
                               &descriptor_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }

    const VkDescriptorSetAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &scene_descriptor_set_layout,
    };
    if (vkAllocateDescriptorSets(context.device, &allocate_info,
                                 &scene_descriptor_set) != VK_SUCCESS) {
        std::cerr << "Failed to allocate descriptor set\n";
        return false;
    }

    const VkDescriptorBufferInfo scene_info = {
        .buffer = scene_uniform_buffer,
        .offset = 0,
        .range = sizeof(SceneUniforms),
    };
    const VkDescriptorBufferInfo point_info = {
        .buffer = point_lights_buffer,
        .offset = 0,
        .range = point_lights_buffer_capacity,
    };
    const VkDescriptorBufferInfo spot_info = {
        .buffer = spot_lights_buffer,
        .offset = 0,
        .range = spot_lights_buffer_capacity,
    };
    const VkDescriptorBufferInfo model_info = {
        .buffer = model_uniform_buffer,
        .offset = 0,
        .range = sizeof(ModelUniforms),
    };
    const VkDescriptorImageInfo texture_info = {
        .sampler = texture_sampler,
        .imageView = texture_image_view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo shadow_info = {
        .sampler = shadow_sampler,
        .imageView = shadow_image_view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
    };
    const VkWriteDescriptorSet writes[] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &scene_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &point_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 2,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &spot_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 3,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            .pBufferInfo = &model_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 4,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &texture_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 5,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &shadow_info,
        },
    };
    vkUpdateDescriptorSets(context.device, 6, writes, 0, nullptr);

    const VkPipelineLayoutCreateInfo pipeline_layout_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &scene_descriptor_set_layout,
    };
    if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
                               &pipeline_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline layout\n";
        return false;
    }
    return true;
}

// Updates camera, draw, and light data in GPU buffers.
bool updateUniformBuffer() {
    auto& context = graphics::internal::context;
    const float aspect = static_cast<float>(context.swapchain_extent.width) /
                         static_cast<float>(context.swapchain_extent.height);
    const Mat4 view = multiply(
        rotationX(-camera_pitch),
        multiply(rotationY(-camera_yaw - std::numbers::pi_v<float> / 2.0f),
                 translation(-camera_position.x, -camera_position.y,
                             -camera_position.z)));
    const float fov = camera_fov_degrees * std::numbers::pi_v<float> / 180.0f;
    current_scene.view_projection = multiply(
        perspective(fov, aspect, 0.1f, 100.0f), view);
    const Vec3 light_direction =
        normalizeOr(directional_direction, {0.0f, -1.0f, 0.0f});
    const Vec3 light_eye = light_direction * -20.0f;
    const Vec3 light_forward =
        normalizeOr(Vec3{} - light_eye, {0.0f, -1.0f, 0.0f});
    const Vec3 light_up = std::abs(dot(light_forward, {0.0f, 1.0f, 0.0f})) >
                                  0.95f
                              ? Vec3{0.0f, 0.0f, 1.0f}
                              : Vec3{0.0f, 1.0f, 0.0f};
    current_scene.light_view_projection = multiply(
        orthographic(shadow_orthographic_extent, 0.1f, 50.0f),
        lookAt(light_eye, {0.0f, 0.0f, 0.0f}, light_up)); //lab4
    current_scene.camera_position = gpuVec4(camera_position, 1.0f);
    current_scene.ambient_color_strength =
        gpuVec4(ambient_color, ambient_strength);
    current_scene.directional_direction =
        gpuVec4(normalizeOr(directional_direction, {0.0f, -1.0f, 0.0f}));
    current_scene.directional_color_intensity =
        gpuVec4(directional_color, directional_intensity);
    current_scene.light_counts[0] = static_cast<uint32_t>(point_lights.size());
    current_scene.light_counts[1] = static_cast<uint32_t>(spot_lights.size());
    current_scene.light_counts[2] = 0;
    current_scene.light_counts[3] = 0;

    const VkDeviceSize required_points =
        sizeof(GpuPointLight) * std::max<size_t>(point_lights.size(), 1);
    const VkDeviceSize required_spots =
        sizeof(GpuSpotLight) * std::max<size_t>(spot_lights.size(), 1);
    if (!ensureStorageBuffer(point_lights_buffer,
                             point_lights_buffer_allocation,
                             point_lights_buffer_capacity, required_points, 1) ||
        !ensureStorageBuffer(spot_lights_buffer,
                            spot_lights_buffer_allocation,
                            spot_lights_buffer_capacity, required_spots, 2)) {
        return false;
    }

    draw_models.clear();
    const auto append_model = [&](const Mat4& model, Vec3 emissive_color,
                                  bool emissive, bool use_texture) {
        draw_models.push_back({
            .model = model,
            .specular_color_shininess =
                gpuVec4(material_specular_color, material_shininess),
            .emissive_color = gpuVec4(emissive_color, 1.0f),
            .draw_parameters = {emissive ? 1.0f : 0.0f,
                                use_texture ? 1.0f : 0.0f, 0.0f, 0.0f},
        });
    };
    append_model(rotationY(sphere_rotation), {}, false, true);
    append_model(identity(), {}, false, false);

    if (show_light_visualizations) {
        for (const PointLight& light : point_lights) {
            append_model(scaledSphere(light.position, 0.075f), light.color,
                         true, false);
        }
        for (const SpotLight& light : spot_lights) {
            append_model(scaledSphere(light.position, 0.075f), light.color,
                         true, false);
            const auto direction =
                normalizeOr(light.direction, {0.0f, -1.0f, 0.0f});
            constexpr float cone_length = 1.25f;
            const auto cone_end = light.position + direction * cone_length;
            const auto append_rod = [&](const Vec3& start, const Vec3& end,
                                        float radius) {
                if (dot(end - start, end - start) > 0.000001f) {
                    append_model(sphereRod(start, end, radius),
                                 {1.0f, 1.0f, 1.0f}, true, false);
                }
            };
            append_rod(light.position, cone_end, 0.012f);

            const auto reference = std::abs(direction.y) < 0.9f
                                       ? Vec3{0.0f, 1.0f, 0.0f}
                                       : Vec3{1.0f, 0.0f, 0.0f};
            const auto right = normalize(cross(direction, reference));
            const auto up = normalize(cross(direction, right));
            const float outer_angle = std::clamp(
                light.outer_angle_degrees, 1.0f, 89.0f) *
                std::numbers::pi_v<float> / 180.0f;
            const float cone_radius = std::tan(outer_angle) * cone_length;
            constexpr uint32_t cone_segments = 16;
            auto previous = cone_end +
                            (right * std::cos(0.0f) + up * std::sin(0.0f)) *
                                cone_radius;
            for (uint32_t segment = 1; segment <= cone_segments; ++segment) {
                const float angle = 2.0f * std::numbers::pi_v<float> *
                                    static_cast<float>(segment) /
                                    static_cast<float>(cone_segments);
                const auto next = cone_end +
                                  (right * std::cos(angle) +
                                   up * std::sin(angle)) * cone_radius;
                append_rod(previous, next, 0.008f);
                if (segment % 4 == 1) {
                    append_rod(light.position, next, 0.006f);
                }
                previous = next;
            }
        }
    }

    if (!ensureModelUniformBuffer(draw_models.size())) {
        return false;
    }
    const VkDeviceSize model_data_size =
        model_uniform_stride * static_cast<VkDeviceSize>(draw_models.size());
    std::vector<char> model_data(static_cast<size_t>(model_data_size), 0);
    for (size_t i = 0; i < draw_models.size(); ++i) {
        std::memcpy(model_data.data() + model_uniform_stride * i,
                    &draw_models[i], sizeof(ModelUniforms));
    }

    if (!writeAllocation(scene_uniform_buffer_allocation, &current_scene,
                         sizeof(current_scene), "scene uniform") ||
        !writeAllocation(model_uniform_buffer_allocation, model_data.data(),
                         model_data_size, "dynamic model uniform")) {
        return false;
    }

    std::vector<GpuPointLight> gpu_points;
    gpu_points.reserve(std::max<size_t>(point_lights.size(), 1));
    for (const PointLight& light : point_lights) {
        gpu_points.push_back({
            gpuVec4(light.position, 1.0f),
            gpuVec4(light.color, light.intensity),
        });
    }
    if (gpu_points.empty()) {
        gpu_points.push_back({});
    }

    std::vector<GpuSpotLight> gpu_spots;
    gpu_spots.reserve(std::max<size_t>(spot_lights.size(), 1));
    for (const SpotLight& light : spot_lights) {
        const float outer = std::clamp(light.outer_angle_degrees, 1.0f, 89.0f);
        const float inner = std::clamp(light.inner_angle_degrees, 0.0f, outer);
        gpu_spots.push_back({
            gpuVec4(light.position, 1.0f),
            gpuVec4(normalizeOr(light.direction, {0.0f, -1.0f, 0.0f})),
            gpuVec4(light.color, light.intensity),
            {
                std::cos(outer * std::numbers::pi_v<float> / 180.0f),
                std::cos(inner * std::numbers::pi_v<float> / 180.0f),
                0.0f,
                0.0f,
            },
        });
    }
    if (gpu_spots.empty()) {
        gpu_spots.push_back({});
    }

    return writeAllocation(point_lights_buffer_allocation, gpu_points.data(),
                           sizeof(GpuPointLight) * gpu_points.size(),
                           "point light storage") &&
           writeAllocation(spot_lights_buffer_allocation, gpu_spots.data(),
                           sizeof(GpuSpotLight) * gpu_spots.size(),
                           "spot light storage");
}
} // namespace

namespace application {

bool initialize() {
    const auto fail_initialization = []() {
        shutdown();
        return false;
    };
    sphere_mesh = generateSphere(1.0f, 10, 9);
    floor_mesh = generateFloor(5.0f, -1.2f);

    if (!createTransferResources()) {
        return fail_initialization();
    }

    if (!uploadBuffer(sphere_mesh.vertices.data(),
                      sizeof(Vertex) * sphere_mesh.vertices.size(),
                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      vertex_buffer, vertex_buffer_allocation)) {
        return fail_initialization();
    }

    if (!uploadBuffer(sphere_mesh.indices.data(),
                      sizeof(uint32_t) * sphere_mesh.indices.size(),
                      VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                      index_buffer, index_buffer_allocation)) {
        return fail_initialization();
    }

    if (!uploadBuffer(floor_mesh.vertices.data(),
                      sizeof(Vertex) * floor_mesh.vertices.size(),
                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      floor_vertex_buffer, floor_vertex_buffer_allocation) ||
        !uploadBuffer(floor_mesh.indices.data(),
                      sizeof(uint32_t) * floor_mesh.indices.size(),
                      VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                      floor_index_buffer, floor_index_buffer_allocation)) {
        return fail_initialization();
    }

    if (!createTextureResources()) {
        return fail_initialization();
    }

    if (!createShadowResources()) {
        return fail_initialization();
    }

    if (!createUniformResources()) {
        return fail_initialization();
    }

    if (!createGraphicsPipeline() || !createShadowGraphicsPipeline()) {
        return fail_initialization();
    }
    return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

    if (graphics_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, graphics_pipeline, nullptr);
    }
    if (shadow_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
    }
    if (pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
    }
    if (descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
    }
    if (scene_descriptor_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device, scene_descriptor_set_layout,
                                     nullptr);
    }
    if (scene_uniform_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, scene_uniform_buffer,
                         scene_uniform_buffer_allocation);
    }
    if (model_uniform_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, model_uniform_buffer,
                         model_uniform_buffer_allocation);
    }
    if (point_lights_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, point_lights_buffer,
                         point_lights_buffer_allocation);
    }
    if (spot_lights_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, spot_lights_buffer,
                         spot_lights_buffer_allocation);
    }
    if (vertex_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, vertex_buffer,
                         vertex_buffer_allocation);
    }
    if (index_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, index_buffer,
                         index_buffer_allocation);
    }
    if (floor_vertex_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, floor_vertex_buffer,
                         floor_vertex_buffer_allocation);
        floor_vertex_buffer = VK_NULL_HANDLE;
        floor_vertex_buffer_allocation = VK_NULL_HANDLE;
    }
    if (floor_index_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, floor_index_buffer,
                         floor_index_buffer_allocation);
        floor_index_buffer = VK_NULL_HANDLE;
        floor_index_buffer_allocation = VK_NULL_HANDLE;
    }
    destroyTextureResources();
    destroyShadowResources();
    if (transfer_command_pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(context.device, transfer_command_pool, nullptr);
    }
}

void update([[maybe_unused]] double time) {
    ImGui::Begin("Lab 4 scene controls");
    ImGui::SliderFloat("Sphere rotation", &sphere_rotation,
                       -std::numbers::pi_v<float>, std::numbers::pi_v<float>);
    ImGui::SliderFloat3("Camera position", &camera_position.x, -10.0f, 10.0f);
    ImGui::SliderFloat("Camera yaw", &camera_yaw,
                       -std::numbers::pi_v<float>, std::numbers::pi_v<float>);
    ImGui::SliderFloat("Camera pitch", &camera_pitch, -1.5f, 1.5f);
    ImGui::SliderFloat("Camera field of view", &camera_fov_degrees, 25.0f, 100.0f,
                       "%.1f deg");

    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Albedo texture: solar.png");
        ImGui::ColorEdit3("Specular color", &material_specular_color.x);
        ImGui::SliderFloat("Shininess", &material_shininess, 2.0f, 128.0f);
    }
    if (ImGui::CollapsingHeader("Directional light",
                                ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Direction", &directional_direction.x, -1.0f, 1.0f);
        ImGui::ColorEdit3("Color##directional", &directional_color.x);
        ImGui::SliderFloat("Intensity##directional", &directional_intensity,
                           0.0f, 5.0f);
    }
    if (ImGui::CollapsingHeader("Shadow mapping",
                                ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Orthographic extent", &shadow_orthographic_extent,
                           2.0f, 12.0f, "%.1f");
        ImGui::SliderFloat("Depth bias", &shadow_depth_bias, 0.0f, 5.0f,
                           "%.2f");
        ImGui::Text("Shadow map: %u x %u", shadow_map_resolution,
                    shadow_map_resolution);
    }
    if (ImGui::CollapsingHeader("Ambient light",
                                ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Ambient color", &ambient_color.x);
        ImGui::SliderFloat("Ambient strength", &ambient_strength, 0.0f, 1.0f);
    }

    if (ImGui::CollapsingHeader("Point lights",
                                ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Add point light")) {
            point_lights.push_back({{1.5f, 1.0f, 1.5f},
                                    {1.0f, 0.8f, 0.4f}, 8.0f});
        }
        for (size_t i = 0; i < point_lights.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            const std::string label = "Point light " + std::to_string(i + 1);
            if (ImGui::TreeNode(label.c_str())) {
                PointLight& light = point_lights[i];
                ImGui::SliderFloat3("Position", &light.position.x, -5.0f, 5.0f);
                ImGui::ColorEdit3("Color", &light.color.x);
                ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 100.0f);
                if (ImGui::Button("Remove point light")) {
                    point_lights.erase(point_lights.begin() +
                                       static_cast<std::ptrdiff_t>(i));
                    ImGui::TreePop();
                    ImGui::PopID();
                    break;
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Spot lights",
                                ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Add spot light")) {
            spot_lights.push_back({{0.0f, 2.0f, 2.0f}, {0.0f, -1.0f, -1.0f},
                                   {0.6f, 1.0f, 0.4f}, 12.0f, 15.0f, 25.0f});
        }
        for (size_t i = 0; i < spot_lights.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            const std::string label = "Spot light " + std::to_string(i + 1);
            if (ImGui::TreeNode(label.c_str())) {
                SpotLight& light = spot_lights[i];
                ImGui::SliderFloat3("Position", &light.position.x, -5.0f, 5.0f);
                ImGui::SliderFloat3("Direction", &light.direction.x, -1.0f, 1.0f);
                ImGui::ColorEdit3("Color", &light.color.x);
                ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 100.0f);
                ImGui::SliderFloat("Inner angle", &light.inner_angle_degrees,
                                   0.0f, 88.0f, "%.1f deg");
                ImGui::SliderFloat("Outer angle", &light.outer_angle_degrees,
                                   1.0f, 89.0f, "%.1f deg");
                light.inner_angle_degrees =
                    std::min(light.inner_angle_degrees,
                             light.outer_angle_degrees);
                if (ImGui::Button("Remove spot light")) {
                    spot_lights.erase(spot_lights.begin() +
                                      static_cast<std::ptrdiff_t>(i));
                    ImGui::TreePop();
                    ImGui::PopID();
                    break;
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }
    ImGui::Checkbox("Show point/spot light markers", &show_light_visualizations);
    ImGui::End();

    if (!updateUniformBuffer()) {
        std::cerr << "Failed to update scene data; rendering may use old values\n";
    }
}

void render(const graphics::internal::FrameData& fd) {
    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    vkBeginCommandBuffer(fd.command_buffer, &begin_info);

    const VkImageLayout previous_shadow_layout = shadow_image_layout;
    const VkPipelineStageFlags shadow_source_stage =
        previous_shadow_layout == VK_IMAGE_LAYOUT_UNDEFINED
            ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
            : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    const VkAccessFlags shadow_source_access =
        previous_shadow_layout == VK_IMAGE_LAYOUT_UNDEFINED
            ? 0
            : VK_ACCESS_SHADER_READ_BIT;
    const VkImageMemoryBarrier shadow_to_attachment = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = shadow_source_access,
        .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .oldLayout = previous_shadow_layout,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = shadow_image,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    vkCmdPipelineBarrier(
        fd.command_buffer, shadow_source_stage,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, nullptr, 0, nullptr, 1, &shadow_to_attachment);

    const VkClearValue shadow_clear = {
        .depthStencil = {1.0f, 0},
    };
    const VkRenderingAttachmentInfo shadow_depth_attachment = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = shadow_image_view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = shadow_clear,
    };
    const VkRenderingInfo shadow_rendering = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {
            .extent = {shadow_map_resolution, shadow_map_resolution},
        },
        .layerCount = 1,
        .pDepthAttachment = &shadow_depth_attachment,
    };
    vkCmdBeginRendering(fd.command_buffer, &shadow_rendering); //lab4
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      shadow_pipeline);
    const VkViewport shadow_viewport = {
        .width = static_cast<float>(shadow_map_resolution),
        .height = static_cast<float>(shadow_map_resolution),
        .maxDepth = 1.0f,
    };
    const VkRect2D shadow_scissor = {
        .extent = {shadow_map_resolution, shadow_map_resolution},
    };
    vkCmdSetViewport(fd.command_buffer, 0, 1, &shadow_viewport);
    vkCmdSetScissor(fd.command_buffer, 0, 1, &shadow_scissor);
    vkCmdSetDepthBias(fd.command_buffer, 0.0f, 0.0f, shadow_depth_bias);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &offset);
    vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0,
                         VK_INDEX_TYPE_UINT32);
    for (size_t model_index : {sphere_model_index, floor_model_index}) {
        const uint32_t dynamic_offset =
            static_cast<uint32_t>(model_uniform_stride * model_index);
        vkCmdBindDescriptorSets(
            fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipeline_layout, 0, 1, &scene_descriptor_set, 1, &dynamic_offset);
        if (model_index == floor_model_index) {
            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1,
                                   &floor_vertex_buffer, &offset);
            vkCmdBindIndexBuffer(fd.command_buffer, floor_index_buffer, 0,
                                 VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(fd.command_buffer,
                             static_cast<uint32_t>(floor_mesh.indices.size()),
                             1, 0, 0, 0);
        } else {
            vkCmdDrawIndexed(fd.command_buffer,
                             static_cast<uint32_t>(sphere_mesh.indices.size()),
                             1, 0, 0, 0);
        }
    }
    vkCmdEndRendering(fd.command_buffer);

    const VkImageMemoryBarrier shadow_to_sample = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = shadow_image,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    vkCmdPipelineBarrier(
        fd.command_buffer,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
        &shadow_to_sample);
    shadow_image_layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;

    const VkClearValue clear_values[] = {
        { .color = { 0.04f, 0.04f, 0.07f, 1.0f } },
        { .depthStencil = { 1.0f, 0 } },
    };
    const VkRenderPassBeginInfo render_pass_begin = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = graphics::internal::context.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = { .extent = graphics::internal::context.swapchain_extent },
        .clearValueCount = 2,
        .pClearValues = clear_values,
    };

    vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin,
                         VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      graphics_pipeline);

    const VkViewport viewport = {
        .width = static_cast<float>(graphics::internal::context.swapchain_extent.width),
        .height = static_cast<float>(graphics::internal::context.swapchain_extent.height),
        .maxDepth = 1.0f,
    };
    const VkRect2D scissor = {
        .extent = graphics::internal::context.swapchain_extent,
    };
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

    for (size_t i = 0; i < draw_models.size(); ++i) {
        const uint32_t dynamic_offset =
            static_cast<uint32_t>(model_uniform_stride * i);
        if (i == floor_model_index) {
            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1,
                                   &floor_vertex_buffer, &offset);
            vkCmdBindIndexBuffer(fd.command_buffer, floor_index_buffer, 0,
                                 VK_INDEX_TYPE_UINT32);
        } else {
            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer,
                                   &offset);
            vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0,
                                 VK_INDEX_TYPE_UINT32);
        }
        vkCmdBindDescriptorSets(
            fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipeline_layout, 0, 1, &scene_descriptor_set, 1, &dynamic_offset);
        const uint32_t index_count =
            i == floor_model_index
                ? static_cast<uint32_t>(floor_mesh.indices.size())
                : static_cast<uint32_t>(sphere_mesh.indices.size());
        vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
    }
    vkCmdEndRenderPass(fd.command_buffer);
    vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
