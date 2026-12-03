#include "application.hpp"

#include <cmath>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numbers>
#include <cstddef>
#include <vector>

#include <imgui.h>

namespace {

struct Vec3 {
    float x;
    float y;
    float z;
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
    Vec3 color;
};

struct SphereMesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

SphereMesh sphere_mesh;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_buffer_allocation = VK_NULL_HANDLE;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_buffer_allocation = VK_NULL_HANDLE;

VkCommandPool transfer_command_pool = VK_NULL_HANDLE;
VkCommandBuffer transfer_command_buffer = VK_NULL_HANDLE;

VkPipeline graphics_pipeline = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_buffer_allocation = VK_NULL_HANDLE;
Mat4 current_mvp = {};

Vec3 operator+(Vec3 left, Vec3 right) {
    return {
        left.x + right.x,
        left.y + right.y,
        left.z + right.z,
    };
}

Vec3 operator-(Vec3 left, Vec3 right) {
    return {
        left.x - right.x,
        left.y - right.y,
        left.z - right.z,
    };
}

Vec3 operator*(Vec3 vector, float scalar) {
    return {
        vector.x * scalar,
        vector.y * scalar,
        vector.z * scalar,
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

Vec4 transformPoint(Mat4 matrix, Vec3 point) {
    return {
        matrix.values[0] * point.x + matrix.values[4] * point.y + matrix.values[8] * point.z + matrix.values[12],
        matrix.values[1] * point.x + matrix.values[5] * point.y + matrix.values[9] * point.z + matrix.values[13],
        matrix.values[2] * point.x + matrix.values[6] * point.y + matrix.values[10] * point.z + matrix.values[14],
        matrix.values[3] * point.x + matrix.values[7] * point.y + matrix.values[11] * point.z + matrix.values[15],
    };
}

Mat4 translation(float x, float y, float z) {
    Mat4 matrix = identity();
    matrix.values[12] = x;
    matrix.values[13] = y;
    matrix.values[14] = z;
    return matrix;
}

Mat4 scale(float x, float y, float z) {
    Mat4 matrix = {};
    matrix.values[0] = x;
    matrix.values[5] = y;
    matrix.values[10] = z;
    matrix.values[15] = 1.0f;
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

Mat4 rotationZ(float angle) {
    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);
    return {
        cosine, sine, 0.0f, 0.0f,
        -sine, cosine, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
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

SphereMesh generateSphere(float radius, uint32_t segments, uint32_t rings) {
    SphereMesh mesh;
    mesh.vertices.reserve((rings + 1) * segments);
    mesh.indices.reserve(rings * segments * 6);

    for (uint32_t ring = 0; ring <= rings; ++ring) {
        const float phi = std::numbers::pi_v<float> *
                          static_cast<float>(ring) / static_cast<float>(rings);
        const float sin_phi = std::sin(phi);
        const float cos_phi = std::cos(phi);

        for (uint32_t segment = 0; segment < segments; ++segment) {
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
                .color = {
                    0.5f + 0.5f * position.x / radius,
                    0.5f + 0.5f * position.y / radius,
                    0.5f + 0.5f * position.z / radius,
                },
            });
        }
    }

    for (uint32_t ring = 0; ring < rings; ++ring) {
        for (uint32_t segment = 0; segment < segments; ++segment) {
            const uint32_t next_segment = (segment + 1) % segments;

            const uint32_t current = ring * segments + segment;
            const uint32_t current_next = ring * segments + next_segment;
            const uint32_t next = (ring + 1) * segments + segment;
            const uint32_t next_next = (ring + 1) * segments + next_segment;

            mesh.indices.insert(mesh.indices.end(), {
                current, next, current_next,
                current_next, next, next_next,
            });
        }
    }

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
            .offset = offsetof(Vertex, color),
        },
    };

    const VkPipelineVertexInputStateCreateInfo vertex_input = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = 2,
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

    const VkPipelineLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &descriptor_set_layout,
    };

    if (vkCreatePipelineLayout(graphics::internal::context.device, &layout_info,
                               nullptr, &pipeline_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline layout\n";
        vkDestroyShaderModule(graphics::internal::context.device,
                              vertex_shader, nullptr);
        vkDestroyShaderModule(graphics::internal::context.device,
                              fragment_shader, nullptr);
        return false;
    }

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
        vkDestroyPipelineLayout(graphics::internal::context.device,
                                pipeline_layout, nullptr);
        pipeline_layout = VK_NULL_HANDLE;
        return false;
    }

    return true;
}

bool createUniformResources() {
    if (!createBuffer(sizeof(Mat4), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      VMA_MEMORY_USAGE_AUTO, uniform_buffer,
                      uniform_buffer_allocation,
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)) {
        return false;
    }

    const VkDescriptorSetLayoutBinding uniform_binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
    };
    const VkDescriptorSetLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &uniform_binding,
    };

    if (vkCreateDescriptorSetLayout(graphics::internal::context.device,
                                    &layout_info, nullptr,
                                    &descriptor_set_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor set layout\n";
        return false;
    }

    const VkDescriptorPoolSize pool_size = {
        .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1,
    };
    const VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };

    if (vkCreateDescriptorPool(graphics::internal::context.device, &pool_info,
                               nullptr, &descriptor_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }

    const VkDescriptorSetAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &descriptor_set_layout,
    };

    if (vkAllocateDescriptorSets(graphics::internal::context.device,
                                 &allocate_info, &descriptor_set) != VK_SUCCESS) {
        std::cerr << "Failed to allocate descriptor set\n";
        return false;
    }

    const VkDescriptorBufferInfo buffer_info = {
        .buffer = uniform_buffer,
        .offset = 0,
        .range = sizeof(Mat4),
    };
    const VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = descriptor_set,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .pBufferInfo = &buffer_info,
    };
    vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0,
                           nullptr);

    return true;
}

bool updateUniformBuffer(double time) {
    const float aspect = static_cast<float>(
        graphics::internal::context.swapchain_extent.width) /
        static_cast<float>(graphics::internal::context.swapchain_extent.height);
    const Mat4 model = rotationY(static_cast<float>(time));
    const Mat4 view = translation(0.0f, 0.0f, -3.0f);
    const Mat4 projection = perspective(
        std::numbers::pi_v<float> / 3.0f, aspect, 0.1f, 100.0f);
    current_mvp = multiply(projection, multiply(view, model));

    void* mapped_data = nullptr;
    if (vmaMapMemory(graphics::internal::context.allocator,
                     uniform_buffer_allocation, &mapped_data) != VK_SUCCESS) {
        std::cerr << "Failed to map MVP uniform buffer\n";
        return false;
    }
    std::memcpy(mapped_data, &current_mvp, sizeof(current_mvp));
    if (vmaFlushAllocation(graphics::internal::context.allocator,
                            uniform_buffer_allocation, 0,
                            sizeof(current_mvp)) != VK_SUCCESS) {
        std::cerr << "Failed to flush MVP uniform buffer\n";
        vmaUnmapMemory(graphics::internal::context.allocator,
                       uniform_buffer_allocation);
        return false;
    }
    vmaUnmapMemory(graphics::internal::context.allocator,
                   uniform_buffer_allocation);
    return true;
}
} // namespace

namespace application {

bool initialize() {
    sphere_mesh = generateSphere(1.0f, 10, 9);

    if (!createTransferResources()) {
        return false;
    }

    if (!uploadBuffer(sphere_mesh.vertices.data(),
                      sizeof(Vertex) * sphere_mesh.vertices.size(),
                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      vertex_buffer, vertex_buffer_allocation)) {
        return false;
    }

    if (!uploadBuffer(sphere_mesh.indices.data(),
                      sizeof(uint32_t) * sphere_mesh.indices.size(),
                      VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                      index_buffer, index_buffer_allocation)) {
        return false;
    }

    if (!createUniformResources()) {
        return false;
    }

    return createGraphicsPipeline();
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

    if (graphics_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, graphics_pipeline, nullptr);
    }
    if (pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
    }
    if (descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
    }
    if (descriptor_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
    }
    if (uniform_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, uniform_buffer,
                         uniform_buffer_allocation);
    }
    if (vertex_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, vertex_buffer,
                         vertex_buffer_allocation);
    }
    if (index_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, index_buffer,
                         index_buffer_allocation);
    }
    if (transfer_command_pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(context.device, transfer_command_pool, nullptr);
    }
}

void update([[maybe_unused]] double time) {
	ImGui::ShowDemoWindow();
    updateUniformBuffer(time);
}

void render(const graphics::internal::FrameData& fd) {
    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    vkBeginCommandBuffer(fd.command_buffer, &begin_info);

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
    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipeline_layout, 0, 1, &descriptor_set, 0, nullptr);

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

    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &offset);
    vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0,
                         VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(fd.command_buffer,
                     static_cast<uint32_t>(sphere_mesh.indices.size()),
                     1, 0, 0, 0);
    vkCmdEndRenderPass(fd.command_buffer);
    vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application