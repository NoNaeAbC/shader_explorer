#version 460
#extension GL_ARM_shader_core_builtins : require

layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) buffer Output {
    uvec4 ids[];
};

void main() {
    ids[gl_GlobalInvocationID.x] = uvec4(gl_CoreIDARM, gl_CoreCountARM, gl_WarpIDARM, gl_WarpMaxIDARM);
}
