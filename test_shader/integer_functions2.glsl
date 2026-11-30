#version 460
#extension GL_INTEL_shader_integer_functions2 : require

layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) buffer Values {
    uint values[];
};

void main() {
    uint index = gl_GlobalInvocationID.x;
    values[index] = addSaturate(values[index], index);
}
