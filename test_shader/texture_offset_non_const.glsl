#version 460
#extension GL_EXT_texture_offset_non_const : require

layout(local_size_x = 32) in;
layout(set = 0, binding = 0) uniform sampler2D input_texture;
layout(set = 0, binding = 1, std430) buffer Output {
    vec4 values[];
};

void main() {
    uint index = gl_GlobalInvocationID.x;
    values[index] = texelFetchOffset(input_texture, ivec2(index, 0), 0,
                                     ivec2(gl_LocalInvocationID.xy));
}
