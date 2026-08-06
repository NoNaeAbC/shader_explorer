#version 450
#extension GL_EXT_shader_atomic_float : require

layout(local_size_x = 1) in;

layout(set = 0, binding = 0) buffer Data {
	float value;
} data;

void main() {
	atomicAdd(data.value, 1.0);
}
