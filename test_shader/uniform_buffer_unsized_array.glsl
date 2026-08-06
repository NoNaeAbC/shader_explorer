#version 450
#extension GL_EXT_uniform_buffer_unsized_array : require

layout(local_size_x = 1) in;

layout(std140, set = 0, binding = 0) uniform Input {
	float scale;
	float values[];
} input_data;

layout(std430, set = 0, binding = 1) buffer Output {
	float value;
} output_data;

void main() {
	output_data.value = input_data.values[0] * input_data.scale;
}
