#version 450
#extension GL_EXT_spirv_intrinsics : require

spirv_instruction(extensions = ["SPV_KHR_fma"], capabilities = [6030], id = 4427)
float fma_khr(float a, float b, float c);

layout(local_size_x = 1) in;

layout(set = 0, binding = 0) buffer Output {
	float value;
} output_data;

void main() {
	output_data.value = fma_khr(2.0, 3.0, 4.0);
}
