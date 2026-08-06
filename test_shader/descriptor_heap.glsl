#version 450
#extension GL_EXT_descriptor_heap : require

layout(local_size_x = 1) in;

layout(descriptor_heap) buffer Output {
	uint values[];
} buffers[];

layout(push_constant, std430) uniform PushConstants {
	uint value;
};

void main() {
	buffers[0].values[0] = value;
}
