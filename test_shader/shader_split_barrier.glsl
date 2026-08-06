#version 450
#extension GL_EXT_split_barrier : require

layout(local_size_x = 1) in;

void main() {
	controlBarrierArrive();
	controlBarrierWait();
}
