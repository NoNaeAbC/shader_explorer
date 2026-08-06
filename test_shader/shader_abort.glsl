#version 450
#extension GL_EXT_abort : require

layout(local_size_x = 1) in;

void main() {
	abortEXT("invocation=%u", gl_GlobalInvocationID.x);
}
