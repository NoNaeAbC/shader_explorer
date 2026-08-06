#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_image_int64 : require
#extension GL_KHR_memory_scope_semantics : require

layout(local_size_x = 1) in;
layout(set = 0, binding = 0, r64ui) uniform u64image2D image_value;

void main() {
	imageAtomicStore(image_value, ivec2(0), uint64_t(1), gl_ScopeDevice, gl_StorageSemanticsImage,
					 gl_SemanticsRelease);
}
