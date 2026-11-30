#version 460
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_float_e4m3 : require

layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) readonly buffer Inputs {
    uint inputs[];
};
layout(set = 0, binding = 1, std430) writeonly buffer Output {
    float output_values[];
};

void main() {
    coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a;
    coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> sum =
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    // Each uint holds four FP8 elements, so one 16-element row occupies four words.
    coopMatLoad(a, inputs, 0, 4, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(b, inputs, 64, 4, gl_CooperativeMatrixLayoutRowMajor);
    sum = coopMatMulAdd(a, b, sum);
    coopMatStore(sum, output_values, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
}
