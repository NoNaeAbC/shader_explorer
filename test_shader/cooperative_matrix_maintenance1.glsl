#version 460
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_cooperative_matrix_maintenance1 : require

layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) buffer Values {
    float values[];
};

float addCoordinate(const in uint row, const in uint col, const in float value) {
    return value + float(row + col);
}

void main() {
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matrix;
    coopMatLoad(matrix, values, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
    coopMatPerElementEXT(matrix, matrix, addCoordinate);
    coopMatStore(matrix, values, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
}
