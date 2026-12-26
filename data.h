#ifndef DATA_H
#define DATA_H

#include <stdio.h>
#include <stdio.h>

// typedef struct {
//     // float (*ti)[MODEL_INPUT_COUNT];
//     // float (*to)[MODEL_OUTPUT_COUNT];
//     float **ti;
//     float **to;
//     size_t count;
//     size_t i_count;
//     size_t o_count;
// } Sample; // constuct this struct in main and pass it to d_inti();
//

typedef struct {
    size_t count;

    float **ti;
    size_t i_count;

    float **to;
    size_t o_count;

} Data;
float **alloc_mat(size_t rows, size_t cols) {
    float **m;
    m = malloc(rows * sizeof(*m));
    for (size_t i = 0; i < rows; ++i) {
        m[i] = malloc(cols * sizeof(**m));
    }
    return m;
}

Data d_alloc(size_t count, size_t i_count, size_t o_count) {
    Data d;
    d.count = count;
    d.i_count = i_count;
    d.o_count = o_count;

    d.ti = alloc_mat(d.count, d.i_count);
    d.to = alloc_mat(d.count, d.o_count);

    return d;
}


void d_print(Data d) {
    for (size_t i = 0; i < d.count; ++i) {
        printf("-----Input-----\n");
        for (size_t j = 0; j < d.i_count; ++j) {
            printf("%.0f ", d.ti[i][j]);
        }
        printf("\n-----Output-----\n");
        for (size_t j = 0; j < d.o_count; ++j) {
            printf("%.0f ", d.to[i][j]);
        }
        printf("\n");
    }
}

#endif // DATA_H
