#ifndef DATA_H
#define DATA_H

typedef struct {
    size_t count;

    float **ti;
    size_t i_count;

    float **to;
    size_t o_count;

} Data;

Data d_init(size_t count, size_t i_count, size_t o_count, float ti[][i_count], float to[][o_count]) {
    Data d;

    d.count = count;
    d.i_count = i_count;
    d.o_count = o_count;

    d.ti = malloc(d.count * sizeof(*d.ti));
    d.to = malloc(d.count * sizeof(*d.to));

    for (size_t i = 0; i < d.count; ++i) {

        d.ti[i] = calloc(d.i_count, sizeof(*d.ti[i]));
        for (size_t j = 0; j < d.i_count; ++j) {
            d.ti[i][j] = ti[i][j];
        }

        d.to[i] = calloc(d.o_count, sizeof(*d.to[i]));
        for (size_t j = 0; j < d.o_count; ++j) {
            d.to[i][j] = to[i][j];
        }
 
    }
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
