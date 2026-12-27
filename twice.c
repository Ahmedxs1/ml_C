
#define ML_IMPLEMENTATION
#include "ml.h"

#include "data.h"

Data d_init();

int main () {
    Data d = d_init();

    float eps = 1e-3;
    float rate = 1e-3;
    size_t arch[] = {d.i_count, d.o_count};
    Model m = m_init(arch, sizeof(arch)/sizeof(*arch), eps, rate);

    for (size_t i = 0; i < 10*1000; ++i) {
        g_loss(m, d);
        m_apply_gradient(m);
    }

    float input[][1] = {
        {1},
        {2},
        {3},
        {4},
        {6},
    };
    size_t input_count = sizeof(input) / sizeof(*input);
    printf("Model testing, w = %f .. b = %f\n", m.ls[1].ws[0], m.ls[1].ns[0].bias);
    for (size_t i = 0; i < input_count; ++i) {
        printf("%f => %f\n", input[i][0], m_predict(m, input[i]));
    }
    

    return 0;
}

Data d_init() {
    size_t count = 5;
    size_t i_count = 1;
    size_t o_count = 1;
    Data d = d_alloc(count, i_count, o_count);

    for (size_t i = 0; i < d.count; ++i) {
        for (size_t j = 0; j < d.i_count; ++j) {
            d.ti[i][j] = i;
        }
        for (size_t j = 0; j < d.o_count; ++j) {
            d.to[i][j] = i*2;
        }
    }

    return d;
}
