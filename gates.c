#include <stdlib.h>
#include <time.h>
#include <stdio.h>

#define MODEL_INPUT_COUNT 2
#define MODEL_OUTPUT_COUNT 1
#define TD_COUNT 4
#define TRAINING_ITERATIONS (100*1000)

#define EPS (1e-1)
#define RATE (1e-1)



#include "data.h"

#define ML_IMPLEMENTATION
#include "ml.h"

Data d_init();
                                                 
int main () 
{
    Data d = d_init();

    size_t arch[] = {d.i_count, 3, d.o_count};
    Model m = m_init(arch, sizeof(arch)/sizeof(*arch), EPS, RATE);


    float loss = m_loss(m, d);
    printf("loss = %f\n", loss);

    for (size_t i = 0; i < TRAINING_ITERATIONS; ++i) {
        g_loss(m, d);
        m_apply_gradient(m);
    }

    loss = m_loss(m, d);
    printf("loss = %f\n", loss);


    for (size_t x = 0; x < 2; ++x) {
        for (size_t y = 0; y < 2; ++y) {
            float input[2] = {x, y};
            printf("%zu ^ %zu = %f\n",x, y, m_predict(m, input));
        }
    }


    return 0;
}





Data d_init() {
    float xor_ti[][MODEL_INPUT_COUNT] = {
        {0, 0},
        {0, 1},
        {1, 0},
        {1, 1},
    };


    float xor_to[][MODEL_OUTPUT_COUNT] = {
        {0},
        {1},
        {1},
        {0},
    };

    Data d = d_alloc(TD_COUNT, MODEL_INPUT_COUNT, MODEL_OUTPUT_COUNT);

    for (size_t i = 0; i < d.count; ++i) {
        for (size_t j = 0; j < d.i_count; ++j) {
            d.ti[i][j] = xor_ti[i][j];
        }
        for (size_t j = 0; j < d.o_count; ++j) {
            d.to[i][j] = xor_to[i][j];
        }
    }
    return d;

}
