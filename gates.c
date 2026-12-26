#include <stdlib.h>
#include <time.h>
#include <stdio.h>

#include "data.h"

#define ML_IMPLEMENTATION
#include "ml.h"


#define MODEL_INPUT_COUNT 2
#define MODEL_OUTPUT_COUNT 1
#define TD_COUNT 4

#define TAINING_ITERATIONS (100*1000)

typedef struct {
    float (*ti)[MODEL_INPUT_COUNT];
    float (*to)[MODEL_OUTPUT_COUNT];
    size_t count;
} Sample;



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

int main () 
{
    Sample s;
    s.ti = xor_ti;
    s.to = xor_to;
    s.count = TD_COUNT;

    size_t arch[] = {MODEL_INPUT_COUNT, 3,MODEL_OUTPUT_COUNT};
    Model m = m_init(arch, sizeof(arch)/sizeof(*arch));

    Data d = d_init(TD_COUNT, MODEL_INPUT_COUNT, MODEL_OUTPUT_COUNT, s.ti, s.to);


    float loss = m_loss(m, d);
    printf("loss = %f\n", loss);

    for (size_t i = 0; i < TAINING_ITERATIONS; ++i) {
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
