#include <stdlib.h>
#include <time.h>
#include <stdio.h>
#include <string.h>

#define ML_IMPLEMENTATION
#include "ml.h"

#include "data.h"

#define MODEL_INPUT_COUNT (28*28) 
#define MODEL_OUTPUT_COUNT 10 
#define TD_COUNT 10 // max = 60 000 
#define TRAINING_ITERATIONS (30)

#define EPS (1e-1)
#define RATE (1e-1)


// TODO: implement gradiant_descent & back_propagation


Data d_init(bool *err);

int main ()
{
    srand(time(0));

    bool err;
    Data d = d_init(&err);
    if (err) {
        return 1;
    }


    size_t arch[] = {d.i_count, 6, 6, d.o_count};
    size_t layer_count = sizeof(arch) / sizeof(*arch);
    Model m = m_init(arch, layer_count, EPS, RATE);


    float loss = m_loss(m, d);
    printf("loss = %f\n", loss);
    
    for (size_t i = 0; i < TRAINING_ITERATIONS; ++i) { 
        printf("iteration %zu %.2f\%\n", i, (i/(float)TRAINING_ITERATIONS)*100);
        g_loss(m, d);
        m_apply_gradient(m);
    }

    // m_print(m);

    loss = m_loss(m, d);
    printf("loss = %f\n", loss);
 

    return 0;
}


Data d_init(bool *err){
    Data d = d_alloc(TD_COUNT, MODEL_INPUT_COUNT, MODEL_OUTPUT_COUNT);
    *err = false;

    const char *file_name = "./dataset/mnist_train.csv";
    FILE* f = fopen(file_name, "r");
    if (!f) {
        *err = true;
        return d;
    }
    size_t i = 0;
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        if (i >= d.count) {
            break;
        }

        char *token = strtok(line, ",");

        int label = atoi(token);


        for (size_t j = 0; j < d.o_count; ++j) {
            d.to[i][j] = 0.0f;
        }
        d.to[i][label] = 1.0f;

        for (size_t j = 0; j < d.i_count; ++j) {
            token = strtok(NULL, ",");

            d.ti[i][j] = atoi(token) / 255.0f;
        }
        i++;
    }


    fclose(f);
    return d;
}
