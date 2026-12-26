#include <stdlib.h>
#include <time.h>
#include <stdio.h>
#include <string.h>

#define ML_IMPLEMENTATION
#include "ml.h"

#include "data.h"

#define SAMPLE_MAX 60000
#define SAMPLE_COUNT 10
#define LEAR_LOOP_COUNT (100)



Data construct_data_from_file(bool *err);


int main ()
{
    srand(time(0));

    bool err;
    Data d = construct_data_from_file(&err);
    if (err) {
        return 1;
    }


    size_t arch[] = {d.i_count, 6, 6, d.o_count};
    size_t layer_count = sizeof(arch) / sizeof(*arch);
    Model m = m_init(arch, layer_count);


    float loss = m_loss(m, d);
    printf("loss = %f\n", loss);
    
    for (size_t i = 0; i < LEAR_LOOP_COUNT; ++i) { 

        printf("iteration %zu %.2f\%\n", i, (i/(float)LEAR_LOOP_COUNT)*100);

        g_loss(m, d);
        m_apply_gradient(m);
        // if (i % 100 == 0) {
        // }
    }

    loss = m_loss(m, d);
    printf("loss = %f\n", loss);
 



    m_print(m);

    return 0;
}


Data construct_data_from_file(bool *err){
    Data d;
    *err = false;

    size_t d_count = SAMPLE_COUNT;

    size_t i_count = 28*28;
    size_t o_count = 10;

    float (*ti)[i_count] = calloc(d_count, sizeof(*ti));
    float (*to)[o_count] = calloc(d_count, sizeof(*to));

    if (!ti || !to) {
        perror("calloc");
        free(ti);
        free(to);
        *err = true;
        return d;
    }

    const char *file_name = "./dataset/mnist_train.csv";

    FILE* f = fopen(file_name, "r");
    if (!f) {
        free(ti);
        free(to);
        *err = true;
        return d;
    }

    size_t i = 0;

    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        if (i >= SAMPLE_COUNT) {
            break;
        }

        char *token = strtok(line, ",");

        int label = atoi(token);


        to[i][label] = 1.0f;

        for (size_t j = 0; j < i_count; ++j) {
            token = strtok(NULL, ",");

            ti[i][j] = atoi(token) / 255.0f;
        }
        i++;
    }


   // Data d_init(size_t count, size_t i_count, size_t o_count, float ti[][i_count], float to[][o_count]);
   d = d_init(d_count, 28*28, 10, ti, to);
   // d_print(d);

    fclose(f);
    free(ti);
    free(to);
    return d;
}
