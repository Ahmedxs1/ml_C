#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../data.h"

int main () 
{

    size_t d_count = 60000;

    size_t i_count = 28*28;
    size_t o_count = 10;

    float (*ti)[i_count] = calloc(d_count, sizeof(*ti));
    float (*to)[o_count] = calloc(d_count, sizeof(*to));

    if (!ti || !to) {
        perror("calloc");
        free(ti);
        free(to);
        return 1;
    }

    const char *file_name = "mnist_train.csv";

    FILE* f = fopen(file_name, "r");
    if (!f) {
        free(ti);
        free(to);
        return 1;
    }

    size_t i = 0;

    char line[4096];
    while (fgets(line, sizeof(line), f)) {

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
   Data d = d_init(d_count, 28*28, 10, ti, to);
   d_print(d);



    free(ti);
    free(to);
    return 0;
}
