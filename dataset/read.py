import csv

with open("mnist_train.csv", "r") as f:
    reader = csv.reader(f)

    for row in reader:
        label = int(row[0])
        pixels = [int(p) for p in row[1:]]

        print("Label:", label)
        print("Pixels:", pixels)
        # break
