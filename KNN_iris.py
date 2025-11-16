import csv
import random
import math
from collections import Counter

# dataset loading:
def load_dataset(filename):
    dataset = []
    with open(filename, 'r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header
        for row in reader:
            features = list(map(float, row[:4])) 
            label = row[4]
            dataset.append((features, label))
    return dataset
# Split into training, validation, test sets (70%,15%,15%):
def split_dataset(dataset):
    train_set = []
    val_set = []
    test_set = []
    for sample in dataset:
        r = random.random()
        if r <= 0.7:
            train_set.append(sample)
        elif r <= 0.85:
            val_set.append(sample)
        else:
            test_set.append(sample)
    return train_set, val_set, test_set

# Euclidean distance
def euclidean_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

# k nearest neighbors
def get_neighbors(train_set, val_sample, k):
    distances = []
    for train_sample in train_set:
        dist = euclidean_distance(val_sample[0], train_sample[0])
        distances.append((train_sample, dist))
    distances.sort(key=lambda x: x[1])
    neighbors = distances[:k]
    return [neighbor[0][1] for neighbor in neighbors]

# Prediction 
def predict_class(neighbors):
    count = Counter(neighbors)
    return count.most_common(1)[0][0]

#  accuracy percentage
def evaluate_accuracy(dataset, train_set, k):
    correct = 0
    for sample in dataset:
        neighbors = get_neighbors(train_set, sample, k)
        predicted = predict_class(neighbors)
        if predicted == sample[1]:
            correct += 1
    return (correct / len(dataset)) * 100

# Main 
def main():
    filename = "C:\Users\SHAN-PC\Downloads\archive\IRIS.csv"
    dataset = load_dataset(filename)
    train_set, val_set, test_set = split_dataset(dataset)

    print(f"Training samples: {len(train_set)}")
    print(f"Validation samples: {len(val_set)}")
    print(f"Test samples: {len(test_set)}\n")

    best_k = 1
    best_val_accuracy = 0
    results = []

    for k in [1, 3, 5, 10, 15]:
        acc = evaluate_accuracy(val_set, train_set, k)
        results.append((k, acc))
        if acc > best_val_accuracy:
            best_val_accuracy = acc
            best_k = k

    test_accuracy = evaluate_accuracy(test_set, train_set, best_k)

    # Print validation results table0 
    print("\n=== Validation Accuracy Table ===")
    print("{:<10} {:<20}".format("K", "Validation Accuracy"))
    print("-" * 30)
    for k, acc in results:
        print("{:<10} {:.2f}%".format(k, acc))
    print("-" * 30)
    print("Best K: {} → Validation Accuracy: {:.2f}%".format(best_k, best_val_accuracy))
    print("Best K: {} → Test Accuracy: {:.2f}%".format(best_k,test_accuracy ))


if __name__ == "__main__":
    main()
