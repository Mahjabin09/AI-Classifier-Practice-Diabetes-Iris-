import csv
import random
import math

#  dataset
def load_dataset(filename):
    dataset = []
    with open(filename, 'r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header
        for row in reader:
            features = list(map(float, row[:8]))  # 8 features
            target = float(row[8])                
            dataset.append((features, target))
    return dataset

# Split into train, validation, and test sets(70%,15%,15%):
def split_dataset(dataset):
    train_set=[]
    val_set=[]
    test_set = []
    for sample in dataset:
        r = random.random()
        if 0 <= r <= 0.7:
            train_set.append(sample)
        elif r <= 0.85:
            val_set.append(sample)
        else:
            test_set.append(sample)
    return train_set, val_set, test_set

# Euclidean distance
def euclidean_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

#  k nearest neighbors
def get_k_neighbors(train_set, test_sample, k):
    distances = []
    for train_sample in train_set:
        dist = euclidean_distance(test_sample[0], train_sample[0])
        distances.append((train_sample, dist))
    distances.sort(key=lambda x: x[1])
    neighbors = distances[:k]
    return neighbors

# Predict target value by averaging neighbors
def predict_value(neighbors):
    total = sum([neighbor[0][1] for neighbor in neighbors])
    return total / len(neighbors)

# Compute Mean Squared Error
def mean_squared_error(dataset, train_set, k):
    total_error = 0
    for sample in dataset:
        neighbors = get_k_neighbors(train_set, sample, k)
        predicted = predict_value(neighbors)
        error = (sample[1] - predicted) ** 2
        total_error += error
    mse = total_error / len(dataset)
    return mse

# Compute accuracy as % of predictions within 25% error margin
def evaluate_accuracy(dataset, train_set, k):
    correct = 0
    for sample in dataset:
        neighbors = get_k_neighbors(train_set, sample, k)
        predicted = predict_value(neighbors)
        true_value = sample[1]
        if true_value == 0:
            continue
        error_percent = abs(predicted - true_value) / true_value
        if error_percent <= 0.25:
            correct += 1
    return (correct / len(dataset)) * 100

# Main function
def main():
    filename = "C:\Users\SHAN-PC\Downloads\archive"
    dataset = load_dataset(filename)
    train_set, val_set, test_set = split_dataset(dataset)

    print(f"Train size: {len(train_set)}")
    print(f"Validation size: {len(val_set)}")
    print(f"Test size: {len(test_set)}\n")

    ks = [1, 3, 5, 10, 15]
    best_k = ks[0]
    best_accuracy = 0.0
    results = []

    for k in ks:
        acc = evaluate_accuracy(val_set, train_set, k)
        mse = mean_squared_error(val_set, train_set, k)
        results.append((k, acc, mse))
        if acc > best_accuracy:
            best_accuracy = acc
            best_k = k

    test_acc = evaluate_accuracy(test_set, train_set, best_k)
    test_mse = mean_squared_error(test_set, train_set, best_k)

    print("*** Validation Accuracy Table ***")
    print(f"{'k':<5}{'Validation Accuracy (%)':>25}")
    print("-" * 30)
    for k, acc, _ in results:
        print(f"{k:<5}{acc:>25.2f}")
    print("-" * 30)

    print(f"Best k (chosen by validation): {best_k} with {best_accuracy:.2f}% validation accuracy")
    print(f"Test set accuracy using k={best_k}: {test_acc:.2f}%")

if __name__ == "__main__":
    main()