"""
Title: Optimization of Machine Learning Model Parameters using Genetic Algorithm
Aim: To optimize the hyperparameters of a Decision Tree Classifier using Genetic Algorithm (GA)
     and demonstrate its ability to improve model performance over generations.
"""

import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

# -----------------------------
# Step 1: Load Dataset
# ----------------------------iri-
data = load_iris()
X, y = data.data, data.target

# -----------------------------
# Step 2: Genetic Algorithm Setup
# -----------------------------
POP_SIZE = 20       # Number of individuals
N_GENERATIONS = 15  # Number of generations
MUTATION_RATE = 0.2 # Probability of mutation

# Chromosome representation: [max_depth, min_samples_split]
def create_chromosome():
    return [random.randint(1, 20), random.randint(2, 10)]

# -----------------------------
# Step 3: Fitness Function
# -----------------------------
def fitness(chromosome):
    """Compute mean cross-validation accuracy for given hyperparameters."""
    max_depth, min_samples_split = chromosome
    model = DecisionTreeClassifier(max_depth=max_depth,
                                   min_samples_split=min_samples_split)
    scores = cross_val_score(model, X, y, cv=5)
    return scores.mean()

# -----------------------------
# Step 4: Selection
# -----------------------------
def selection(population, fitnesses):
    """Select the top 2 fittest individuals."""
    idx = np.argsort(fitnesses)[-2:]
    return [population[idx[0]], population[idx[1]]]

# -----------------------------
# Step 5: Crossover
# -----------------------------
def crossover(parent1, parent2):
    """Perform single-point crossover."""
    point = random.randint(0, len(parent1) - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2

# -----------------------------
# Step 6: Mutation
# -----------------------------
def mutate(chromosome):
    """Randomly mutate genes with a given probability."""
    if random.random() < MUTATION_RATE:
        chromosome[0] = random.randint(1, 20)
    if random.random() < MUTATION_RATE:
        chromosome[1] = random.randint(2, 10)
    return chromosome

# -----------------------------
# Step 7: Initialize Population
# -----------------------------
population = [create_chromosome() for _ in range(POP_SIZE)]

best_scores = []
best_overall = None
best_fitness_overall = 0

# -----------------------------
# Step 8: GA Evolution Loop (with elitism)
# -----------------------------
for gen in range(N_GENERATIONS):
    fitnesses = [fitness(chromo) for chromo in population]
    best_idx = np.argmax(fitnesses)
    best_fitness = fitnesses[best_idx]
    best_scores.append(best_fitness)

    # Update global best (elitism)
    if best_fitness > best_fitness_overall:
        best_fitness_overall = best_fitness
        best_overall = population[best_idx].copy()

    print(f"Generation {gen+1}/{N_GENERATIONS} - Best Accuracy: {best_fitness:.4f}")

    # Selection
    parents = selection(population, fitnesses)

    # Create new generation
    new_population = []
    new_population.append(best_overall.copy())  # Keep elite individual

    # Generate offspring
    for _ in range((POP_SIZE - 1) // 2):  # minus one for elite
        child1, child2 = crossover(parents[0], parents[1])
        new_population.append(mutate(child1))
        new_population.append(mutate(child2))

    population = new_population

# -----------------------------
# Step 9: Display Best Result
# -----------------------------
print("\nBest Hyperparameters Found:")
print(f"  max_depth = {best_overall[0]}")
print(f"  min_samples_split = {best_overall[1]}")
print(f"Best Accuracy = {best_fitness_overall:.4f}")

# -----------------------------
# Step 10: Plot GA Progress
# -----------------------------
plt.plot(range(1, N_GENERATIONS + 1), best_scores, marker='o')
plt.title("GA Optimization Progress")
plt.xlabel("Generation")
plt.ylabel("Best Accuracy")
plt.grid(True)
plt.show()
