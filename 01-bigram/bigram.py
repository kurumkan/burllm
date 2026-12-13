from collections import Counter
import torch

words = [
    "anna",
    "ana",
    "bob"
]
words = [f".{w}." for w in words]
word = words[0]

# count pair occurence
counts = Counter()
for word in words:
    pairs = zip(word, word[1:])
    counts.update(pairs)

# string to int
stoi = {}

i = 0
for word in words:
    for ch in word:
        if ch in stoi:
            continue
        stoi[ch] = i
        i += 1

char_count = len(stoi)

# int to string
itos = {}
for ch in stoi:
    n = stoi[ch]
    itos[n] = ch

# how often one char comes after another
count_matrix = torch.zeros((char_count, char_count), dtype=torch.int32)
for i in range(len(count_matrix)):
    for j in range(len(count_matrix[i])):
        first_char = itos[i]
        second_char = itos[j]
        occurence = counts[(first_char, second_char)]
        count_matrix[i, j] = occurence

# probability of char occuring after another char
prob_matrix = count_matrix.float()
for i, row in enumerate(prob_matrix):    
    prob_matrix[i] = row / row.sum()
    