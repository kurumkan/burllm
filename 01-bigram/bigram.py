from collections import Counter
import torch

words = [
    "anna",
    "ana",
    "bob"
]
words = [f".{w}." for w in words]

g = torch.Generator()
g.manual_seed(42)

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
prob_matrix = prob_matrix / prob_matrix.sum(dim=1, keepdim=True)

for i in range(30):
    current_char = '.'
    generated_word = [current_char]
    while True:
        current_index = stoi[current_char]
        # sampling - get random set based on probability
        prediction_index = torch.multinomial(
            prob_matrix[current_index],
            num_samples=1, # 1 output needed
            replacement=True, # char can be reused
            generator=g       # random seed  
        )    
        prediction_char = itos[prediction_index.item()]
        generated_word.append(prediction_char)
        if prediction_char == '.':
            break

        current_char = prediction_char
        
    print(''.join(generated_word))

