import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# real set of names
# with open('./data/names.txt', 'r', encoding='utf-8') as f:
#     words = f.read().splitlines()

words = ['emma', 'olivia', 'ava', 'isabella', 'sophia']

g = torch.Generator()
g.manual_seed(42)

block_size = 3

chars = sorted(list(set(''.join(words))))

# string to int
stoi = { '.': 0 }
for i, ch in enumerate(chars):
    stoi[ch] = i + 1

char_count = len(stoi)

# int to string
itos = {}
for ch in stoi:
    n = stoi[ch]
    itos[n] = ch

x = []
y = []

# sliding window
for w in words:
    context = [0] * block_size
    for ch in w + '.':
        index = stoi[ch] 
        x.append(context)
        y.append(index)
        context = context[1:] + [index] # remove 1 from left and append 1 to right

x = torch.tensor(x)
y = torch.tensor(y)

# embedding vectors
c = torch.randn((char_count, 2), generator=g) # (12, 2)
emb = c[x] # (32, 3, 2)

# forward

# first hidden layer
w1 = torch.randn((6, 100), generator=g) # (6, 100)
b1 = torch.randn(1, 100, generator=g)      # (1, 100)
h = torch.tanh(emb.view(-1, 6) @ w1 + b1) # (32, 100)

# second layer
w2 = torch.randn((100, 27), generator=g) # (100, 27)
b2 = torch.randn(1, 27, generator=g)     # (1, 27)
logits = h @ w2 + b2 # (32, 7)

# ex = logits.exp()
# probs = ex / ex.sum(1, keepdims=True) # (32, 27)
# loss = -probs[torch.arange(32), y].log().mean() # manually

loss = F.cross_entropy(logits, y)


# backward pass