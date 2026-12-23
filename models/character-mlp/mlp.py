import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import random
from pathlib import Path

block_size = 3 # context width
hidden_dim = 100
batch_size = 32
iterations = 100_000

embedding_dim = 32 # optimal
input_dim = block_size * embedding_dim

weights_path = Path(__file__).resolve().parent / "mlp_weights.pt"
data_path = Path(__file__).resolve().parents[2] / "data" / "names.txt"

initial_lr = 0.2
final_lr = 0.01
decay_step = 40_000

rng = random.Random(44)

# small intial dataset
# words = ['emma', 'olivia', 'ava', 'isabella', 'sophia']
# real dataset of names
with open(data_path, "r", encoding="utf-8") as f:
    words = f.read().splitlines()

# remove duplicates
words = sorted(set(words))
rng.shuffle(words)

def split_dataset(data):
    n = len(data)
    train_end = (int)(0.8 * n)
    validation_end = (int)(0.9 * n)
    train_data = data[0:train_end]
    validation_data = data[train_end:validation_end]
    test_data = data[validation_end:]
    return train_data, validation_data, test_data

words_train, words_val, words_test = split_dataset(words)

# prevent intersections
assert set(words_train).isdisjoint(words_val)
assert set(words_train).isdisjoint(words_test)
assert set(words_val).isdisjoint(words_test)

g_weights = torch.Generator().manual_seed(42)
g_batches = torch.Generator().manual_seed(43)

def get_loss(logits, y):
    ex = logits.exp()
    probs = ex / ex.sum(1, keepdims=True)
    return -probs[torch.arange(len(y)), y].log().mean() 

def build_dataset(words, stoi):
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

    x = torch.tensor(x) # (transitions, context_width)
    y = torch.tensor(y) # (32,)

    return x, y

chars = sorted(list(set(''.join(words))))

stoi = { '.': 0 }
for i, ch in enumerate(chars):
    stoi[ch] = i + 1

itos = {}
for ch in stoi:
    n = stoi[ch]
    itos[n] = ch

char_count = len(stoi)

x_train, y_train = build_dataset(words_train, stoi)
x_val, y_val = build_dataset(words_val, stoi)
x_test, y_test = build_dataset(words_test, stoi)

# embedding vectors
c = torch.randn((char_count, embedding_dim), generator=g_weights, requires_grad=True) # (char_count, embedding_dim)

###########
# forward #
###########
# first hidden layer
w1 = torch.randn((input_dim, hidden_dim), generator=g_weights, requires_grad=True) # (input_dim, hidden_dim)
b1 = torch.randn(1, hidden_dim, generator=g_weights, requires_grad=True)      # (1, hidden_dim)

# second layer
w2 = torch.randn((hidden_dim, char_count), generator=g_weights, requires_grad=True) # (hidden_dim, char_count)
b2 = torch.randn(1, char_count, generator=g_weights, requires_grad=True)     # (1, char_count)

parameters = [c, w1, b1, w2, b2]

def evaluate(x, y):
    with torch.no_grad():
        emb = c[x]
        h = torch.tanh(emb.view(-1, input_dim) @ w1 + b1) 
        logits = h @ w2 + b2
        loss = F.cross_entropy(logits, y) 
        return loss
    
steps = []
train_losses = []
val_losses = []

best_loss = float('inf')
for step in range(1, iterations + 1):
    # minibatch construct
    ix = torch.randint(
        0,          # low end
        x_train.shape[0], # high end
        (batch_size,),      # number of items
        generator=g_batches
    )

    emb = c[x_train[ix]] # (batch_size, block_size, embedding_dim) 

    h = torch.tanh(emb.view(-1, input_dim) @ w1 + b1) # (32, hidden_dim)
    logits = h @ w2 + b2 # (batch_size, char_count)

    # loss = get_loss(logits, y)
    loss = F.cross_entropy(logits, y_train[ix]) # matrix of newly calculated logits vs indexes of correct values from STOI

    ############
    # backward #
    ############
    for p in parameters:
        p.grad = None

    loss.backward()

    # learning rate decay on later stages
    learning_rate = initial_lr if step <= decay_step else final_lr

    with torch.no_grad(): # required for in place operation
        for p in parameters:
            p -= learning_rate * p.grad # in place operation

        
    if step % 100 == 0:
        loss_train = evaluate(x_train, y_train)
        loss_val = evaluate(x_val, y_val)        
        val_losses.append(loss_val.item())
        train_losses.append(loss_train.item())
        steps.append(step)
        print(100 * step / iterations, "%", loss_train, loss_val)


        if best_loss > loss_val.item():
            best_loss = loss_val.item()
            torch.save({
                'c': c,
                'w1': w1,
                'b1': b1,
                'w2': w2,
                'b2': b2,
                'stoi': stoi,
                'itos': itos,
                'best_loss': best_loss,
                'best_step': step
            }, weights_path)

# full dataset loss
print("Best validation loss:", best_loss)

plt.plot(steps, train_losses, label='Train')
plt.plot(steps, val_losses, label='Validation')
plt.xlabel('Iterations')
plt.ylabel('Cross Entropy Loss')
plt.legend()
plt.grid()

# optimized table
checkpoint = torch.load(weights_path, weights_only=True)
c = checkpoint['c']
w1 = checkpoint['w1']
b1 = checkpoint['b1']
w2 = checkpoint['w2']
b2 = checkpoint['b2']

with torch.no_grad():
    w_pos1, w_pos2, w_pos3 = w1.split(embedding_dim, dim=0)
    table_pos1 = c @ w_pos1
    table_pos2 = c @ w_pos2
    table_pos3 = c @ w_pos3

def get_logits_optimized(x):
    with torch.no_grad():
        h = torch.tanh(
            table_pos1[x[:, 0]] +
            table_pos2[x[:, 1]] +
            table_pos3[x[:, 2]] +
            b1
        ) 
        return h @ w2 + b2

def evaluate_optimized(x, y):
    with torch.no_grad():
        logits = get_logits_optimized(x)
        loss = F.cross_entropy(logits, y)
        return loss

original_loss = evaluate(x_val, y_val)
optimized_loss = evaluate_optimized(x_val, y_val)

print("Original:", original_loss.item())
print("Optimized:", optimized_loss.item())
print("Difference:", abs(original_loss - optimized_loss).item())

print("Train:", evaluate(x_train, y_train).item())
print("Validation:", evaluate(x_val, y_val).item())
print("Test:", evaluate(x_test, y_test).item())

plt.show()