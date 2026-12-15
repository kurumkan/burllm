import torch

# T = unituque tokens count(char count in this case)
# I - number of tokens in input and output sets
words = ["anna", "ana", "bob"]
words = [f".{w}." for w in words]

g = torch.Generator()
g.manual_seed(42)

learning_rate = 1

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

xs = []
ys = []

for word in words:
    pairs = zip(word, word[1:])
    for p in pairs:
        xs.append(stoi[p[0]])    
        ys.append(stoi[p[1]])

# tensor of inputs
xs = torch.tensor(xs) # (I, )
# tensor of outputs
ys = torch.tensor(ys) # (I, )

# matrix of inputs - row is letter in word, col is a letter position in stoi
xenc = torch.nn.functional.one_hot(xs, num_classes=char_count).float() # (I, T)

# weigths matrix
weigths = torch.randn((char_count, char_count), requires_grad=True, generator=g) # (T, T)

def get_loss(probs):
    total_loss = 0

    for i in range(len(ys)):
        correct_char_index = ys[i]
        probability = probs[i, correct_char_index]
        loss = -torch.log(probability)
        total_loss += loss

    return total_loss / len(ys)

epochs = 5000

for i in range(epochs):
    # forward
    logits = xenc @ weigths
    # manual way
    # counts = logits.exp()
    # probs = counts / counts.sum(
    #     dim=1,
    #     keepdim=True
    # )
    # proper way
    probs = torch.softmax(logits, dim=1)
    # loss = get_loss(probs)
    loss = -probs[torch.arange(len(ys)), ys].log().mean()
    weigths.grad = None
    loss.backward()
    with torch.no_grad():
        weigths -= learning_rate * weigths.grad

    if i % 100 == 0 or i == epochs - 1:
        print(f"Epoch {i}: {loss.item():.4f}")

print(torch.softmax(weigths, dim=1))

