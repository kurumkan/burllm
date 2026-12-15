import torch

# T = unituque tokens count(char count in this case)
# I - number of tokens in input and output sets

with open('./data/names.txt', 'r', encoding='utf-8') as f:
    words = f.read().splitlines()

# words = ["anna", "ana", "bob"]

words = [f".{w}." for w in words]

g = torch.Generator()
g.manual_seed(42)

learning_rate = 50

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

# weights matrix
weights = torch.randn((char_count, char_count), requires_grad=True, generator=g) # (T, T)

def get_loss(probs):
    total_loss = 0

    for i in range(len(ys)):
        # punish for low probability for correct output token
        correct_char_index = ys[i]
        probability = probs[i, correct_char_index]
        loss = -torch.log(probability)
        total_loss += loss

    return total_loss / len(ys)

epochs = 500

for i in range(epochs):
    # forward
    logits = xenc @ weights # (I, T)
    # manual way
    # counts = logits.exp()
    # probs = counts / counts.sum(
    #     dim=1,
    #     keepdim=True
    # )
    # proper way
    probs = torch.softmax(logits, dim=1) # (I, T)
    # prediction_loss = get_loss(probs)
    prediction_loss = -probs[torch.arange(len(ys)), ys].log().mean()
    # L2 regularized loss
    loss = prediction_loss + 0.01 * (weights ** 2).mean()

    weights.grad = None
    loss.backward()
    with torch.no_grad():
        weights -= learning_rate * weights.grad

    if i % 100 == 0 or i == epochs - 1:
        print(f"Epoch {i}: {loss.item():.4f}")


# generating new words
for i in range(30):
    current_char = '.'
    generated_word = [current_char]
    while True:
        current_index = torch.tensor([stoi[current_char]])
        current_index_index_oh = torch.nn.functional.one_hot(current_index, num_classes=char_count).float() # (1, T)
        with torch.no_grad():
            logits = current_index_index_oh @ weights # (1, T)
            probs = torch.softmax(logits, dim=1) # (1, T)

            # sampling - get random set based on probability
            prediction_index = torch.multinomial(
                probs,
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


