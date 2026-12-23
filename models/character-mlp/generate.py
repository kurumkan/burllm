import torch
import torch.nn.functional as F
from pathlib import Path

weights_path = Path(__file__).resolve().parent / "mlp_weights.pt"
checkpoint = torch.load(weights_path, weights_only=True)

c = checkpoint['c']
w1 = checkpoint['w1']
b1 = checkpoint['b1']
w2 = checkpoint['w2']
b2 = checkpoint['b2']
stoi = checkpoint['stoi']
itos = checkpoint['itos']
embedding_dim = c.shape[1]
block_size = w1.shape[0] // embedding_dim
g_sampling = torch.Generator().manual_seed(42)

# optimized table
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

# - T < 1 — усиливаешь предпочтения модели.
# - T = 1 — сохраняешь исходное распределение.
# - T > 1 — увеличиваешь разнообразие.
for temperature in [0.2, 0.5, 0.7, 1.0, 1.5, 2.0]:
    print(f"\nTemperature = {temperature}")
    g_sampling = torch.Generator().manual_seed(42)

    for i in range(20):
        current_char = '.'
        generated_word = [current_char]
        context = [0] * block_size

        with torch.no_grad():    
            for _ in range(30):
                current_char_index = stoi[current_char]
                context = context[1:] + [current_char_index]
                x = torch.tensor([context])
                logits = get_logits_optimized(x)
                probs = F.softmax(logits / temperature, dim=1) # temperature sampling
                next_index = torch.multinomial(probs, num_samples=1, generator=g_sampling).item()
                prediction = itos[next_index]
                generated_word.append(prediction)

                if prediction == '.':
                    break

                current_char = prediction

            print(''.join(generated_word))              

