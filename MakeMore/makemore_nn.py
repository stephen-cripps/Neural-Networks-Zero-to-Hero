## Makemore backed by a Neural Net
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from visualiser import visualise

## Create Training set of bigrams (x,y) where x is input(first letter) and y is output (second letter)
words = open('names.txt', 'r').read().splitlines();
chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i: s for s, i in stoi.items()}

xs,ys=[],[]

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip (chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)
       
## Tesnor representation of inputs and outputs 
xs=torch.tensor(xs)
ys=torch.tensor(ys)
num_bigrams = xs.nelement()
        
## Randomly initialise 27 neuron's weights - each neuron has 27 inputs. 
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27,27), generator=g, requires_grad=True)

# ## Using one-hot representation of the input and random weights, we create a probability matrix like in makemore.py
# x_encoded = F.one_hot(xs, num_classes=27).float()
# logits = x_encoded @ W 
# counts = logits.exp()
# probabilities = counts / counts.sum(1, keepdims = True)

# ## Break down how we process the first example '.emma.'
# nlls = torch.zeros(5)
# for i in range(5):
#   x = xs[i].item()
#   y = ys[i].item()
#   print('-----------')
#   print(f'Bigram example {i+1}: {itos[x]}{itos[y]} (indexes [{x}, {y}])')
#   print(f'Input to the neural Net: {x}')
#   print(f'Output probabilities to the neural Net: {probabilities[i]}')
#   print(f'Label (actual next char): {y}')
#   p = probabilities[i, y]
#   print(f'Probability of label: {p.item()}')
#   nll = -torch.log(p)
#   print(f'Negative Log Likelihood: {nll.item()}')
#   nlls[i] = nll
  
# print('=================')
# print(f'Loss (average NLL) {nlls.mean().item()}')

## Train the network
for k in range(300):
  ## Forward Pass
  x_encoded = F.one_hot(xs, num_classes=27).float()
  logits = x_encoded @ W 
  counts = logits.exp()
  probabilities = counts / counts.sum(1, keepdims = True)
  loss = -probabilities[torch.arange(num_bigrams), ys].log().mean()
  
  ## Back Pass
  W.grad = None # Pytorch way of setting gradient to Zero
  loss.backward()
  
  ## Update
  W.data += -50*W.grad
    
print (k, loss.data)

## Generate some names!

for i in range(5):
  out=[]
  ix=0
  while True:
    xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
    logits = xenc @ W
    counts = logits.exp()
    p = counts / counts.sum(1, keepdims= True)
    
    ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    out.append(itos[ix])
    if(ix == 0):
      break
  
  print(''.join(out))