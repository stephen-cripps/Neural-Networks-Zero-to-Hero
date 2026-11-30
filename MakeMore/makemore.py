## A Version of Makemore Using Basic Probabilities

import torch
from visualiser import visualise

words = open('names.txt', 'r').read().splitlines();

## Initialise empty array
N = torch.zeros((27,27), dtype = torch.int32)

## Get sorted list of all characters used
chars = sorted(list(set(''.join(words))))
## Create mapping of char to int
stoi = {s:i+1 for i,s in enumerate(chars)}

## Add special character for start/end of words
stoi['.'] = 0

## Create mapping from int to char
itos = {i: s for s, i in stoi.items()}


## Populate array of pairs of letters found in words
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip (chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]

        N[ix1, ix2] += 1

## Create probability array of bigrams - add one to every count so we don't deal with 0s and infinities
P = (N+1).float()
P /= P.sum(1, keepdims=True) # Normalise rows

## Create deterministic seed for reproducability
g = torch.Generator().manual_seed(2147483647)

ix = 0

for i in range(5):
    out = []
    while True:
        ## Create normalised probability distribution of row ix (the previously selected letter)
        p = P[ix]

        ## Deterministically select next letter
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()

        ## If end token hit
        if ix == 0: 
            break;
        
        out.append(itos[ix])

    print(''.join(out))


# ### Looking at likelihood - a measure of quality of the dataset
# ## Cumulative measure of the likelihood (logged to make the numbers more sensible)
# log_likelihood = 0.0
# n=0

# for w in words:
#     chs = ['.'] + list(w) + ['.']
#     for ch1, ch2 in zip (chs, chs[1:]):
#         ix1 = stoi[ch1]
#         ix2 = stoi[ch2]
        
#         ## Probability of the current bigram
#         prob = P[ix1, ix2]
#         logProb = torch.log(prob)
        
#         log_likelihood += logProb
#         n += 1
        
# print(f'{log_likelihood=}')

# ## Take the negative log likely hood as by convention lower number is better
# nll = -log_likelihood
# print(f'{nll=}')
# ## Average Negative Log Likelihood is what we want to use as our loss function
# avg_nll = nll/n
# print(f'{avg_nll=}')

# ## Our training goal is to maximise the likelihood off the data wrt the model parameters
# ## I.E. Our likelihood should be high for our training set as we know they are valid names