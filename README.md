# mixture-of-experts-lm

A small language model in which every token is sent to two of eight feed-forward "experts" by a learned router, next
to the ordinary dense model it replaces. Written from scratch in PyTorch, tokenizer included, and trained on
TinyStories to answer the questions a mixture of experts raises: does it buy quality for the same work per token, what
does the load-balancing loss do, and what does the router end up routing by?

Sending each token to two of eight experts beat the dense model that does the same work per token (validation loss
1.468 against 1.519), but on this laptop it trained a third slower and held three times the parameters. Without the
router's two extra losses, 15 of the 48 experts were left almost idle and about half of the gain was lost. The router
learned to route mostly by the word itself.

## Results

![Learning curves, validation loss, and each expert's share of tokens with and without balancing](docs/overview.png)

Five models, each trained once for 4,000 steps on the same 65.5 million tokens in the same order, and scored on
384,000 tokens of the validation stories (1,500 windows of 256).

| Model | Parameters | Used per token | Validation loss | Perplexity | Training (tokens/s) | Forward pass (tokens/s) |
|---|---|---|---|---|---|---|
| Dense | 5.8M | 5.8M | 1.571 | 4.81 | 30k | 106k |
| Dense, feed-forward twice as wide | 9.0M | 9.0M | 1.519 | 4.57 | 25k | 85k |
| 8 experts, 1 per token | 28.0M | 5.8M | 1.523 | 4.59 | 21k | 46k |
| 8 experts, 2 per token | 28.0M | 9.0M | **1.468** | **4.34** | 17k | 35k |
| 8 experts, 2 per token, no balancing | 28.0M | 9.0M | 1.495 | 4.46 | 16k | 31k |

Training speeds are measured over each run's last 2,000 steps (the laptop went to sleep during the dense model's
first 2,000). Forward-pass speeds are for batches of 64 windows of 256 tokens on the laptop's GPU.

- **For the same work per token, the experts win.** Two experts per token beat the dense model that does as much
  work per token (1.468 against 1.519, perplexity 4.34 against 4.57). One expert per token beat the dense model of
  its size (1.523 against 1.571) and came close to the one twice as wide.
- **On this laptop the win costs time and memory.** Two experts trained at 17k tokens a second against 25k for the
  dense model doing the same work, and ran a forward pass at 35k against 85k. All eight experts sit in memory: 28M
  parameters for 9M used per token. Whether the wide dense model would catch up given the same minutes of training
  was not tested.
- **Without the balancing losses, experts die.** That run turned off both of the router's extra losses, the
  load-balancing loss and the penalty on its scores. 15 of the 48 experts (8 in each of 6 layers) received under 1%
  of the tokens, and in layer 4 three experts took 99.8% of them (the lower right panel). In an average layer the
  busiest expert took 2.9 times an even share of a training batch, against 1.05 with the losses. The model still beat
  the wide dense model, but by about half as much (1.495 against 1.519, where the balanced model reached 1.468).
- **The router routes mostly by the word.** In layer 4 of the two-expert model, knowing the token settles 74% of the
  uncertainty about its first-choice expert (the mutual information between token and expert, over the expert's
  entropy). The experts take kinds of word: expert 3 nearly every *my, their, your* and *his*, expert 2 nouns such as
  *things, toys, dad, water*, expert 7 *would, will, play* and most commas, expert 8 the end of a story and the
  *One* that often starts the next. With one expert per token the word settles only 34%.

At the speeds above, training takes about 36 minutes for the dense model and 64 for two experts per token on the
laptop's GPU; scoring all five took about 2 minutes.

## How it works

1. **The model** ([`moe/model.py`](moe/model.py)) is a GPT with six blocks, pre-norm, RMSNorm, rotary positions,
   SwiGLU feed-forward layers and tied embeddings, 256 wide, reading 256 tokens.
2. **A mixture of experts** replaces the one feed-forward network of each block with eight of the same size. A
   linear router scores the eight for each token; the token goes through its top two (or top one), and their outputs
   are blended by the router's weights. The model has almost five times the parameters, but each token uses only two
   experts' worth.
3. **Balancing.** Left alone, a router can send nearly everything to a few experts and leave the rest untrained. A
   load-balancing loss (Shazeer et al., 2017) is smallest when every expert gets an equal share, and a small penalty
   on the size of the router's scores (Zoph et al., 2022) keeps them from growing without bound.
4. **Fair comparisons** ([`train.py`](train.py)). Every model sees the same tokens in the same order and has the same
   attention layers. Two dense models are trained: one the size of a single expert, and one with a feed-forward layer
   twice as wide, which does as much work per token as two experts.
5. **Looking inside** ([`evaluate.py`](evaluate.py)): the share of tokens each expert receives in every layer, how
   much of the choice of expert is settled by the word itself, and which words each expert takes most.

Each token makes one piece of work for each of its experts, and how many pieces an expert gets changes from batch to
batch. The pieces are sorted by expert and cut into groups of at most 512; an expert's last group is filled up with
places that count for nothing, and all groups go through their experts in one batched matrix product. So no token is
dropped for lack of room in an expert, and every batch runs the same shapes, which keeps GPU memory steady. Tests
hold the outputs and the gradients to a token-by-token loop.

The tokenizer ([`moe/tokenizer.py`](moe/tokenizer.py)) is byte-level BPE with 4,096 tokens, trained from scratch on the
first 40 million characters of the stories.

## Limits

- **Small models, short training**, on simple text. How much a mixture of experts helps depends strongly on scale,
  and this is the small end.
- **Each model was trained once**, with one seed.
- **Speed is for this implementation on one laptop GPU.** Filling the groups up to a fixed size wastes some work,
  and gathering each group's expert weights costs memory; nothing here says how a tuned implementation would compare.
- **Memory is not saved**: all eight experts are in memory although each token uses two.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from
[TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories) (about 2.2 GB) into
`../datasets/tinystories/download`.

```bash
python3 train.py --variant dense --steps 4000        # or dense-wide, moe-top1, moe-top2, moe-top2-unbalanced
python3 evaluate.py                                  # scores every trained variant and reads the routers
python3 scripts/plot.py
```

## Tests

19 tests. Tokenizer: any text surviving a round trip; the commonest pair learned first; merges applied in the learned
order; saving. Data: pieces ending at story boundaries; batches predicting the next token. Model: rotary positions
depending only on distance; the future hidden from every position; the experts matching a token-by-token loop; the
fixed-size groups holding every piece of work once, with its own expert, in the same shapes however uneven the
split; small groups changing neither outputs nor gradients; identical experts being one dense layer; the balance
loss at its even and collapsed extremes; both router losses reaching the router; the router learning; parameter
counts; learning a simple pattern; the routing report; saving.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). TinyStories is by Eldan and Li (2023) and is not included. Mixtures of experts in this
form are from Shazeer et al. (2017) and Fedus, Zoph and Shazeer (Switch Transformers, 2022).
