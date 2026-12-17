"""How well a float32 source model predicts one fixed paragraph of ordinary English.

The continuation check compares a bundle with its source, so a source that writes nonsense passes it. This number
says whether the source, as it is loaded here, predicts English: a high one means the model has not learned to write
or was loaded without code it needs. It does not see a model that predicts text well and still loops in its replies."""
import math

# Michael Faraday, The Chemical History of a Candle, lecture 1 (1861), Project Gutenberg 14474, without the two
# underscores and the footnote mark around "Royal George".
PARAGRAPH = (
    "But we must speak of candles as they are in commerce. Here are a couple of candles commonly called dips. "
    "They are made of lengths of cotton cut off, hung up by a loop, dipped into melted tallow, taken out "
    "again and cooled, then re-dipped until there is an accumulation of tallow round the cotton. In order "
    "that you may have an idea of the various characters of these candles, you see these which I hold in my "
    "hand—they are very small, and very curious. They are, or were, the candles used by the miners in coal "
    "mines. In olden times the miner had to find his own candles; and it was supposed that a small candle "
    "would not so soon set fire to the fire-damp in the coal mines as a large one; and for that reason, as "
    "well as for economy’s sake, he had candles made of this sort—20, 30, 40, or 60 to the pound. They have "
    "been replaced since then by the steel-mill, and then by the Davy-lamp, and other safety-lamps of various "
    "kinds. I have here a candle that was taken out of the Royal George, it is said, by Colonel Pasley. It "
    "has been sunk in the sea for many years, subject to the action of salt water. It shews you how well "
    "candles may be preserved; for though it is cracked about and broken a good deal, yet, when lighted, it "
    "goes on burning regularly, and the tallow resumes its natural condition as soon as it is fused."
)
# Bits per UTF-8 byte, not perplexity per token: perplexity depends on how many bytes one token of the model's
# vocabulary covers. The runs behind the line are in docs/convert.md.
MAX_BITS_PER_BYTE = 2.75


def measure(model, tok, start, sp=None):
    """{perplexity, bits_per_byte, ...} of the paragraph, and unreadable = above the line or not a number."""
    import torch
    from source_reference import encode_text

    ids = encode_text(tok, PARAGRAPH, sp)
    x = torch.tensor([start + ids])
    with torch.no_grad():
        logits = model(input_ids=x, use_cache=False).logits[0, :-1].float()
    nll = -logits.log_softmax(-1).gather(1, x[0, 1:, None])[:, 0].double()
    # with no start token the first token is given, not predicted
    given = 0 if start else len(tok.decode(ids[:1]).encode())
    mean, bits = nll.mean().item(), nll.sum().item() / math.log(2) / (len(PARAGRAPH.encode()) - given)
    finite = math.isfinite(mean)
    return dict(tokens=nll.numel(), perplexity=round(math.exp(mean), 2) if finite and mean < 700 else None,
                bits_per_byte=round(bits, 3) if finite else None, max_bits_per_byte=MAX_BITS_PER_BYTE,
                unreadable=not (finite and bits <= MAX_BITS_PER_BYTE))
