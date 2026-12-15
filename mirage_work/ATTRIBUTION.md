# Mirage document conversion

[Mirage by Cactus Compute](https://huggingface.co/Cactus-Compute/mirage/tree/3d03cee88c0acbe4e71b94b567ab14e6e55f40c9)
is released under Apache-2.0 according to its model card. See LICENSE. The
conversion changes tensor layout, splits inference into four LiteRT graphs,
extracts the alphabet and vocabulary, and optionally stores selected weights
in int8. All learned parameters come from the original mirage.safetensors.

The implementation adapts the forward pass and decoding conventions in
[phanerozoic/Oasis reference.py](https://huggingface.co/phanerozoic/oasis/blob/3d7967510c10fcdbca48a6ab325287ce3307d9fb/reference.py)
under Apache-2.0. No Oasis weights are used. This independent implementation
has not been validated against the native Cactus binary.
