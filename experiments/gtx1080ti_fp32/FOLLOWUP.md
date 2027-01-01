# Can the memory term explain the decode misses?

This follow-up was specified after the transfer results. It is a diagnostic, separate from the original twelve checks. Those results and the machine remain fixed. The largest observed misses were the two different decode batches. The original comparison took the compute term for an isolated operation. Lamport also models memory reads and per-layer overhead.

Measure the four Qwen3-0.6B projection products and one attention kernel serially in the same CUDA graph, at 4, 16 and 32 decode rows with 512 positions each. Repeat for Llama 3.2 1B without refitting. Use the same compiled kernels, library, repeat counts, event method, run orders and device. Keep independent inputs to the operations. Compare the elapsed component time to both the first layer's compute term and its full modeled layer time, including memory. Check numerical results after timing. Always report each signed error, including cases in which the memory term makes things worse.

This measures the serial cost of the named operations, without transfers. There is no activation, normalization, rotary embedding or residual path. The products and attention have independent inputs. It is not a measurement of the forward pass, an end-to-end token rate or a validation of large-context capacity on a live server.
