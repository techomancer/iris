# HAL2 loopback must stay bounded while AES RX is stopped

AES TX can run while AES RX is stopped, including during PROM diagnostics.
TX appended every DMA word to an internal queue, and only RX drained it,
so this state could grow host memory indefinitely.

Keep at most 96,000 words (about one second of 48 kHz stereo) and discard
the oldest word before appending when full. This is an emulator buffering
limit, not a claim about a hardware FIFO. RX still consumes the oldest
retained word and writes silence when the queue is empty.

`idle_receiver_drops_oldest_samples_instead_of_growing_forever` exercises
overflow with RX idle and checks the retained data's order.
